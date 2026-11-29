# =============================================================================
# train.py   (3.7)
# -----------------------------------------------------------------------------
# Target:
#   Train RT-1-lite by imitation (token cross-entropy) + lambda * crush penalty,
#   inside the GTX 1650's 4 GB.
#
# Physics / Math Implemented:
#   - L = CE(logits, expert tokens) averaged over 5 dims + lambda_crush * L_crush
#   - AMP: forward in FP16 (autocast), GradScaler against FP16 gradient underflow;
#     both losses computed in FP32 on .float() logits.
#   - AdamW, two learning rates: 3e-5 pretrained backbone, 3e-4 new layers.
#   - Linear warm-up then cosine decay; gradient-norm clip 1.0.
#   - Best checkpoint = lowest validation cross-entropy.
#
# Inputs & Outputs:
#   In : <train-dir> episodes + action_limits.json, prompt_embeddings.npz
#   Out: <runs>/<name>/{best.pt, last.pt, tokenizer.json, train_config.json, log.csv}
# Run :  python3 -m rt1_physics_policy.train --run-name overfit --overfit-one-batch 300
#        python3 -m rt1_physics_policy.train --run-name base_l0
#        python3 -m rt1_physics_policy.train --run-name phys_l03 --lambda-crush 0.3 --eps-max <from physics_stats>
# =============================================================================

import csv
import json
import math
import time
import torch
import random
import argparse
import numpy as np
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import DataLoader
from rt1_physics_policy.model_rt1_lite import RT1Lite
from rt1_physics_policy.physics_loss import crush_penalty
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.config import ACTION_NAMES, EMBEDDINGS_PATH, NUM_BINS, RUNS_ROOT
from rt1_physics_policy.dataset import EpisodeWindowDataset, load_usable_episodes, split_by_episode

MODEL_CONFIG = {
    "num_frames"        : 6, 
    "tokens_per_frame"  : 8, 
    "dim"               : 256, 
    "depth"             : 4, 
    "heads"             : 4,
    "num_bins"          : NUM_BINS, 
    "action_dim"        : 5, 
    "embed_dim"         : 384,
    "dropout"           : 0.1
}


# --- 1. SHARED HELPERS (also used by validate_offline and export_quantize) --------
def load_run(run_dir, checkpoint="best.pt", device='cpu'):
    state = torch.load(Path(run_dir) / checkpoint, map_location=device, weight_only=False)
    model = RT1Lite(**state['model_config'], pretrained=False)
    model.load_state_dict(state['model'])
    return model.to(device).eval(), ActionTokenizer.from_dict(state["tokenizer"]), state

def compute_losses(model, batch, grip_centres, device, use_amp, eps_max, lambda_crush):
    frames = batch['frames'].to(device, non_blocking=True)
    prompt = batch['prompt'].to(device, non_blocking=True)
    tokens = batch['tokens'].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(frames, prompt)
    logits  = logits.float()
    ce      = F.cross_entropy(logits.reshape(-1, NUM_BINS), token.reshape(-1))
    physics = torch.zeros((), device=device)
    if eps_max is not None:
        physics = crush_penalty(
            logits[:,4], 
            grip_centres,
            batch['force_now'].to(device),
            batch['eps'].to(device),
            eps_max
        )
    return ce+lambda_crush*physics, ce, physics, logits

@torch.no_grad()
def evaluate(model, loader, tokenizer, device, use_amp, eps_max=None, lambda_crush=0.0):
    model.eval()
    grip_centres = torch.tensor(
        tokenizer.bin_centres(4), 
        dtype=torch.float32, 
        device=device
    )
    totals = {
        "ce"        : 0.0, 
        "physics"   : 0.0, 
        "n"         : 0
    }
    correct     = np.zeros(5)
    abs_error   = np.zeros(5)
    for batch in loader:
        -, ce, physics, logits = compute_losses(model, batch, grip_centres, device,
                                                use_amp, eps_max, lambda_crush)
        predicted = logits.argmax(dim=1).cpu().numpy()
        n = predicted.shape[0]
        totals['ce'] += ce.item()*n
        totals['physics'] += physics.item()*n
        totals['n'] += n
        correct += (predicted == batch['tokens'].numpy()).sum(axis=0)
        abs_error += np.abs(tokenizer.decode(predicted) - batch['target'].numpy()).sum(axis=0)
    n = max(totals['n'], 1)
    return {
        "ce"        : totals['ce'] / n,
        "physics"   : totals['physics'] / n,
        "token_acc" : correct / n,
        'mae'       : abs_error / n,
        'n'         : totals['n']
    }

def make_loader(dataset, batch_size, shuffle, workers):
    return DataLoader(
        dataset, 
        batch_size          = batch_size, 
        shuffle             = shuffle, 
        num_workers         = workers,
        pin_memory          = torch.cuda.is_available(), 
        persistent_workers  = workers > 0,
        drop_last           = shuffle
    )


# --- 2. OVERFIT ONE BATCH (first run: proves the pipeline can learn at all) -------
def overfit_one_batch(model, batch, optimizer, grip_centres, device, use_amp, steps):
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    model.train()
    for step in range(1, steps + 1):
        loss, ce, _, logits = compute_losses(model, batch, grip_centres, device, 
                                            use_amp, None, 0.0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 25 == 0 or step == 1:
            accuracy = (logits.argmax(-1).cpu() == batch["tokens"]).float().mean().item()
            print(f"step {step:4d}  CE {ce.item():.4f}  token acc {accuracy:.3f}")
    print("PASS" if ce.item() < 0.05 else "NOT YET near zero: fix before a full run")


# --- 3. MAIN ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir",  default="/workspace/data/train")
    parser.add_argument("--embeddings", default=str(EMBEDDINGS_PATH))
    parser.add_argument("--runs-root",  default=str(RUNS_ROOT))
    parser.add_argument("--run-name",   required=True)
    parser.add_argument("--epochs",             type=int,   default=20)
    parser.add_argument("--batch-size",         type=int,   default=8)
    parser.add_argument("--lr-new",             type=float, default=3e-4)
    parser.add_argument("--lr-backbone",        type=float, default=3e-5)
    parser.add_argument("--weight-decay",       type=float, default=0.01)
    parser.add_argument("--warmup-steps",       type=int,   default=500)
    parser.add_argument("--lambda-crush",       type=float, default=0.0)
    parser.add_argument("--eps-max",            type=float, default=None)
    parser.add_argument("--val-fraction",       type=float, default=0.1)
    parser.add_argument("--seed",               type=int,   default=0)
    parser.add_argument("--workers",            type=int,   default=4)
    parser.add_argument("--overfit-one-batch",  type=int,   default=0,  metavar="STEPS")
    parser.add_argument("--max-train-batches",  type=int,   default=0,  help="smoke tests only")
    parser.add_argument("--no-pretrained", action="store_true",         help="tests without internet")
    args = parser.parse_args()
    if args.lambda_crush > 0 and args.eps_max is None:
        parser.error("--lambda-crush needs --eps-max (from physics_stats)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp     = device.type == "cuda"
    # --- 3a. DATA ---
    train_dir   = Path(args.train_dir)
    tokenizer   = ActionTokenizer.from_limits_file(train_dir / "action_limits.json")
    embeddings  = load_embeddings(args.embeddings)
    train_episodes, val_episodes = split_by_episode(
                                        load_usable_episodes(train_dir), 
                                        args.val_fraction, 
                                        args.seed
                                   )
    train_set   = EpisodeWindowDataset(train_episodes, tokenizer, embeddings, augment=True)
    val_set     = EpisodeWindowDataset(val_episodes, tokenizer, embeddings, augment=False)
    print(
        f"{len(train_episodes)} train / {len(val_episodes)} val episodes, "
        f"{len(train_set)} / {len(val_set)} windows, device {device}, AMP {use_amp}"
    )
    # --- 3b. MODEL AND OPTIMISER ---
    model       = RT1Lite(**MODEL_CONFIG, pretrained=not args.no_pretrained).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    backbone_params, new_params     = model.parameter_groups()
    optimizer   = torch.optim.AdamW(
                    [
                        {
                            "params": backbone_params, 
                            "lr": args.lr_backbone
                        },
                        {
                            "params": new_params, 
                            "lr": args.lr_new
                        }
                    ],
                    weight_decay=args.weight_decay
                  )
    grip_centres    = torch.tensor(
                        tokenizer.bin_centres(4), 
                        dtype=torch.float32, 
                        device=device
                    )
    if args.overfit_one_batch:
        plain   = EpisodeWindowDataset(train_episodes, tokenizer, embeddings, augment=False)
        batch   = next(iter(make_loader(plain, args.batch_size, True, 0)))
        overfit_one_batch(model, batch, optimizer, grip_centres, device, use_amp,
                          args.overfit_one_batch)
        return
    train_loader    = make_loader(train_set, args.batch_size, True, args.workers)
    val_loader      = make_loader(val_set, 2 * args.batch_size, False, args.workers)
    batches_per_epoch = min(len(train_loader), args.max_train_batches or len(train_loader))
    total_steps     = args.epochs * batches_per_epoch
    def lr_factor(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress    = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler       = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler          = torch.amp.GradScaler(device.type, enabled=use_amp)
    # --- 3c. RUN FOLDER ---
    run_dir         = Path(args.runs_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(run_dir / "tokenizer.json")
    val_names       = [e["name"] for e in val_episodes]
    (run_dir / "train_config.json").write_text(json.dumps(
        {
            **vars(args), 
            "model_config": MODEL_CONFIG, 
            "val_episodes": val_names
        },indent=1))
    columns = (
        ["epoch", "train_ce", "train_physics", "val_ce", "val_physics"] + 
        [f"acc_{n}" for n in ACTION_NAMES] + 
        [f"mae_{n}" for n in ACTION_NAMES] + 
        ["peak_alloc_gb", "peak_reserved_gb", "minutes"]
    )
    with (run_dir / "log.csv").open("w", newline="") as handle:
        csv.writer(handle).writerow(columns)
    # --- 3d. EPOCHS ---
    best_val_ce = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start   = time.time()
        sum_ce  = sum_physics = 0.0
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= batches_per_epoch:
                break
            loss, ce, physics, _    = compute_losses(model, batch, grip_centres, device, 
                                                        use_amp, args.eps_max, args.lambda_crush)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)          # clip the TRUE gradient, not the scaled one
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            sum_ce += ce.item()
            sum_physics += physics.item()
        val = evaluate(
            model, 
            val_loader, 
            tokenizer, 
            device, 
            use_amp, 
            args.eps_max, 
            args.lambda_crush
        )
        peak_alloc = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else 0.0
        row = (
            [
                epoch, sum_ce / batches_per_epoch, 
                sum_physics / batches_per_epoch,
                val["ce"], 
                val["physics"]
            ] + 
            list(val["token_acc"]) + 
            list(val["mae"]) + 
            [
                peak_alloc, 
                peak_reserved, 
                (time.time() - start) / 60
            ]
        )
        with (run_dir / "log.csv").open("a", newline="") as handle:
            csv.writer(handle).writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
        print(f"epoch {epoch:3d}  train CE {row[1]:.4f}  phys {row[2]:.4f} | val CE {val['ce']:.4f}  "
              f"acc {np.round(val['token_acc'], 3)}  | VRAM {peak_alloc:.2f}/{peak_reserved:.2f} GB  "
              f"{row[-1]:.1f} min")
        state = {"model": model.state_dict(), "model_config": MODEL_CONFIG,
                 "tokenizer": tokenizer.to_dict(), "eps_max": args.eps_max,
                 "lambda_crush": args.lambda_crush, "val_episodes": val_names,
                 "train_dir": str(train_dir), "epoch": epoch,
                 "val": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in val.items()}}
        torch.save(state, run_dir / "last.pt")
        if val["ce"] < best_val_ce:
            best_val_ce = val["ce"]
            torch.save(state, run_dir / "best.pt")
            print(f"           saved best.pt (val CE {best_val_ce:.4f})")


if __name__ == "__main__":
    main()
