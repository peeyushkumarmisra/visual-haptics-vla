# =============================================================================
# train.py   (3.7)
# -----------------------------------------------------------------------------
# Target:
#   Train RT-1-lite by imitation + routing belief + rule-A grip penalty,
#   inside the GTX 1650's 4 GB.
#
# Physics / Math Implemented:
#   - L = CE_actions + lambda_route * CE_route + lambda_grip * L_grip
#       CE_actions: token cross-entropy averaged over 5 dims
#       CE_route  : blue/red belief on decision windows only (label -1 ignored)
#       L_grip    : relu(E[F_next] - 3 N) on soft+light blocks (physics_loss.py)
#     L_grip is always computed and logged, so the lambda_grip = 0 run still shows
#     how much over-grip a pure imitation policy predicts.
#   - AMP: forward in FP16 (autocast), GradScaler against FP16 gradient underflow;
#     all losses computed in FP32 on .float() logits.
#   - AdamW, two learning rates: 3e-5 pretrained backbone, 3e-4 new layers.
#   - Linear warm-up then cosine decay; gradient-norm clip 1.0.
#   - Best checkpoint = lowest validation action cross-entropy.
#   - Precise BatchNorm before every validation: running mean/var recomputed as a
#     plain average over 300 CLEAN training batches. Training frames carry brightness
#     + pixel-noise augmentation, so the running statistics described noisy images;
#     on clean frames (what the camera gives) eval mode fell from 98 % to 70 % routing
#     accuracy (diagnosed 30 Nov). Checkpoints therefore carry deployment statistics.
#
# Inputs & Outputs:
#   In : <train-dir> episodes + action_limits.json, prompt_embeddings.npz
#   Out: <runs>/<name>/{best.pt, last.pt, tokenizer.json, train_config.json, log.csv}
# Run :  python3 -m rt1_physics_policy.train --run-name route_g0
#        python3 -m rt1_physics_policy.train --run-name route_g03 --lambda-grip 0.3
# =============================================================================

import csv
import json
import math
import time
import random
import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader

from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.config import ACTION_NAME, EMBED_PATH, NUM_BINS, RUNS_ROOT, STATE_DIM
from rt1_physics_policy.dataset import EpisodeWindowDataset, load_usable_episodes, split_by_episode
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.model_rt1_lite import RT1Lite
from rt1_physics_policy.physics_loss import overgrip_penalty

MODEL_CONFIG = {
    "num_frames": 6, 
    "tokens_per_frame": 8, 
    "dim": 256, 
    "depth": 4, 
    "heads": 4,
    "num_bins": NUM_BINS, 
    "action_dim": 5, 
    "embed_dim": 384, 
    "state_dim": STATE_DIM, 
    "dropout": 0.1
}

# --- 1. SHARED HELPERS (also used by validate_offline and export_quantize) --------
def load_run(run_dir, checkpoint="best.pt", device="cpu"):
    state = torch.load(Path(run_dir) / checkpoint, map_location=device, weights_only=False)
    model = RT1Lite(**state["model_config"], pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), ActionTokenizer.from_dict(state["tokenizer"]), state


def compute_losses(model, batch, grip_centres, device, use_amp, lambda_route, lambda_grip):
    frames = batch["frames"].to(device, non_blocking=True)
    states = batch["states"].to(device, non_blocking=True)
    prompt = batch["prompt"].to(device, non_blocking=True)
    tokens = batch["tokens"].to(device, non_blocking=True)
    labels = batch["route_label"].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        action_logits, route_logits = model.forward_all(frames, states, prompt)
    action_logits, route_logits = action_logits.float(), route_logits.float()   # losses in FP32
    ce = F.cross_entropy(action_logits.reshape(-1, NUM_BINS), tokens.reshape(-1))
    decided = labels >= 0
    route = (F.cross_entropy(route_logits[decided], labels[decided]) if decided.any()
             else torch.zeros((), device=device))                # all -1 would give NaN
    grip = overgrip_penalty(action_logits[:, 4], grip_centres, batch["cap_active"].to(device))
    loss = ce + lambda_route * route + lambda_grip * grip
    return loss, {"ce": ce, "route": route, "grip": grip}, action_logits, route_logits


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, use_amp, lambda_route=1.0, lambda_grip=0.0):
    model.eval()
    grip_centres = torch.tensor(tokenizer.bin_centres(4), dtype=torch.float32, device=device)
    sums = {"ce": 0.0, "grip": 0.0, "route": 0.0}
    n = route_n = route_correct = 0
    correct = np.zeros(5)
    abs_error = np.zeros(5)
    for batch in loader:
        _, parts, action_logits, route_logits = compute_losses(
            model, batch, grip_centres, device, use_amp, lambda_route, lambda_grip)
        predicted = action_logits.argmax(dim=-1).cpu().numpy()
        size = predicted.shape[0]
        labels = batch["route_label"].numpy()
        decided = labels >= 0
        sums["ce"] += parts["ce"].item() * size
        sums["grip"] += parts["grip"].item() * size
        sums["route"] += parts["route"].item() * int(decided.sum())
        route_correct += int((route_logits.argmax(-1).cpu().numpy()[decided] == labels[decided]).sum())
        route_n += int(decided.sum())
        n += size
        correct += (predicted == batch["tokens"].numpy()).sum(axis=0)
        abs_error += np.abs(tokenizer.decode(predicted) - batch["target"].numpy()).sum(axis=0)
    n, route_n = max(n, 1), max(route_n, 1)
    return {"ce": sums["ce"] / n, "grip": sums["grip"] / n, "route": sums["route"] / route_n,
            "route_acc": route_correct / route_n, "route_windows": route_n,
            "token_acc": correct / n, "mae": abs_error / n, "n": n}

@torch.no_grad()
def recalibrate_batchnorm(model, loader, device, use_amp, batches=300):
    """Precise BN: recompute running mean/var as a plain average over clean batches."""
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [bn.momentum for bn in norms]
    was_training = model.training
    model.eval()
    for bn in norms:
        bn.reset_running_stats()
        bn.momentum = None                     # None = cumulative average, not an EMA
        bn.train()                             # BN layers only: dropout stays off
    for index, batch in enumerate(loader):
        if index >= batches:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            model.forward_all(batch["frames"].to(device), batch["states"].to(device), batch["prompt"].to(device))
    for bn, momentum in zip(norms, momenta):
        bn.momentum = momentum
    model.train(was_training)

def make_loader(dataset, batch_size, shuffle, workers):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      drop_last=shuffle)


# --- 2. OVERFIT ONE BATCH (first run: proves the pipeline can learn at all) -------
def overfit_one_batch(model, batch, optimizer, grip_centres, device, use_amp, steps, lambda_route):
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    model.train()
    for step in range(1, steps + 1):
        loss, parts, logits, _ = compute_losses(model, batch, grip_centres, device, use_amp,
                                                lambda_route, 0.0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 25 == 0 or step == 1:
            accuracy = (logits.argmax(-1).cpu() == batch["tokens"]).float().mean().item()
            print(f"step {step:4d}  CE {parts['ce'].item():.4f}  route {parts['route'].item():.4f}  "
                  f"token acc {accuracy:.3f}")
    print("PASS" if parts["ce"].item() < 0.05 else "NOT YET near zero: fix before a full run")


# --- 3. MAIN ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="/workspace/data/train")
    parser.add_argument("--embeddings", default=str(EMBED_PATH))
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-new", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--lambda-route", type=float, default=1.0)
    parser.add_argument("--lambda-grip", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overfit-one-batch", type=int, default=0, metavar="STEPS")
    parser.add_argument("--max-train-batches", type=int, default=0, help="smoke tests only")
    parser.add_argument("--no-pretrained", action="store_true", help="tests without internet")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # --- 3a. DATA ---
    train_dir = Path(args.train_dir)
    tokenizer = ActionTokenizer.from_limits_file(train_dir / "action_limits.json")
    embeddings = load_embeddings(args.embeddings)
    train_episodes, val_episodes = split_by_episode(
        load_usable_episodes(train_dir), args.val_fraction, args.seed)
    train_set = EpisodeWindowDataset(train_episodes, tokenizer, embeddings, augment=True)
    val_set = EpisodeWindowDataset(val_episodes, tokenizer, embeddings, augment=False)
    route_windows = sum(int((e["route"][e["valid"]] >= 0).sum()) for e in train_episodes)
    print(f"{len(train_episodes)} train / {len(val_episodes)} val episodes, "
          f"{len(train_set)} / {len(val_set)} windows ({route_windows} with a route label), "
          f"device {device}, AMP {use_amp}")

    # --- 3b. MODEL AND OPTIMISER ---
    model = RT1Lite(**MODEL_CONFIG, pretrained=not args.no_pretrained).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    backbone_params, new_params = model.parameter_groups()
    optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr_backbone},
                                   {"params": new_params, "lr": args.lr_new}],
                                  weight_decay=args.weight_decay)
    grip_centres = torch.tensor(tokenizer.bin_centres(4), dtype=torch.float32, device=device)
    if args.overfit_one_batch:
        plain = EpisodeWindowDataset(train_episodes, tokenizer, embeddings, augment=False)
        batch = next(iter(make_loader(plain, args.batch_size, True, 0)))
        overfit_one_batch(model, batch, optimizer, grip_centres, device, use_amp,
                          args.overfit_one_batch, args.lambda_route)
        return

    train_loader = make_loader(train_set, args.batch_size, True, args.workers)
    val_loader = make_loader(val_set, 2 * args.batch_size, False, args.workers)
    clean_train = EpisodeWindowDataset(train_episodes, tokenizer, embeddings, augment=False)
    calibration_loader = make_loader(clean_train, args.batch_size, True, 2)
    batches_per_epoch = min(len(train_loader), args.max_train_batches or len(train_loader))
    total_steps = args.epochs * batches_per_epoch

    def lr_factor(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # --- 3c. RUN FOLDER ---
    run_dir = Path(args.runs_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(run_dir / "tokenizer.json")
    val_names = [e["name"] for e in val_episodes]
    (run_dir / "train_config.json").write_text(json.dumps(
        {**vars(args), "model_config": MODEL_CONFIG, "val_episodes": val_names}, indent=1))
    columns = (["epoch", "train_ce", "train_route", "train_grip", "val_ce", "val_route",
                "val_route_acc", "val_grip"]
               + [f"acc_{n}" for n in ACTION_NAME] + [f"mae_{n}" for n in ACTION_NAME]
               + ["peak_alloc_gb", "peak_reserved_gb", "minutes"])
    with (run_dir / "log.csv").open("w", newline="") as handle:
        csv.writer(handle).writerow(columns)

    # --- 3d. EPOCHS ---
    best_val_ce = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        sums = {"ce": 0.0, "route": 0.0, "grip": 0.0}
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= batches_per_epoch:
                break
            loss, parts, _, _ = compute_losses(model, batch, grip_centres, device, use_amp,
                                               args.lambda_route, args.lambda_grip)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)          # clip the TRUE gradient, not the scaled one
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for key in sums:
                sums[key] += parts[key].item()
        recalibrate_batchnorm(model, calibration_loader, device, use_amp)
        val = evaluate(model, val_loader, tokenizer, device, use_amp, args.lambda_route, args.lambda_grip)
        peak_alloc = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else 0.0
        train_avg = {k: v / batches_per_epoch for k, v in sums.items()}
        row = ([epoch, train_avg["ce"], train_avg["route"], train_avg["grip"], val["ce"], val["route"],
                val["route_acc"], val["grip"]] + list(val["token_acc"]) + list(val["mae"])
               + [peak_alloc, peak_reserved, (time.time() - start) / 60])
        with (run_dir / "log.csv").open("a", newline="") as handle:
            csv.writer(handle).writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
        print(f"epoch {epoch:3d}  train CE {train_avg['ce']:.4f} route {train_avg['route']:.4f} "
              f"grip {train_avg['grip']:.4f} | val CE {val['ce']:.4f} route acc {val['route_acc']:.3f} "
              f"grip {val['grip']:.4f} acc {np.round(val['token_acc'], 3)} | "
              f"VRAM {peak_alloc:.2f}/{peak_reserved:.2f} GB {row[-1]:.1f} min")
        state = {"model": model.state_dict(), "model_config": MODEL_CONFIG,
                 "tokenizer": tokenizer.to_dict(), "lambda_route": args.lambda_route,
                 "lambda_grip": args.lambda_grip, "val_episodes": val_names,
                 "train_dir": str(train_dir), "epoch": epoch,
                 "val": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in val.items()}}
        torch.save(state, run_dir / "last.pt")
        if val["ce"] < best_val_ce:
            best_val_ce = val["ce"]
            torch.save(state, run_dir / "best.pt")
            print(f"           saved best.pt (val CE {best_val_ce:.4f})")


if __name__ == "__main__":
    main()