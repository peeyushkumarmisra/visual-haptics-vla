# =============================================================================
# validate_offline.py   (3.8, Gate G4)
# -----------------------------------------------------------------------------
# Target:
#   Offline check that the policy imitates the expert AND obeys the prompt.
#
# Physics / Math Implemented:
#   - Per-dimension token accuracy and MAE in physical units (rad, N).
#   - Routing-onset windows: the first K ROUTE_BIN steps per episode where the
#     expert's base joint moves (|dq1| > threshold). Later swing steps are
#     excluded: there the arm's own pose already shows the direction.
#   - Prompt-swap test: same frames, P_STIFF_0 <-> P_STIFF_1. Flip = decoded dq1
#     changes sign, both beyond a one-bin deadband. G4 PASS: flip rate >= 95 %.
#     A lower rate means FiLM's prompt signal has collapsed.
#
# Inputs & Outputs:
#   In : <run>/best.pt, train split (val episodes listed in the checkpoint), eval split
#   Out: tables on stdout, exit code 0 = G4 PASS on both splits
# Run :  python3 -m rt1_physics_policy.validate_offline --run /workspace/data/runs/base_l0
# =============================================================================

import sys
import torch
import argparse
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from rt1_physics_policy.train import evaluate, load_run
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.dataset import EpisodeWindowDataset, load_usable_episodes
from rt1_physics_policy.config import ACTION_NAMES, EMBEDDINGS_PATH, FSM_ROUTE_BIN, PROMPT_SWAP


def onset_windows(episodes, onset_steps, threshold_rad):
    windows = []
    for e_index, episode in enumerate(episodes):
        moving  = (
            (episode["fsm_state"][:-1] == FSM_ROUTE_BIN) & 
            episode["valid"] & 
            (np.abs(episode["targets"][:, 0]) > threshold_rad)
        )
        windows += [(e_index, int(t)) for t in np.flatnonzero(moving)[:onset_steps]]
    return windows


@torch.no_grad()
def prompt_swap_test(model, dataset, windows, embeddings, tokenizer, device):
    position        = {sample: i for i, sample in enumerate(dataset.samples)}
    subset          = Subset(dataset, [position[w] for w in windows])
    deadband        = tokenizer.width[0]
    flipped         = correct = counted = 0
    for batch in DataLoader(subset, batch_size=16, shuffle=False, num_workers=2):
        frames      = batch["frames"].to(device)
        prompt_ids  = [dataset.episodes[e]["prompt_id"] for e in batch["episode"].tolist()]
        swapped     = torch.from_numpy(np.stack([embeddings[PROMPT_SWAP[p]] for p in prompt_ids])).to(device)
        dq_true     = tokenizer.decode(model(frames, batch["prompt"].to(device)).argmax(-1).cpu().numpy())[:, 0]
        dq_swap     = tokenizer.decode(model(frames, swapped).argmax(-1).cpu().numpy())[:, 0]
        dq_expert   = batch["target"][:, 0].numpy()
        moving      = (np.abs(dq_true) > deadband) & (np.abs(dq_swap) > deadband)
        flipped    += int(np.sum(moving & (np.sign(dq_true) != np.sign(dq_swap))))
        correct    += int(np.sum(np.sign(dq_true) == np.sign(dq_expert)))
        counted    += len(dq_true)
    return counted, correct / max(counted, 1), flipped / max(counted, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",    required=True)
    parser.add_argument("--checkpoint",                 default="best.pt")
    parser.add_argument("--eval-dir",                   default="/workspace/data/eval")
    parser.add_argument("--embeddings",                 default=str(EMBEDDINGS_PATH))
    parser.add_argument("--onset-steps",    type=int,   default=3)
    parser.add_argument("--onset-threshold",type=float, default=0.002, help="rad per 0.2 s step")
    args = parser.parse_args()
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, state = load_run(args.run, args.checkpoint, device)
    embeddings  = load_embeddings(args.embeddings)
    val_names   = set(state["val_episodes"])
    splits = {
        "val (train split)": [e for e in load_usable_episodes(state["train_dir"]) if e["name"] in val_names],
        "eval (held-out k, m)": load_usable_episodes(args.eval_dir),
    }
    print(
        f"Checkpoint {Path(args.run) / args.checkpoint}, epoch {state['epoch']}, "
        f"lambda_crush {state['lambda_crush']}, eps_max {state['eps_max']}"
    )
    all_pass = True
    for split_name, episodes in splits.items():
        dataset = EpisodeWindowDataset(episodes, tokenizer, embeddings, augment=False)
        metrics = evaluate(
                    model, 
                    DataLoader(dataset, batch_size=16, num_workers=2),
                    tokenizer, 
                    device, 
                    device.type == "cuda"
                )
        print(f"\n{split_name}: {len(episodes)} episodes, {metrics['n']} windows, CE {metrics['ce']:.4f}")
        for name, accuracy, error in zip(ACTION_NAMES, metrics["token_acc"], metrics["mae"]):
            unit = "N" if name.startswith("grip") else "rad"
            print(f"  {name:15s} token acc {accuracy:6.1%}   MAE {error:.5f} {unit}")
        windows = onset_windows(episodes, args.onset_steps, args.onset_threshold)
        count, direction_ok, flip_rate = prompt_swap_test(model, dataset, windows, 
                                                        embeddings, tokenizer, device)
        passed = count > 0 and flip_rate >= 0.95
        all_pass &= passed
        print(
            f"  routing onset windows {count}: direction correct {direction_ok:.1%}, "
            f"prompt-swap flip {flip_rate:.1%}  -> G4 {'PASS' if passed else 'FAIL'}"
        )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()