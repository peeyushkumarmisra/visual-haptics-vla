# =============================================================================
# validate_offline.py   (3.8, Gate G4)
# -----------------------------------------------------------------------------
# Target:
#   Offline check that the policy imitates the expert AND obeys the prompt.
#
# Physics / Math Implemented:
#   - Per-dimension token accuracy and MAE in physical units (rad, N).
#   - Decision step = routing onset: first ROUTE_BIN step with |dq1| > 0.002 rad.
#     Only there must the direction come from prompt x stiffness; on later swing
#     steps the arm's own visible motion gives it away (30 Nov: K=3 measured
#     motion-following, not the prompt), so G4 uses K = 1 by default.
#   - Prompt-swap test: same frames, P_STIFF_0 <-> P_STIFF_1. Flip = decoded dq1
#     changes sign, both beyond a one-bin deadband. G4 PASS: flip rate >= 95 %.
#   - Diagnostic: routing-belief head on all labelled decision windows:
#     accuracy vs the true bin, and how often swapping the prompt flips it.
#
# Inputs & Outputs:
#   In : <run>/best.pt, train split (val episodes listed in the checkpoint), eval split
#   Out: tables on stdout, exit code 0 = G4 PASS on both splits
# Run :  python3 -m rt1_physics_policy.validate_offline --run /workspace/data/runs/route_g0
# =============================================================================

import sys
import argparse
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset

from rt1_physics_policy.config import (ACTION_NAME, EMBED_PATH, FSM_ROUTE_BIN, PROMPT_SWAP,
                                       ROUTE_ONSET_THRESHOLD_RAD)
from rt1_physics_policy.dataset import EpisodeWindowDataset, load_usable_episodes
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.train import evaluate, load_run


def onset_windows(episodes, onset_steps):
    windows = []
    for e_index, episode in enumerate(episodes):
        moving = ((episode["fsm_state"][:-1] == FSM_ROUTE_BIN) & episode["valid"]
                  & (np.abs(episode["targets"][:, 0]) > ROUTE_ONSET_THRESHOLD_RAD))
        windows += [(e_index, int(t)) for t in np.flatnonzero(moving)[:onset_steps]]
    return windows


def swapped_prompts(dataset, batch, embeddings, device):
    prompt_ids = [dataset.episodes[e]["prompt_id"] for e in batch["episode"].tolist()]
    return torch.from_numpy(np.stack([embeddings[PROMPT_SWAP[p]] for p in prompt_ids])).to(device)


def subset_loader(dataset, windows):
    position = {sample: i for i, sample in enumerate(dataset.samples)}
    return DataLoader(Subset(dataset, [position[w] for w in windows]), batch_size=16,
                      shuffle=False, num_workers=2)


@torch.no_grad()
def prompt_swap_test(model, dataset, windows, embeddings, tokenizer, device):
    deadband = tokenizer.width[0]
    flipped = correct = counted = 0
    for batch in subset_loader(dataset, windows):
        frames = batch["frames"].to(device)
        states = batch["states"].to(device)
        swapped = swapped_prompts(dataset, batch, embeddings, device)
        dq_true = tokenizer.decode(model(frames, states, batch["prompt"].to(device)).argmax(-1).cpu().numpy())[:, 0]
        dq_swap = tokenizer.decode(model(frames, states, swapped).argmax(-1).cpu().numpy())[:, 0]
        dq_expert = batch["target"][:, 0].numpy()
        moving = (np.abs(dq_true) > deadband) & (np.abs(dq_swap) > deadband)
        flipped += int(np.sum(moving & (np.sign(dq_true) != np.sign(dq_swap))))
        correct += int(np.sum(np.sign(dq_true) == np.sign(dq_expert)))
        counted += len(dq_true)
    return counted, correct / max(counted, 1), flipped / max(counted, 1)


@torch.no_grad()
def belief_swap_test(model, dataset, embeddings, device):
    windows = [(e, t) for e, t in dataset.samples if dataset.episodes[e]["route"][t] >= 0]
    flipped = correct = 0
    for batch in subset_loader(dataset, windows):
        frames = batch["frames"].to(device)
        states = batch["states"].to(device)
        _, route_true = model.forward_all(frames, states, batch["prompt"].to(device))
        _, route_swap = model.forward_all(frames, states, swapped_prompts(dataset, batch, embeddings, device))
        belief, belief_swapped = route_true.argmax(-1).cpu(), route_swap.argmax(-1).cpu()
        correct += int((belief == batch["route_label"]).sum())
        flipped += int((belief != belief_swapped).sum())
    return len(windows), correct / max(len(windows), 1), flipped / max(len(windows), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--eval-dir", default="/workspace/data/eval")
    parser.add_argument("--embeddings", default=str(EMBED_PATH))
    parser.add_argument("--onset-steps", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, state = load_run(args.run, args.checkpoint, device)
    embeddings = load_embeddings(args.embeddings)
    val_names = set(state["val_episodes"])
    splits = {
        "val (train split)": [e for e in load_usable_episodes(state["train_dir"]) if e["name"] in val_names],
        "eval (held-out k, m)": load_usable_episodes(args.eval_dir),
    }
    print(f"Checkpoint {Path(args.run) / args.checkpoint}, epoch {state['epoch']}, "
          f"lambda_route {state['lambda_route']}, lambda_grip {state['lambda_grip']}")
    all_pass = True
    for split_name, episodes in splits.items():
        dataset = EpisodeWindowDataset(episodes, tokenizer, embeddings, augment=False)
        metrics = evaluate(model, DataLoader(dataset, batch_size=16, num_workers=2),
                           tokenizer, device, device.type == "cuda")
        print(f"\n{split_name}: {len(episodes)} episodes, {metrics['n']} windows, CE {metrics['ce']:.4f}, "
              f"over-grip {metrics['grip']:.4f} N")
        for name, accuracy, error in zip(ACTION_NAME, metrics["token_acc"], metrics["mae"]):
            unit = "N" if name.startswith("grip") else "rad"
            print(f"  {name:15s} token acc {accuracy:6.1%}   MAE {error:.5f} {unit}")
        count, belief_ok, belief_flip = belief_swap_test(model, dataset, embeddings, device)
        print(f"  routing belief ({count} decision windows): correct {belief_ok:.1%}, "
              f"prompt-swap flip {belief_flip:.1%}")
        windows = onset_windows(episodes, args.onset_steps)
        count, direction_ok, flip_rate = prompt_swap_test(model, dataset, windows, embeddings,
                                                          tokenizer, device)
        passed = count > 0 and flip_rate >= 0.95
        all_pass &= passed
        print(f"  routing onset ({count} windows): direction correct {direction_ok:.1%}, "
              f"prompt-swap flip {flip_rate:.1%}  -> G4 {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
    