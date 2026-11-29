# =============================================================================
# physics_stats.py   (3.6 prerequisite, offline)
# -----------------------------------------------------------------------------
# Target:
#   Measure what the expert actually did, before eps_max and max_policy_steps
#   are chosen. eps_max feeds the physics loss, the guardrail AND the crush metric,
#   so it must be set from data, not guessed.
#
# Physics / Math Implemented:
#   - eps_vis percentiles per FSM state x (stiffness, mass) cell (latched steps only: eps > 0)
#   - eps_vis at every expert force INCREASE above contact (F(t+1) > F(t) > 0):
#     if eps_max sits below these values, the physics loss and the guardrail
#     contradict the expert's own demonstrated actions.
#   - Fraction of actions the tokenizer clamps per dimension.
#
# Inputs & Outputs:
#   In : usable episodes of --data, its action_limits.json      Out: tables on stdout
# Run :  python3 -m rt1_physics_policy.physics_stats --data /workspace/data/train
# =============================================================================

import argparse
import collections
import numpy as np
from pathlib import Path
from rt1_physics_policy.config import ACTION_NAMES
from rt1_physics_policy.dataset import load_usable_episodes
from rt1_physics_policy.action_tokenizer import ActionTokenizer


STATE_NAMES = {
    0: "IDLE", 
    1: "HOME", 
    2: "APPROACH", 
    3: "PINCH_TEST", 
    4: "MICRO_LIFT",
    5: "ROUTE_BIN", 
    6: "RELEASE", 
    7: "RETURN", 
    8: "DONE", 
    9: "FAILED"
}

def describe(values):
    values = np.asarray(values)
    if values.size == 0:
        return "    -"
    return (
        f"n   = {values.size:5d}    "
        f"p50 = {np.percentile(values, 50):.3f}    "
        f"p50 = {np.percentile(values, 99):.3f}    "
        f"max = {values.max():.3f}"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="workspace/data/train")
    args = parser.parse_args()
    episodes = load_usable_episodes(args.data)
    unique_cells = set()
    for ep in episodes:
        pair = (ep["stiffness_class"], ep['mass_class'])
        unique_cells.add(pair)
    cells = sorted(unique_cells)
    # --- 1. EPISODE LENGTH ---
    lengths = np.empty(len(episodes), dtype=int) 
    for i, ep in enumerate (episodes):
        lengths[i] = ep["num_steps"]
    print(
        f"\n{len(episodes)} usable episodes; steps min {lengths.min()}, "
        f"median {int(np.median(lengths))}, max {lengths.max()} "
        f"-> max_policy_steps ~ {int(np.ceil(1.3 * lengths.max()))}"
    )
    # --- 2. eps_vis PER STATE AND CELL ---
    print("\n eps_vis while latched (eps > 0), per FSM state:")
    unique_states = set()
    for ep in episodes:
        for s in np.unique(ep["fsm_state"]):
            unique_states.add(s)
    for s in  sorted(unique_states):
        for cell in cells:
            matching_eps = []
            for ep in episodes:
                if (ep["stiffness_class"], ep['mass_class']) == cell:
                    mask = (ep["fsm_state"] == s) & (ep["eps"] > 0)
                    matching_eps.append(ep["eps"][mask])
            if matching_eps:
                values = np.concatenate(matching_eps)
                if values.size:
                    state_label = STATE_NAMES.get(s, s)
                    print(f"  {state_label:10s} {cell[0]:5s}/{cell[1]:5s}  {describe(values)}")
     # --- 3. eps_vis AT EXPERT FORCE INCREASES ---
    print("\neps_vis at expert force increases (F(t+1) > F(t) > 0):")
    increases = collections.defaultdict(list)
    for ep in episodes:
        force = ep['force']
        for t in range(len(force)-1):
            curr_force = force[t]
            next_force = force[t+1]
            if next_force > curr_force and curr_force > 0:
                k = (
                    ep['stiffness_class'], ep['mass_class'],
                    f"{curr_force:.1f}->{next_force:.1f} N",
                )
                increases[k].append(ep["eps"][t])
    for key in sorted(increases):
        print(f"    {key[0]:5s}/{key[1]:5s} {key[2]:14s} {describe(increases[key])}   ")
    # --- 4. FORCE LEVELS AND TOKENIZER CLAMPING ---
    force_arrays = []
    for ep in episodes:
        force_arrays.append(ep['force'])
    levels = collections.Counter(np.round(np.concatenate(force_arrays), 2))
    level_parts = []
    for k, v in sorted(levels.items()):
        level_parts.append(f"{k:g} x{v}")
    print("\n Grip force levels [N]: " + ", ".join(level_parts))
    tokenizer = ActionTokenizer.from_limits_file(Path(args.data) / "action_limits.json")
    valid_targets = []
    for ep in episodes:
        valid_targets.append(ep['targets'][ep['valid']])
    targets = np.concatenate(valid_targets)
    clamped_parts = []
    for n, f in zip(ACTION_NAMES, tokenizer.clip_fraction(targets)):
        clamped_parts.append(f"{n} {f:.2%}")
    print("Fraction clamped by the tokenizer: " + ", ".join(clamped_parts))
    width_parts = []
    for n,w in zip(ACTION_NAMES, tokenizer.width):
        width_parts.append(f"{n} {w:.5f}")
    print("Bin width: " + ", ".join(width_parts))

if __name__ == "__main__":
    main()