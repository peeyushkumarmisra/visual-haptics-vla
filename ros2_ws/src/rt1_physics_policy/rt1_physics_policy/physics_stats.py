# =============================================================================
# physics_stats.py   (3.6 prerequisite, offline)
# -----------------------------------------------------------------------------
# Target:
#   Measure what the expert actually did, so every physics threshold is set
#   from data, and check that rule A and the route labels hold on the dataset.
#
# Physics / Math Implemented:
#   - eps_vis percentiles per FSM state x (stiffness, mass) cell (latched steps: eps > 0)
#   - eps_vis at every expert force INCREASE above contact (F(t+1) > F(t) > 0)
#     (30 Nov: showed the hard stop at eps ~0.286 -> eps "crush" threshold dropped)
#   - Rule A checks: expert max force on soft+light blocks (must be <= 3 N);
#     soft detector (eps >= 0.06 at <= 2 N) per class (stiff must be 0 %);
#     heavy episodes whose 5 Hz log caught dy_rel > 6 px.
#   - Route labels: episodes with a routing onset, labelled windows per episode.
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

from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.config import (ACTION_NAME, SLIP_THRESHOLD_PX, SOFT_CARRY_FORCE_N, SOFT_EPS,
                                       SOFT_PROBE_MAX_FORCE_N)
from rt1_physics_policy.dataset import load_usable_episodes

STATE_NAMES = {0: "IDLE", 1: "HOME", 2: "APPROACH", 3: "PINCH_TEST", 4: "MICRO_LIFT",
               5: "ROUTE_BIN", 6: "RELEASE", 7: "RETURN", 8: "DONE", 9: "FAILED"}


def describe(values):
    values = np.asarray(values)
    if values.size == 0:
        return "      -"
    return (f"n={values.size:5d}  p50={np.percentile(values, 50):.3f}  "
            f"p99={np.percentile(values, 99):.3f}  max={values.max():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/workspace/data/train")
    args = parser.parse_args()
    episodes = load_usable_episodes(args.data)
    cells = sorted({(e["stiffness_class"], e["mass_class"]) for e in episodes})

    # --- 1. EPISODE LENGTH ---
    lengths = np.array([e["num_steps"] for e in episodes])
    print(f"\n{len(episodes)} usable episodes; steps min {lengths.min()}, "
          f"median {int(np.median(lengths))}, max {lengths.max()} "
          f"-> max_policy_steps ~ {int(np.ceil(1.3 * lengths.max()))}")

    # --- 2. eps_vis PER STATE AND CELL ---
    print("\neps_vis while latched (eps > 0), per FSM state:")
    for state in sorted({s for e in episodes for s in np.unique(e["fsm_state"])}):
        for cell in cells:
            values = np.concatenate([e["eps"][(e["fsm_state"] == state) & (e["eps"] > 0)]
                                     for e in episodes if (e["stiffness_class"], e["mass_class"]) == cell])
            if values.size:
                print(f"  {STATE_NAMES.get(state, state):10s} {cell[0]:5s}/{cell[1]:5s}  {describe(values)}")

    # --- 3. eps_vis AT EXPERT FORCE INCREASES ---
    print("\neps_vis at expert force increases (F(t+1) > F(t) > 0):")
    increases = collections.defaultdict(list)
    for e in episodes:
        force = e["force"]
        for t in np.flatnonzero((force[1:] > force[:-1]) & (force[:-1] > 0)):
            key = (e["stiffness_class"], e["mass_class"], f"{force[t]:.1f}->{force[t + 1]:.1f} N")
            increases[key].append(e["eps"][t])
    for key in sorted(increases):
        print(f"  {key[0]:5s}/{key[1]:5s} {key[2]:14s} {describe(increases[key])}")

    # --- 4. RULE A CHECKS ---
    print("\nRule A (slip-justified grip):")
    soft_light_max = max(e["force"].max() for e in episodes if e["cap_active"])
    print(f"  expert max force on soft+light blocks: {soft_light_max:.2f} N "
          f"(must be <= {SOFT_CARRY_FORCE_N} N)")
    for stiffness in ("soft", "stiff"):
        group = [e for e in episodes if e["stiffness_class"] == stiffness]
        flagged = [bool(np.any((e["eps"] >= SOFT_EPS) & (e["force"] > 0)
                               & (e["force"] <= SOFT_PROBE_MAX_FORCE_N + 1e-9))) for e in group]
        print(f"  {stiffness:5s} episodes the soft detector flags: {np.mean(flagged):.1%} of {len(group)}")
    heavy = [e for e in episodes if e["mass_class"] == "heavy"]
    caught = [bool(np.any(e["probe_valid"] & (e["dy_rel"] > SLIP_THRESHOLD_PX))) for e in heavy]
    print(f"  heavy episodes whose 5 Hz log shows dy_rel > {SLIP_THRESHOLD_PX} px: "
          f"{np.mean(caught):.1%} of {len(heavy)}")

    # --- 5. ROUTE LABELS ---
    with_onset = [e for e in episodes if e["onset"] is not None]
    per_episode = [int((e["route"][e["valid"]] >= 0).sum()) for e in with_onset]
    print(f"\nRoute labels: onset found in {len(with_onset)}/{len(episodes)} episodes, "
          f"labelled windows per episode min {min(per_episode)}, median {int(np.median(per_episode))}, "
          f"max {max(per_episode)}")

    # --- 6. FORCE LEVELS AND TOKENIZER CLAMPING ---
    levels = collections.Counter(np.round(np.concatenate([e["force"] for e in episodes]), 2))
    print("\nGrip force levels [N]: " + ", ".join(f"{k:g} x{v}" for k, v in sorted(levels.items())))
    tokenizer = ActionTokenizer.from_limits_file(Path(args.data) / "action_limits.json")
    targets = np.concatenate([e["targets"][e["valid"]] for e in episodes])
    print("Fraction clamped by the tokenizer: " + ", ".join(
        f"{n} {f:.2%}" for n, f in zip(ACTION_NAME, tokenizer.clip_fraction(targets))))
    print("Bin width: " + ", ".join(f"{n} {w:.5f}" for n, w in zip(ACTION_NAME, tokenizer.width)))


if __name__ == "__main__":
    main()