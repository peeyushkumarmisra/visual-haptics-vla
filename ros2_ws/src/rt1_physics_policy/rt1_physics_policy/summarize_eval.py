# =============================================================================
# summarize_eval.py   (4.5 / Gate G5)
# -----------------------------------------------------------------------------
# Target:
#   Turn closed-loop runs into the G5 results table.
#
# Physics / Math Implemented (per configuration, over its episodes):
#   - success   : collector result.json success (DONE and landed in the target bin)
#   - over-grip : among SOFT + LIGHT episodes (meta.json ground truth), the share
#                 where the commanded force ever exceeded 3 N. Those blocks never
#                 slip, so no force above the light carry is physically justified
#                 (rule A). The expert's rate is 0 % by construction.
#   - wrong bin : landed in the other bin;  drop: landed in neither bin
#   - interventions / episode, inference latency p50 / p95 (from the node's logs)
#   - Reference row: the EXPERT's eval episodes, scored the same way.
#
# Inputs & Outputs:
#   In : <root>/<config>/episode_*/{result.json, meta.json, steps.npz},
#        <root>/<config>_guardrail/*.json
#   Out: markdown table on stdout, <root>/results.csv
# Run :  python3 -m rt1_physics_policy.summarize_eval \
#            --configs full no_guardrail no_physics baseline full_fp16 full_int8
# =============================================================================

import csv
import json
import argparse
import numpy as np
from pathlib import Path

from rt1_physics_policy.config import SOFT_CARRY_FORCE_N

FORCE_TOLERANCE_N = 0.05     # one and a half grip bins


def summarize(episode_root, guard_root):
    results, overgrip, interventions, latencies = [], [], [], []
    for episode_dir in sorted(Path(episode_root).glob("episode_*")):
        result_path, meta_path = episode_dir / "result.json", episode_dir / "meta.json"
        if not (result_path.exists() and meta_path.exists()):
            continue
        results.append(json.loads(result_path.read_text()))
        info = json.loads(meta_path.read_text())["episode"]
        if info["stiffness_class"] == "soft" and info["mass_class"] == "light":
            force = np.load(episode_dir / "steps.npz")["grip_force_cmd"]
            overgrip.append(bool(np.any(force > SOFT_CARRY_FORCE_N + FORCE_TOLERANCE_N)))
        guard_path = Path(guard_root) / f"{episode_dir.name}.json"
        if guard_path.exists():
            log = json.loads(guard_path.read_text())
            interventions.append(log["interventions"])
            latencies += log["latency_ms"]["values"]
    if not results:
        return None
    landed = [r["landed_bin"] for r in results]
    return {
        "episodes": len(results),
        "success": np.mean([r["success"] for r in results]),
        "overgrip": np.mean(overgrip) if overgrip else float("nan"),
        "soft_light": len(overgrip),
        "wrong_bin": np.mean([l in ("blue_bin", "red_bin") and l != r["target_bin"]
                              for l, r in zip(landed, results)]),
        "drop": np.mean([l == "none" for l in landed]),
        "interventions": np.mean(interventions) if interventions else float("nan"),
        "p50_ms": np.percentile(latencies, 50) if latencies else float("nan"),
        "p95_ms": np.percentile(latencies, 95) if latencies else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/workspace/data/closed_loop")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--expert", default="/workspace/data/eval", help="reference row")
    args = parser.parse_args()
    rows = []
    sources = [("expert (reference)", args.expert, "")] + [
        (c, Path(args.root) / c, Path(args.root) / f"{c}_guardrail") for c in args.configs]
    for name, episode_root, guard_root in sources:
        summary = summarize(episode_root, guard_root)
        if summary:
            rows.append({"config": name, **summary})
    print("\n| config | n | success | over-grip (soft+light n) | wrong bin | drop | "
          "interventions/ep | p50 ms | p95 ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['config']} | {r['episodes']} | {r['success']:.1%} | {r['overgrip']:.1%} "
              f"({r['soft_light']}) | {r['wrong_bin']:.1%} | {r['drop']:.1%} | "
              f"{r['interventions']:.2f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} |")
    with (Path(args.root) / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_name = {r["config"]: r for r in rows}
    if "full" in by_name and "baseline" in by_name:
        better = by_name["full"]["overgrip"] < by_name["baseline"]["overgrip"]
        print(f"\nG5 over-grip criterion (full < baseline): {'PASS' if better else 'FAIL'}")


if __name__ == "__main__":
    main()