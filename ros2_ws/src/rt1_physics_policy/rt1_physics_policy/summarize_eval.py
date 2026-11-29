# =============================================================================
# summarize_eval.py   (4.5 / Gate G5)
# -----------------------------------------------------------------------------
# Target:
#   Turn closed-loop runs into the G5 results table.
#
# Physics / Math Implemented (per configuration, over its episodes):
#   - success   : collector result.json success (DONE and landed in the target bin)
#   - crush     : episode with ANY logged step eps_vis >= eps_max
#   - wrong bin : landed in the other bin;  drop: landed in neither bin
#   - interventions / episode, inference latency p50 / p95 (from the node's logs)
#   - Reference row: the EXPERT's eval episodes at the same eps_max. If the expert
#     itself "crushes", eps_max does not separate safe from unsafe and the crush
#     column is meaningless.
#
# Inputs & Outputs:
#   In : <root>/<config>/episode_*/{result.json, steps.npz}, <root>/<config>_guardrail/*.json
#   Out: markdown table on stdout, <root>/results.csv
# Run :  python3 -m rt1_physics_policy.summarize_eval --eps-max 0.30 \
#            --configs full no_guardrail no_physics baseline full_fp16 full_int8
# =============================================================================

import csv
import json
import argparse
import numpy as np
from pathlib import Path


def summarize(episode_root, guard_root, eps_max):
    results, crushed, interventions, latencies = [], [], [], []
    for episode_dir in sorted(Path(episode_root).glob("episode_*")):
        result_path     = episode_dir / "result.json"
        if not result_path.exists():
            continue
        results.append(json.loads(result_path.read_text()))
        steps           = np.load(episode_dir / "steps.npz")
        eps             = np.where(steps["probe_valid"], np.nan_to_num(steps["eps_vis"]), 0.0)
        crushed.append(bool(np.any(eps >= eps_max)))
        guard_path      = Path(guard_root) / f"{episode_dir.name}.json"
        if guard_path.exists():
            log         = json.loads(guard_path.read_text())
            interventions.append(log["interventions"])
            latencies  += log["latency_ms"]["values"]
    n = len(results)
    if n == 0:
        return None
    landed = [r["landed_bin"] for r in results]
    return {
        "episodes"  : n,
        "success"   : np.mean([r["success"] for r in results]),
        "crush"     : np.mean(crushed),
        "wrong_bin" : np.mean(
                        [
                            l in ("blue_bin", "red_bin") and l != r["target_bin"]
                            for l, r in zip(landed, results)
                        ]
                    ),
        "drop"      : np.mean([l == "none" for l in landed]),
        "interventions": np.mean(interventions) if interventions else float("nan"),
        "p50_ms"    : np.percentile(latencies, 50) if latencies else float("nan"),
        "p95_ms"    : np.percentile(latencies, 95) if latencies else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/workspace/data/closed_loop")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--eps-max", type=float, required=True)
    parser.add_argument("--expert", default="/workspace/data/eval", help="reference row")
    args = parser.parse_args()
    rows = []
    sources = [("expert (reference)", args.expert, "")] + 
        [(c, Path(args.root) / c, Path(args.root) / f"{c}_guardrail") for c in args.configs]
    for name, episode_root, guard_root in sources:
        summary = summarize(episode_root, guard_root, args.eps_max)
        if summary:
            rows.append({"config": name, **summary})
    print(f"\neps_max = {args.eps_max}\n")
    print("| config | n | success | crush | wrong bin | drop | interventions/ep | p50 ms | p95 ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['config']} "
            f"| {r['episodes']} "
            f"| {r['success']:.1%} "
            f"| {r['crush']:.1%} "
            f"| {r['wrong_bin']:.1%} "
            f"| {r['drop']:.1%} "
            f"| {r['interventions']:.2f} "
            f"| {r['p50_ms']:.1f} "
            f"| {r['p95_ms']:.1f} |"
        )
    with (Path(args.root) / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_name = {r["config"]: r for r in rows}
    if "full" in by_name and "baseline" in by_name:
        better = by_name["full"]["crush"] < by_name["baseline"]["crush"]
        print(f"\nG5 crush criterion (full < baseline): {'PASS' if better else 'FAIL'}")


if __name__ == "__main__":
    main()