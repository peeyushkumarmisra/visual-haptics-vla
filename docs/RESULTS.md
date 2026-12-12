# Results

All numbers are from simulation (Gazebo Harmonic, DART). Each table names its source. Tags:

- **VALID**: measured on a fixed protocol and still describes the current code or a named old model.
- **CAVEAT**: measured, but read the caveat before comparing it with anything.
- **SUPERSEDED**: measured on an older model or older executor and kept for the record.

Run data (`data/`) and model weights are not in git. The paths below are where they sit in the author's working copy.

---

## Phase 1: simulation and contact physics (VALID)

Source: Phase 1 gate notes (G1, G2); `data/g2_finger_damping_sweep.csv` (in git).

| Item | Value |
|---|---|
| G1 real-time factor with GUI | 0.605 (gate ≥ 0.5) |
| G2 stiffness: measured / predicted compression, k = 100–2000 N/m | ratio 0.9950 |
| k = 400 N/m at 2 N | 4.975 mm per plate; rigid block 0 |
| G2 mass at 2 N squeeze | ≤ 0.3 kg held, ≥ 0.4 kg slipped; predicted threshold 0.326 kg (μ 0.8) |
| Visual probe, soft block k = 400 | W0 90.98 px at 0.3 N, 76.01 px at 2 N → eps_vis 0.1645 (predicted 0.15–0.17) |

## Phase 2: expert data (VALID)

Source: `data/train/summary.csv`, `data/eval/summary.csv` (Gate G3).

| Item | Value |
|---|---|
| Expert train episodes usable | 299 / 304 (98.4%) |
| Expert eval episodes usable | 64 / 64 |
| Replay check | 3 / 3 |
| Expert grip forces | contact 0.3, probe 2.0, soft carry 3.0, regrasp 4.5, stiff carry 6.0 N |
| Thresholds | slip 6 px; soft if eps_vis ≥ 0.06 |

Of the 299 usable train episodes, 32 are held out for validation (`data/runs/stage2_g03/train_config.json`, `val_fraction` 0.1), leaving **267 training episodes**. The 64 eval episodes are a separate split (disjoint stiffness ranges).

## Phase 3: offline, vision-only model (SUPERSEDED)

Source: `data/runs/<run>/log.csv` (validation CE, token accuracy), offline validation output (G4 flip, λ sweep). The val CE for base_l0 and sweep_g0.3 and the 85.1% mean token accuracy were recomputed from `log.csv`.

| Run | What | Result |
|---|---|---|
| base_l0 | 20 epochs | val CE 0.497; 3.1 h; 0.87 GB VRAM; G4 prompt-flip 31.2% / 26.6% (**FAIL**) |
| route_w5 | 5 epochs, routing head, BatchNorm recalibrated | val / eval CE 0.526 / 0.462; token accuracy j1–j4 91 / 77 / 84 / 78%, grip 94.6–95.2%; G4 flip 100% / 96.9% (PASS) |
| route_w5, before BN recalibration | eval-mode routing accuracy | 70% (`route_w5/log.csv`, `val_route_acc` 0.7006) |
| sweep_g0.3 | λ_grip 0.3, 5 epochs | val CE 0.5214; mean token accuracy 85.1% |

λ_grip sweep, predicted over-grip (N):

| λ_grip | 0 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|
| predicted over-grip | 0.079 | 0.025 | 0.0015 | 0.0008 |

C1, teacher-forced on the 64 expert eval episodes: rotation before lift 0/64; approach Δj3 −0.166 rad vs expert −0.169 rad.

## Stage 2 model `stage2_g03`: offline (CAVEAT: copycat)

Source: offline validation on the 64 held-out eval episodes; `data/runs/stage2_g03/benchmark.csv` (ONNX parity); `train_config.json` (λ 0.3, 12 epochs, 7-D proprio).

| Item | Value |
|---|---|
| Grip-force bin accuracy | 99.8% (MAE 0.023 N) |
| Direction accuracy | 100% |
| G4 prompt-swap flip | 100% |
| Predicted over-grip | 0.0001 N |
| ONNX FP32 bin parity | 100% (max abs logit diff 8.3e-5; 8.5 / 12.4 ms p50 / p95, idle CPU) |
| Validation token accuracy j1–j4 (recomputed, last epoch of `log.csv`) | 91.1 / 79.2 / 85.0 / 78.9% |

> **Copycat caveat.** The 7-D proprio input includes the *current* commanded grip force, and the target is the *next* force (`dataset.py`, `load_usable_episodes`). The expert's force is piecewise constant, so copying the input is almost always right. 99.8% is therefore mostly a measure of that shortcut. It is **not** comparable with the old 85.1% (a mean over all five action dims, without proprio). The joint accuracies above are the fairer comparison and are close to the old model's.

## ONNX export, old model `sweep_g0.3`, idle CPU (VALID for that model)

Source: `data/runs/sweep_g0.3/benchmark.csv`; sizes are the `.onnx` file sizes (decimal MB). ONNX Runtime 1.31.1. The CUDA EP fails to load in this container (`libcublasLt.so.13` missing) and falls back to CPU (`PHASE4_REPORT.md` §1).

| Precision | max abs logit diff | Bin agreement | p50 / p95 ms | Size |
|---|---|---|---|---|
| FP32 | 7.8e-5 | 100% | 6.6 / 8.5 | 20.3 MB |
| FP16 | 0.398 | 99.6% | 7.0 / 11.4 | 10.2 MB |
| INT8 | 22.0 | 12.6% (**broken**) | 9.6 / 11.2 | 5.8 MB |

## Phase 4 closed loop, old model and old executor (SUPERSEDED)

Source: `data/closed_loop/step3_tables_full_only.md`, `PHASE4_REPORT.md`, `e1_ceiling_table.md`. Model `sweep_g0.3`, guardrail on, executor F2/F3/F5/F6/F7, seed 9012, 6 episodes per cell.

| Metric (`full`, n = 48) | Value |
|---|---|
| Success (DONE and in target bin) | 0 / 48 (0%) |
| Landed in target bin (DONE not required) | 6 / 48 |
| Over-grip (soft + light) | 8 / 12 (66.7%) |
| Wrong bin | 6.2% |
| Landed in neither bin ("drop") | 81.2% |
| Interventions, ticks (events) | OVERGRIP 660 (19), SLIP 3,273 (72), STALE 6,064 (134) |
| Finger jam (max \|L−R\| > 3 mm) | 47 / 48 |
| Latency p50 / p95 | 22.4 / 37.8 ms |

E1 executor ceiling (logged expert actions replayed through the live executor, 11 eval episodes): **5/11 landed**. See `e1_ceiling_table.md` for the per-cell table. Every miss was a grip-lost event in carry or lift.

Joint-window bug, found by E1: grasp pose off by 1.11–1.12 rad (clip window ±0.15) → 0.15–0.18 rad (window 0.35) → ≤ 0.04 rad (setpoint integration, F5). Arm lead 0.38–0.42 rad; arm time constant τ ≈ 0.1 s at `position_proportional_gain` 0.01.

## Stage 1 + 2 closed loop (CAVEAT: development results)

Source: `data/closed_loop/<run>/` and `<run>_guardrail/`. Metrics were recomputed with `rt1_physics_policy.summarize_eval.summarize()` (read-only). `results.csv` holds the fix_guard rows. Wilson 95% intervals were recomputed.

**How to read this table.**
- n = 8 per run: one episode per (prompt × stiffness × mass) cell, seed 9012.
- The **same 8 episodes** were used to tune the Stage 1 and Stage 2 fixes. These are development numbers, not a held-out evaluation.
- Single-episode resolution is 12.5 points, and the intervals overlap almost completely.
- Definitions: success = DONE and landed in the target bin. Over-grip = soft + light episodes (2 per run) where the commanded force ever exceeded 3.05 N. "Drop" = landed in neither bin (the block was dropped or never delivered).
- Max 138 policy steps, FP32 ONNX on CPU.

| Run | Model / change | Success (first attempts) | 95% CI | Over-grip (soft + light) | Wrong bin | Drop | p50 / p95 ms | Tag |
|---|---|---|---|---|---|---|---|---|
| smoke_fix | sweep_g0.3 + Stage 1 runtime fixes | 0 / 8 (0%) | 0–32% | 1 / 2 | 12.5% | 87.5% | 35.0 / 57.6 | CAVEAT |
| smoke_stage2b | stage2_g03 (7-D proprio) | 7 / 8 (87.5%) | 53–98% | **2 / 2 (guardrail bug)** | 0% | 12.5% | 28.3 / 47.2 | CAVEAT: invalid as a result |
| fix_guard | + `in_soft_carry`, `check_done` fix | 4 / 8 (50%) | 22–78% | 0 / 2 | 0% | 37.5% | 30.2 / 47.3 | CAVEAT |
| **fix_guard_g01** (final config) | + ONNX `intra_op_num_threads` 2 | **4 / 8 (50%)**; 5 / 8 with one rerun¹ | 22–78% (5/8: 31–86%) | 0 / 1 scorable first attempts; 0 / 2 saved² | 0% | 37.5%² | 23.7 / 32.9 ms | CAVEAT |
| smoke_cuda (rejected) | PyTorch CUDA next to Gazebo | 0 / 8 | n/a | n/a | n/a | n/a | 321 / 458 ms | CAVEAT |

¹ **Episode 0 of fix_guard_g01 was run twice.**
- The first attempt ended with a policy timeout (`FAILED, POLICY_MAX_STEPS`, landed none). This is row 1 of `fix_guard_g01/summary.csv`.
- The operator then stopped the stack (Ctrl-C, 08:11:10), stopped and relaunched Gazebo, and reran all 8 episodes into the same folder. The rerun of episode 0 succeeded.
- No sim crash or watchdog event was logged, so the first attempt counts. The headline is 4/8. The 5/8 (62.5%) figure includes the rerun.
- Episode 1's first attempt was interrupted 18 s in by the same Ctrl-C, before it had an outcome.
- smoke_fix, smoke_stage2b and fix_guard each have exactly one policy stack covering their episodes and 8 summary rows: no reruns.

² Wrong bin, drop and latency are computed on the 8 saved episodes, which include the rerun of episode 0. The first attempt's step data was overwritten and cannot be scored, so its over-grip is unknown. The soft + light episodes are 0 and 4: episode 4 (0/1) is scorable on its first attempt.

**Success breakdowns** (from `summary.csv`; each split adds up to the run's total):

| Split | fix_guard_g01, first attempts (headline) | fix_guard_g01, saved run (with rerun) | fix_guard (no reruns) |
|---|---|---|---|
| P_STIFF_0 / P_STIFF_1 | 3 / 4 + 1 / 4 = 4 / 8 | 4 / 4 + 1 / 4 = 5 / 8 | 2 / 4 + 2 / 4 = 4 / 8 |
| Light / heavy (0.45–0.49 kg) | 2 / 4 + 2 / 4 = 4 / 8 | 3 / 4 + 2 / 4 = 5 / 8 | 3 / 4 + 1 / 4 = 4 / 8 |
| Soft / stiff | 1 / 4 + 3 / 4 = 4 / 8 | 2 / 4 + 3 / 4 = 5 / 8 | 2 / 4 + 2 / 4 = 4 / 8 |
| Over-grip (soft + light) | 0 / 1 scorable (ep 0 unknown) | 0 / 2 | 0 / 2 |

In fix_guard_g01 every block that landed in its target bin also reached DONE. In fix_guard, episode 0 (P_STIFF_0, soft/light) landed in the target bin but timed out before DONE, so it is not a success: light blocks landed in the target bin 4/4 but succeeded 3/4.

Guardrail interventions per episode (mean number of intervention events; the `interventions` field of `<run>_guardrail/*.json`, ticks are counted separately): smoke_fix 4.875, smoke_stage2b 1.875, fix_guard 4.0, fix_guard_g01 4.875.

## Known confound: finger positions in the proprio input (not ablated)

The Stage 2 policy receives `gripper_pos` (both finger positions) as part of its 7-D proprio vector, as well as the commanded grip force. At 2 N, a soft k = 400 N/m block compresses about 5 mm per plate (4.975 mm, Phase 1). That is directly visible in the finger positions, so the policy may read stiffness from proprioception instead of from the camera. No ablation has been run. The planned check is to zero `gripper_pos` at inference and re-run the routing accuracy and G4 prompt-swap checks. Until then, the Stage 2 results cannot be attributed to vision.

## Timing (VALID)

Source: `PHASE4_REPORT.md`, `DECISION_LOG.md`, `config/controllers.yaml`, live-node parameters.

| Item | Value |
|---|---|
| Sim real-time factor | 0.49 typical (0.3–0.8); 0.04–0.12 when the arm presses into the table |
| Cameras | 30 Hz sim time |
| Probe metrics | 30.3 Hz sim / 14.9 Hz wall; age p50 / p95 14 / 17 ms sim |
| Policy | 5 Hz (200 ms budget) |
| Gripper finger limits | −0.011 / +0.020 m; open span 62 mm around a 50 mm block |
| Gripper centring controller | K 150 → 400 N/m, D 7.5 → 10 N·s/m (Stage 1) |
| Arm `position_proportional_gain` | 0.04 at Stage 1 + 2 evaluation; 0.01 when the training data was collected |
