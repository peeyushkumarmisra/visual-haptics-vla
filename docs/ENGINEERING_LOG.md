# Engineering log

A cleaned, chronological version of the Phase 4 decision log (`data/closed_loop/DECISION_LOG.md`, not in git) and the problems fixed in Stage 1 + 2 (development work 9–11 Dec 2026). Each row is problem → root cause → fix → evidence. Earlier phases are summarised from the commit history.

Terms:
- **E1**: replaying logged expert actions through the live executor. It tests the plumbing without the policy.
- **Smoke run**: 5 or 8 episodes, one per cell.
- **F1–F7**: Phase 4 executor fixes.
- **Stage 1**: runtime fixes (guardrail, gripper, executor).
- **Stage 2**: retraining with proprioception.

## Phases 0–3 (14–30 Nov 2026)

| Date | Problem | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 14 Nov | G2: measured plate compression did not match x = F/k | DART's built-in joint spring/damping is implicit and adds h·c + h²·k to the joint's effective mass, biasing the contact equilibrium | Spring-plate block whose prismatic plates get an **explicit** spring-damper force from a joint controller; rigid blocks use fixed joints; finger-damping sweep | Measured/predicted compression 0.9950 for k 100–2000 N/m; ≤ 0.3 kg held and ≥ 0.4 kg slipped at 2 N (predicted 0.326 kg); `data/g2_finger_damping_sweep.csv` |
| 22 Nov | Policy input: two cameras, one network | — | `dual_cam_stitcher_node`: approximate-time sync, two 224×112 tiles → one 224×224 canvas | Commit `fcc472b` |
| 22 Nov | Need a visual stiffness signal | — | `probe_metrics_node`: HSV segmentation → sub-pixel fingertip centroids → `eps_vis` (relative gap closure vs W0) and `dy_rel` (block slip) | Soft k 400: W0 90.98 → 76.01 px, eps_vis 0.1645 (predicted 0.15–0.17) |
| 23–24 Nov | Need expert demonstrations | — | Expert FSM with a visual squeeze probe (0.3 N contact, 2 N probe, carry 3 or 6 N, regrasp 4.5 N on 6 px slip) | G3: train 299/304 usable, eval 64/64, replay 3/3 |
| 1 Dec (checked 5 Dec) | **Retype bugs** in the live node | Hand-retyped code: constant name (`NUMS_FRAMES`), a trailing comma that made `latest_image` a tuple, `guard_state` not unpacked, multi-line service responses, missing `failure_code` reset | Fixed on 1 Dec; re-checked statically plus an AST scan for accidental tuples | pytest 27 passed on 5 Dec |
| 30 Nov | **Model ignored the language prompt** (base_l0 G4 prompt-swap flip 31.2% / 26.6%, FAIL) | P_STIFF_0 and P_STIFF_1 differ by one word (raw MiniLM cosine 0.96), so FiLM got almost the same conditioning for both; nothing supervised the bin choice directly | Routing-belief head (blue/red CE on decision windows) and whitened prompt embeddings (pairwise cosine −1/3) | route_w5 G4 flip 100% / 96.9% |
| 30 Nov | **BatchNorm eval-mode collapse**: routing accuracy 98% → 70% in eval mode | Training frames carry brightness and pixel-noise augmentation, so BN running statistics described noisy images; the camera gives clean ones | Precise BatchNorm: recompute running mean/var over 300 clean training batches before every validation (`recal.pt`) | route_w5 `log.csv` routing 70.0% before; G4 PASS after |
| 30 Nov | Grip force above what physics justifies | CE treats every wrong bin alike; nothing penalises squeezing a soft, light block harder than needed | Physics-informed grip loss: relu(E[F_next] − 3 N) on soft + light windows, E over the softmax of the grip logits; λ sweep | Predicted over-grip 0.079 / 0.025 / 0.0015 / 0.0008 N at λ 0 / 0.1 / 0.3 / 1.0 |

## Phase 4: closed-loop bring-up (5 Dec 2026)

| Date | Problem | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 5 Dec | Launch failed | `live_inference_node.py` lost its executable bit in a rewrite | `chmod +x` | Node starts |
| 5 Dec | Smoke 1: 0/5 landed, `soft_seen` never true | Several (below) | Diagnose before fixing | Probe age p95 17 ms (not the cause) |
| 5 Dec | Finger jam (31 mm asymmetry), first attempt | DART drops the URDF `<mimic>`, so the centring spring is the only finger coupling | F1: K 150 → 2000 | Did not fix the policy case; reverted (R1) |
| 5 Dec | W0 latched at the open width or never | 0.5 s **timer latch**, not tied to the fingers | F2: latch only when fingers are settled, clear of stops and the probe is valid | Latch once per episode; W0 92–107 px |
| 5 Dec | No-guardrail ablation still capped force | Pre-latch 0.3 N cap applied outside the guardrail | F3: cap only with the guardrail | Ablation sees raw force |
| 5 Dec | Expert actions replayed (E1) landed 1.11–1.12 rad off the grasp pose | Each step was clipped to ±0.15 rad around the *measured* joints; the arm lags, so expert-sized steps were cut | F4: window 0.35 rad | Still 0.15–0.18 rad off |
| 5 Dec | F4 still too narrow | Lag grows with step size | F5: **setpoint integration** `q_cmd += clip(Δq)` with a ±0.5 rad wind-up guard around `q_meas` | Pose ≤ 0.04 rad, 3/3 DONE |
| 5 Dec | Blocks dropped mid-swing; **stop-and-go** motion | Each 0.2 s command ended at zero velocity, so the arm decelerated every tick | F6: two-point trajectory per tick (p1 at T with velocity, p2 at 2T at rest) | E1 2/3; residual lag from `position_proportional_gain` (τ ≈ 0.1 s) |
| 5 Dec | Executor frozen | More executor fixes vs measuring | Decision: measure the ceiling | **E1 ceiling 5/11 landed**; every miss a grip-lost event |
| 5 Dec | Long run aborted at 14/48 | Arm pressed into the table; RTF fell to 0.04, wall-clock timeout fired | Collector timeout 180 → 1200 s wall | Outcomes run on sim time |
| 5 Dec | **Gripper went through the table** (links at z −0.147 m) | Policy drove the tip below the table; nothing prevented it | F7: **workspace floor** (`floor_z_m`, FK on the URDF chain, applied to p1 and p2); `sim_watchdog.py` (RTF < 0.25 for 60 s or link z < −0.05 m → invalidate and restart); `restart_sim.sh` | Invalid runs moved aside, never scored; E1 3/3 after F7 |
| 5 Dec | `pkill -f "gz sim"` killed the operator's own shell | Unanchored process pattern | All patterns anchored to exact command lines | Match exactly 7 sim processes |
| 5 Dec | GUI relaunch: `OGRE EXCEPTION: Out of GPU memory` | WSLg had not released the previous GUI's GPU memory | Wait 20 s, watch for GUI crash, retry ×3 | Healthy restarts, then a hard stop after ~10 restarts (needs `wsl --shutdown`) |
| 5 Dec | Full run, n = 48 | — | — | 0/48 success, over-grip 8/12 soft + light episodes, 81.2% drop, 47/48 jam (superseded) |

## Stage 1: runtime fixes (9 Dec 2026)

| Date | Problem | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 9 Dec | **Finger jam** 47/48, release fails | With `<mimic>` dropped by DART, the centring controller is the only finger coupling; with fingers at −0.011 / +0.020 m during an open command, the centring term (−2.325 N) made the right finger's effort −1.325 N, a closing force; K 150 too soft for 0.5 kg in swing | Centring disabled while opening (`squeeze ≤ 0`); K 150 → 400 N/m, D 7.5 → 10 | Asymmetry 31 mm → 0.1–1.7 mm |
| 9 Dec | Missed slip on heavy blocks | Slip was recorded only while force was *requested*; an immediate re-open cleared it | Separate physical `gripping` from requested `holding` | Heavy regrasp kept |
| 9 Dec | **False SLIP while opening** (3,273 ticks) | Fingers wider than W0 move the markers: dy_rel 20–34 px | `min_grip_eps = −0.05`: ignore slip when wider than W0 | Over-grip 8/12 (Phase 4 `full`) → 0/2 (fix_guard) soft + light episodes |
| 9 Dec | Stiff blocks judged soft (**camera-strain lag**) | After a 6 → 0.3 N step, stale frames still showed eps ≈ 0.118 | `soft_cooldown`: 4 ticks (80 ms) after force > 2.05 N | False soft on stiff blocks 0% |
| 9 Dec | STALE locked carry force down mid-air (6,064 ticks) | Side camera sees z 0–65 mm only; probe invalid when lifted | `in_carry` (tip z > 0.055 m or \|j1\| > 0.15 rad) keeps the carry force while CAP/OVERGRIP still apply | STALE 126 → 0–5 ticks/episode |
| 9 Dec | W0 latched mid-descent (−9.71 px bias) | Latch checked finger stillness only | Require finger *and* arm stillness for 3 ticks; 1.5 s pre-latch timeout | W0 89.3–92.0 px, dy_rel ≈ 0, 8/8 |
| 9 Dec | E1 misses from replay start offset and a velocity spike | Replay discarded the start offset; F6's p2 forced a +33% Hermite velocity overshoot; F7 let j1 rotate at floor height | Step start back one row; p2 = q_cmd + 0.5·Δq; hold all joints at the floor; floor 0.0278 → 0.024 m | Previously failing E1 episodes: 4/5 landed. Ceiling **not re-measured** ("~9–10/11" is extrapolated) |
| 9 Dec | smoke_fix: 0/8, every episode sits at HOME ~40 steps (**HOME stall**) | Old model trained on padded HOME windows with label Δq = 0 (5 of 6 windows): a stationary fixed point; zero sits on a bin edge (+0.0006 rad/step drift) | Stage 2: drop stationary HOME rows; zero-bin deadband in the node | (smoke_stage2b, 10 Dec) first grip step 55–63 → 20–21; joint1 drift at grasp +0.033 → 0.000 rad, 8/8 |

## Stage 2: retraining and tuning (10–11 Dec 2026)

| Date | Problem | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 10 Dec | Grasp errors 0.2–0.45 rad, 12–22 grip flips per episode, P_STIFF_1 0/24 | **No proprioception**: 6 frames only, so holds are non-Markovian and the policy cannot see its own pose or force | 7-D proprio token (4 joints, 2 fingers, grip force) → 9 tokens per frame; retrained `stage2_g03` (λ 0.3, 12 epochs, 267 train episodes) | Offline grip 99.8% (copycat caveat), G4 100%; smoke_stage2b 7/8 but 2/2 over-grip |
| 10–11 Dec | Over-grip on soft+light in smoke_stage2b | 2.0 N decoded as 2.0156 N > 2.0 limit, so `soft_seen` never set; then side-camera top-edge crop at 3 N read as slip → 4.5 N | Limit 2.05 N (one-bin tolerance); `in_soft_carry` suppresses that false slip | fix_guard: over-grip 0/2 |
| 10–11 Dec | Empty-handed second pick after a correct placement | Without HOME rows the policy left home at once; `check_done` waited for a HOME hold | `check_done`: grip → route → release → retreat high or near home | Clean DONE in ~38–50 s |
| 11 Dec | Live latency 30 / 47 ms vs 8.5 ms idle (**ONNX thread contention**) | ONNX Runtime's default thread pool competed with Gazebo/DART | `intra_op_num_threads = 2`, `inter_op = 1` | p50 / p95 23.7 / 32.9 ms (fix_guard_g01) |
| 11 Dec | Try PyTorch CUDA live | Shares the GTX 1650 with Gazebo rendering | Rejected | 321 / 458 ms, 0/8 |
| 11 Dec | Final dev config fix_guard_g01 | — | — | **4/8 first attempts** (5/8 with one rerun of episode 0); over-grip 0/1 scorable first attempts (0/2 saved); n = 8 on the tuning episodes; see `RESULTS.md` |

## Tried and reverted (Stage 1 + 2)

| Experiment | Outcome | Why reverted |
|---|---|---|
| Anchor setpoint to measured joints instead of `q_cmd` | Grasp error 0.05 → 0.35–0.68 rad | Lag discards part of every step |
| Slip threshold 6 → 8.5 px, carry z 0.055 → 0.051 m | Heavy blocks missed real slips (6.21 px) and dropped | `in_soft_carry` fixes the false slip without loosening the threshold |
| Velocity EMA + `position_proportional_gain` 0.02 | 37.5% success, one wrong bin | Adds phase lag at 5 Hz |
| PyTorch CUDA next to Gazebo | 321 / 458 ms | GPU contention; ONNX on CPU kept |

## Open items

- `position_proportional_gain` is 0.04 in `controllers.yaml`; the training data was collected at 0.01. Untested.
- `restart_sim.sh` crash pattern omits `Segmentation fault` (3-minute wait instead of a fast retry).
- E1 ceiling not re-measured after the Stage 1 executor changes.
- Proprio confound: the Stage 2 policy also receives finger positions (`gripper_pos`). A soft k 400 block compresses about 5 mm per plate at 2 N, so stiffness may be read from proprioception, not vision. Not ablated; the check is to zero `gripper_pos` at inference and re-run the routing and G4 checks.
- `stage2_g0` (λ 0) not trained, so the 4-config G5 table is not computable for Stage 2.
