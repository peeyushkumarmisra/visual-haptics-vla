# visual-haptics-vla

**A small RT-1-style vision-language-action policy that sorts blocks by stiffness and mass. It is built around a visual squeeze-and-lift probe and follows a language prompt.**

> **Status:** Research prototype (simulation). Development results; held-out evaluation pending.

![Demo](docs/media/demo.gif)

*One successful development episode (fix_guard_g01, ep 2, P_STIFF_0, soft/heavy block → blue bin). Dev-set success: 4/8 first attempts (50%, 95% CI 22–78%); see [Results](#results).*
*The frames are the policy's own 224×224 stitched input (side camera on top, top camera below): 139 frames logged at 5 Hz, played back at 2× speed and upscaled 2×. Not a Gazebo render.*

---

## What it does

An OpenMANIPULATOR-X arm in Gazebo picks up a "mystery block" and drops it into a blue or red bin. Every block looks the same. The block's stiffness and mass are hidden, and there is no force or tactile sensor. The design goal is to read them from vision ("visual haptics"):

- **Stiffness:** the arm squeezes the block at 2 N. A camera measures how far the fingertips close relative to first contact (`eps_vis`). Soft blocks compress and stiff ones don't.
- **Mass:** during a micro-lift, the camera tracks whether the block slides down between the fingers (`dy_rel`). Heavy blocks slip at low grip force.

The policy is not vision-only. The Stage 2 model also receives its joint and finger positions and its commanded grip force, and the finger positions alone may reveal stiffness (see [Limitations](#limitations)).

A language prompt sets the sorting rule. `P_STIFF_0` sends soft blocks to blue, and `P_STIFF_1` swaps the mapping. The same block therefore goes to different bins depending on the instruction.

**Stack:**
- ROS 2 Jazzy, Gazebo Harmonic (DART), ros2_control
- C++17 for the perception nodes and the gripper controller
- PyTorch 2.5.1 and ONNX Runtime 1.31.1
- Docker on Windows 11 / WSL2, with a GTX 1650 (4 GB)
- Inference runs on the CPU (see [Limitations](#limitations)).

## Architecture

```mermaid
flowchart LR
    subgraph Gazebo["Gazebo Harmonic (DART, 1 kHz)"]
        CS[cam_side 30 Hz]
        CT[cam_top 30 Hz]
        ARM[arm joint_trajectory_controller]
        GRIP[gripper_centering_controller<br/>C++ ros2_control, K 400 N/m, D 10]
    end
    CS --> ST
    CT --> ST
    ST[dual_cam_stitcher_node<br/>2 tiles 224x112 → 224x224] -->|/stitched_canvas/image_raw| PM
    PM[probe_metrics_node<br/>eps_vis, dy_rel] -->|/probe/metrics| GR
    ST -->|6 frames| POL
    JS[/joint_states/] -->|7-D proprio| POL
    PR[prompt → MiniLM embedding,<br/>whitened, cached] --> POL
    subgraph Live["live_inference_node.py (policy 5 Hz)"]
        POL[RT1-Lite ONNX FP32, CPU<br/>FiLM-MobileNetV3-Small → TokenLearner<br/>8 visual + 1 proprio token / frame<br/>4-block frame-causal transformer<br/>→ 5 actions × 256 bins]
        POL -->|grip force| GR[physics guardrail<br/>every 20 ms]
        POL -->|joint deltas| EX[executor<br/>setpoint integration, wind-up guard 0.5 rad,<br/>workspace floor 0.024 m, 2-point trajectory]
    end
    EX -->|/arm_controller/joint_trajectory| ARM
    GR -->|/gripper/force_cmd| GRIP
```

**RT1-Lite** (`model_rt1_lite.py`, configuration from `data/runs/stage2_g03/train_config.json`):
- **Input:** 6 frames (1.2 s at 5 Hz).
- **Backbone:** MobileNetV3-Small with FiLM conditioning from the 384-d prompt embedding.
- **Tokens:** TokenLearner produces 8 visual tokens per frame. A 7-D proprio vector (4 joints, 2 fingers, grip force) is encoded as 1 extra token, giving 9 tokens per frame.
- **Transformer:** 4 blocks, 4 heads, width 256. The attention mask is written by hand and is frame-causal: a token sees only its own frame and earlier ones.
- **Outputs:** 5 action dimensions × 256 bins: Δjoint1–4 (rad per step) and absolute grip force (−1…7 N). There is also a blue/red routing-belief head, used only in training.

## Key contributions

1. **Expert FSM with a visual squeeze probe** (`probe_controller_node.cpp`). The expert makes contact at 0.3 N, probes at 2 N, reads `eps_vis`, micro-lifts to check for slip, then carries at 3 N (soft) or 6 N (stiff), regrasping at 4.5 N if it sees a 6 px slip. 299/304 train episodes and 64/64 eval episodes were usable.
2. **Physics-informed grip loss** (`physics_loss.py`): relu(E[F_next] − 3 N) on soft, light blocks, where E is the expectation over the grip-bin softmax. In a λ sweep, predicted over-grip went 0.079 → 0.025 → 0.0015 → 0.0008 N at λ 0 / 0.1 / 0.3 / 1.0.
3. **Runtime physics guardrail** (`physics_guardrail.py`). A pure function, independent of the network, filters every grip command at 50 Hz:

   | Rule | Does | Prevents |
   |---|---|---|
   | CAP | limits force to the gripper maximum | commands outside the actuator range |
   | STALE | if the probe is invalid or old, allows at most the 0.3 N contact force (carry force is kept in the air via `in_carry`) | squeezing blind |
   | SLIP | if gripping and `dy_rel` > 6 px, raises force to ≥ 4.5 N and latches until the policy opens | dropping heavy blocks |
   | OVERGRIP | if the block was judged soft at probe force and no slip has been seen, caps force at 3 N | crushing soft, light blocks |

4. **Closed-loop executor fixes** (`live_inference_node.py`), found by measurement rather than guessed:
   - setpoint integration with a wind-up guard
   - a contact latch tied to finger and arm stillness
   - two-point continuous trajectories
   - a workspace floor computed by forward kinematics on the URDF chain
5. **Evaluation tooling:**
   - **E1 replay** (`replay_episode_dir`) sends logged expert actions through the live executor, which tests the plumbing separately from the policy.
   - **`sim_watchdog.py`** invalidates a run if the real-time factor collapses or a link goes below the floor.
   - **`restart_sim.sh`** and the resumable `run_closed_loop_eval.sh` never delete data; they move it aside.

## Results

Full tables with sources and tags: **[docs/RESULTS.md](docs/RESULTS.md)**.

**(a) Offline, Phase 3 (vision-only model, superseded)**

| Model | Val CE | Mean token accuracy | G4 prompt-swap flip |
|---|---|---|---|
| base_l0 (20 epochs) | 0.497 | n/a | 31.2% / 26.6% (FAIL) |
| route_w5 (routing head, BN recalibrated) | 0.526 | j1–j4 91/77/84/78%, grip 94.6–95.2% | 100% / 96.9% |
| sweep_g0.3 (λ_grip 0.3) | 0.5214 | 85.1% | n/a |

Stage 2 model `stage2_g03` (7-D proprio, λ 0.3, 12 epochs, 267 training episodes):
- On the 64 held-out eval episodes: grip-force accuracy 99.8% (MAE 0.023 N), direction 100%, G4 flip 100%, predicted over-grip 0.0001 N.
- **Caveat:** the proprio input contains the current grip force and the target is the next force, so the model can copy it (the behaviour-cloning "copycat" shortcut). 99.8% is not comparable with 85.1%. Joint-token accuracy (91/79/85/79%) is about the same as the old model's.

**(b) ONNX export, old model `sweep_g0.3`, idle CPU**

| Precision | max abs logit diff | Bin agreement | p50 / p95 ms |
|---|---|---|---|
| FP32 | 7.8e-5 | 100% | 6.6 / 8.5 |
| FP16 | 0.398 | 99.6% | 7.0 / 11.4 |
| INT8 | 22.0 | 12.6% (broken) | 9.6 / 11.2 |

**(c) Closed loop.** All runs use seed 9012, one episode per (prompt × stiffness × mass) cell, and max 138 policy steps. "Success" means DONE and landed in the target bin.

| Run | n | Success | Over-grip (soft+light) | Wrong bin | Drop | p50 / p95 ms | Tag |
|---|---|---|---|---|---|---|---|
| Expert FSM (reference) | 64 | 100% | 0/16 | 0% | 0% | n/a | VALID |
| Phase 4 `full` (old model and executor) | 48 | 0% | 8/12 (66.7%) | 6.2% | 81.2% | 22.4 / 37.8 | SUPERSEDED |
| smoke_fix (old model + Stage 1) | 8 | 0/8 | 1/2 | 12.5% | 87.5% | 35.0 / 57.6 | dev |
| smoke_stage2b (stage2_g03) | 8 | 7/8 | **2/2 (guardrail bug)** | 0% | 12.5% | 28.3 / 47.2 | dev, invalid |
| fix_guard | 8 | 4/8 | 0/2 | 0% | 37.5% | 30.2 / 47.3 | dev |
| **fix_guard_g01** (final config) | 8 | **4/8 (50%), 95% CI 22–78%**¹ | 0/1 scorable² | 0% | 37.5% | 23.7 / 32.9 | dev |

¹ Counts first attempts. Episode 0 was rerun after its first attempt timed out (a policy failure); 5/8 with that rerun.
² Episode 0's first-attempt data was overwritten, so only episode 4 is scorable. Over-grip is 0/2 in the saved episodes. Wrong bin, drop and latency are computed on the saved episodes.

**Read these as development numbers.** The n = 8 dev runs reuse the same 8 episodes that were used to tune the Stage 1 and Stage 2 fixes, and there is no held-out evaluation yet. One episode is 12.5 points, and the confidence intervals overlap.

fix_guard_g01 first attempts by split: P_STIFF_0 3/4 + P_STIFF_1 1/4; light 2/4 + heavy 2/4; soft 1/4 + stiff 3/4 (each = 4/8). Executor ceiling (E1, Phase 4 executor): 5/11 expert replays landed.

## Challenges Faced & How We Solved Them

Each entry gives symptom → root cause → fix → evidence. The full chronological log is in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md).

1. **G2 contact model.**
   - Symptom: measured plate compression did not match x = F/k.
   - Cause: DART's built-in joint spring and damping are implicit and add h·c + h²·k to the joint's effective mass, which biases the contact equilibrium.
   - Fix: apply the plate spring-damper as an explicit force from a joint controller.
   - Evidence: measured/predicted ratio 0.9950 for k 100–2000 N/m; at 2 N, ≤ 0.3 kg held and ≥ 0.4 kg slipped (predicted threshold 0.326 kg).
2. **BatchNorm eval-mode collapse.**
   - Symptom: routing accuracy fell from 98% to 70% when the model was switched to eval mode.
   - Cause: training frames are augmented with brightness and pixel noise, so BN's running statistics described noisy images, while the camera gives clean ones.
   - Fix: precise BatchNorm, i.e. recompute the statistics over 300 clean batches before each validation.
   - Evidence: G4 passed after recalibration.
3. **Prompt ignored.**
   - Symptom: G4 prompt-swap flip 31.2% / 26.6%.
   - Cause: P_STIFF_0 and P_STIFF_1 differ by one word (MiniLM cosine 0.96), so FiLM got nearly the same conditioning for both.
   - Fix: whitened prompt embeddings (pairwise cosine −1/3) and a routing-belief head.
   - Evidence: flip 100% / 96.9%.
4. **Retype bugs.**
   - Symptom: the hand-ported live node had wrong constant names, a trailing comma that turned `latest_image` into a tuple, and an un-unpacked `guard_state`.
   - Fix: static checks plus an AST scan for accidental tuples.
   - Evidence: 27 tests passed (5 Dec); 32 now.
5. **Joint-window clip losing 1.1 rad.**
   - Symptom: replayed expert actions (E1) ended 1.11–1.12 rad off the grasp pose.
   - Cause: each step was clipped to ±0.15 rad around the *measured* joints, and the arm lags behind its command.
   - Fix: setpoint integration `q_cmd += clip(Δq)` with a ±0.5 rad wind-up guard.
   - Evidence: error 1.11 → 0.15–0.18 (wider window) → ≤ 0.04 rad.
6. **Stop-and-go trajectories.**
   - Symptom: blocks were shaken loose mid-swing.
   - Cause: every 0.2 s command ended at zero velocity, so the arm decelerated on every tick.
   - Fix: a two-point trajectory per tick, with the end point at q_cmd + 0.5·Δq. An earlier extrapolation caused a +33% velocity overshoot.
   - Evidence: E1 3/3 after the floor fix.
7. **Timer latch.**
   - Symptom: the reference width W0 was latched at the open width, or never.
   - Cause: a 0.5 s timer, not tied to contact.
   - Fix: latch only after 3 ticks of finger *and* arm stillness, clear of the finger stops, with a valid probe; 1.5 s timeout.
   - Evidence: W0 89.3–92.0 px with dy_rel ≈ 0 in 8/8 episodes.
8. **DART drops `<mimic>` → finger jam.**
   - Symptom: one finger stuck at each stop (31 mm asymmetry) in 47/48 episodes.
   - Cause: the centring controller is the only finger coupling, and during an open command it pushed the stuck finger closed (−1.325 N).
   - Fix: no centring while opening; K 150 → 400 N/m, D 7.5 → 10.
   - Evidence: asymmetry 0.1–1.7 mm.
9. **Gripper through the table.**
   - Symptom: gripper links ended up at z −0.147 m and the RTF fell to 0.04–0.12.
   - Cause: the policy pressed the arm into the table and nothing stopped it.
   - Fix: a workspace floor (FK on the URDF chain, checked on both trajectory points; 0.0278 m, later 0.024 m) and `sim_watchdog.py`, which invalidates and restarts a run if RTF < 0.25 for 60 s or a link goes below z −0.05 m.
   - Evidence: corrupted runs were moved aside, never scored.
10. **False SLIP while opening.**
    - Symptom: 3,273 SLIP ticks; 8/12 soft + light episodes over-gripped (Phase 4 `full`).
    - Cause: fingers opening wider than W0 move the markers (dy_rel 20–34 px).
    - Fix: ignore slip when `eps_vis` < −0.05.
    - Evidence: over-grip 0/2 in fix_guard; 0/1 scorable first attempts in fix_guard_g01 (0/2 saved).
11. **Camera-strain lag.**
    - Symptom: stiff blocks were judged soft.
    - Cause: after a 6 → 0.3 N step, stale frames still showed eps ≈ 0.118.
    - Fix: an 80 ms `soft_cooldown` after high force.
    - Evidence: false-soft rate on stiff blocks 0%.
12. **HOME stall from padded windows.**
    - Symptom: every episode sat at HOME for about 40 steps.
    - Cause: padded HOME windows were labelled Δq = 0, which made "don't move" a fixed point. Zero also sits on a bin edge, giving +0.0006 rad/step of drift.
    - Fix: drop stationary HOME rows; add a zero-bin deadband.
    - Evidence: first grip at step 55–63 → 20–21; joint1 drift +0.033 → 0.000 rad.
13. **No proprioception → proprio token.**
    - Symptom: grasp errors of 0.2–0.45 rad, 12–22 grip flips per episode, P_STIFF_1 0/24.
    - Cause: with images only, holds are non-Markovian.
    - Fix: a 7-D proprio token; retrained `stage2_g03`.
    - Evidence: wrong bin 0% in smoke_stage2b, fix_guard and fix_guard_g01 (see the copycat caveat for the offline numbers).
14. **ONNX thread contention.**
    - Symptom: 30.2 / 47.3 ms live vs 8.5 / 12.4 ms idle.
    - Cause: ONNX Runtime's default thread pool competed with Gazebo.
    - Fix: 2 intra-op threads.
    - Evidence: 23.7 / 32.9 ms. PyTorch CUDA next to Gazebo measured 321 / 458 ms and was rejected.
15. **WSLg GPU memory exhaustion.**
    - Symptom: after about 10 Gazebo GUI restarts, `OGRE EXCEPTION: Out of GPU memory`.
    - Cause: WSLg had not released the previous GUI's GPU memory.
    - Fix: `restart_sim.sh` waits 20 s, watches for a GUI crash and retries 3 times. When even that fails, the only recovery is `wsl --shutdown` on Windows.
    - Evidence: hard stop on 5 Dec after about 10 restarts (`DECISION_LOG.md`).

## Repository structure

```
docker/                     Dockerfile (osrf/ros:jazzy-desktop + gz_ros2_control, PyTorch cu121, ONNX Runtime), compose file
ros2_ws/src/
  rt1_sim_bringup/          sim_arena.launch.py, sorting_arena.sdf, arm + dual-camera URDF, mystery_block.sdf.xacro,
                            controllers.yaml, sim_helpers.sh, sweep_finger_damping.sh
  rt1_gripper_controller/   gripper_centering_controller.cpp: C++ ros2_control force + centring controller
  rt1_interfaces/           ProbeMetrics, FsmStatus, EpisodeInfo messages
  rt1_data_pipeline/        dual_cam_stitcher_node.cpp, probe_metrics(_node).cpp, probe_controller_node.cpp (expert FSM),
                            mystery_spawner.py, episode_logger.py, collect_episodes.py, audit/replay tools, collection.launch.py
  rt1_physics_policy/
    rt1_physics_policy/     model_rt1_lite.py, film_backbone.py, token_learner.py, action_tokenizer.py, dataset.py,
                            train.py, physics_loss.py, physics_guardrail.py, validate_offline.py, export_quantize.py,
                            embed_prompts.py, summarize_eval.py, config.py
    scripts/                live_inference_node.py (policy + guardrail + executor), run_closed_loop_eval.sh,
                            sim_watchdog.py, restart_sim.sh
    launch/                 policy_eval.launch.py
    test/                   test_policy.py (32 tests)
docs/                       RESULTS.md, ENGINEERING_LOG.md, media/demo.gif
```

Data (`data/`) and model weights (`*.pt`, `*.onnx`) are not in git.

## Setup & reproduction

The steps below were taken from the launch files and scripts. **Only the unit tests were re-run while packaging this repository.** Everything else is marked *not re-verified*: it is how the results were produced, but it has not been re-run from a clean checkout. The paths assume the container layout: `/workspace/ros2_ws` and `/workspace/data`.

```bash
# 1. Container (Windows 11 + WSL2 + Docker Desktop, NVIDIA driver with WSL support)
cd docker && docker compose up -d
docker compose exec sim bash

# 2. Build (inside the container)                                          # not re-verified
cd /workspace/ros2_ws && colcon build --symlink-install && source install/setup.bash

# 3. Unit tests                                                            # verified: 32 passed
cd /workspace/ros2_ws/src/rt1_physics_policy && python3 -m pytest -q test && cd /workspace/ros2_ws

# 4. Simulation (GUI; add gui:=false to run headless)                      # not re-verified
ros2 launch rt1_sim_bringup sim_arena.launch.py

# 5. Expert data collection (second terminal; sim running)                 # not re-verified
ros2 launch rt1_data_pipeline collection.launch.py split:=train
ros2 run rt1_data_pipeline collect_episodes.py --ros-args -p use_sim_time:=true -p split:=train

# 6. Prompt embeddings, training, offline validation, export               # not re-verified
python3 -m rt1_physics_policy.embed_prompts
python3 -m rt1_physics_policy.train --run-name stage2_g03 --lambda-grip 0.3 --epochs 12
python3 -m rt1_physics_policy.validate_offline --run /workspace/data/runs/stage2_g03
python3 -m rt1_physics_policy.export_quantize --run /workspace/data/runs/stage2_g03 --precisions fp32

# 7. Closed-loop development run: 8 episodes, one per cell (sim running)   # not re-verified
ros2 launch rt1_physics_policy policy_eval.launch.py config:=my_run \
    run_dir:=/workspace/data/runs/stage2_g03 guardrail:=true episodes_per_cell:=1 max_policy_steps:=138
ros2 run rt1_data_pipeline collect_episodes.py --ros-args -p use_sim_time:=true \
    -p data_root:=/workspace/data/closed_loop -p split:=my_run -p num_episodes:=8 -p episode_timeout_s:=1200.0
```

Notes:
- `train.py` defaults to 20 epochs and λ_grip 0. The flags above match `stage2_g03`'s `train_config.json`.
- `run_closed_loop_eval.sh` (4 configs × 48 episodes, watchdog, resume) is still set up for the Phase 4 models `sweep_g0.3` and `route_w5`. The Stage 2 dev runs used `policy_eval.launch.py` directly, as in step 7.
- `summarize_eval` prints the results table and **overwrites** `data/closed_loop/results.csv`.
- Training fits in 4 GB of VRAM (0.57 GB peak allocated for `stage2_g03`, from `log.csv`). Live inference uses ONNX on the CPU.

## Limitations

- **Simulation only.** Nothing here has run on hardware.
- **n = 8 development results on the tuning set.** Every Stage 1 + 2 closed-loop number comes from the same 8 episodes (seed 9012) used to tune the fixes. The final config is 4/8 on first attempts (95% CI 22–78%), or 5/8 with one rerun. There is no held-out evaluation.
- **Copycat caveat.** The offline 99.8% grip accuracy is inflated because the current force is an input and the next force is the target.
- **Train/eval mismatch:** `position_proportional_gain` is 0.04 at evaluation but was 0.01 when the expert data was collected. Untested.
- **Heavy blocks** (0.45–0.49 kg) often drop mid-swing: success 1/4 in fix_guard and 2/4 (first attempts) in fix_guard_g01.
- **P_STIFF_1 is weak:** 1/4 first attempts in fix_guard_g01 (the policy wanders off the expert's state distribution).
- **Possible proprioceptive shortcut (not ablated).** The Stage 2 policy also receives finger positions (`gripper_pos`). At 2 N a soft k = 400 N/m block compresses about 5 mm per plate (4.975 mm, Phase 1). The policy may therefore read stiffness from proprioception instead of vision. No ablation has been run, so the Stage 2 results cannot be attributed to vision.
- **Executor ceiling not re-measured** after the Stage 1 executor fixes. "~9–10/11" is extrapolated from 4/5 previously failing E1 episodes now landing; the measured ceiling is 5/11 (Phase 4 executor).
- **INT8 export is broken** (12.6% bin agreement).
- **CUDA execution provider unavailable** in the container (`libcublasLt.so.13` missing), so inference runs on the CPU. PyTorch CUDA next to Gazebo was 10× slower.
- **WSLg GPU memory** is exhausted after repeated Gazebo GUI restarts and needs `wsl --shutdown`.

## Future work

- Held-out evaluation, guardrail ON vs OFF: a new seed, n = 48 per config, with 95% CIs.
- Proprio ablation: zero `gripper_pos` at inference and re-run the routing and G4 checks to test whether stiffness is read from vision.
- Train `stage2_g0` (λ_grip 0) to complete the 4-config G5 table (full / no_guardrail / no_physics / baseline).
- Action chunking (predicting several steps with temporal ensembling) to reduce compounding drift.
- Noise-injected demonstrations or DAgger, so the policy sees recovery states.
- RL fine-tuning for placement.
- A v2 redesign aimed at latency and robustness of the control loop.

## References

- A. Brohan et al., "RT-1: Robotics Transformer for Real-World Control at Scale," 2022.
- E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville, "FiLM: Visual Reasoning with a General Conditioning Layer," 2018.
- M. S. Ryoo, A. J. Piergiovanni, A. Arnab, M. Dehghani, A. Angelova, "TokenLearner: What Can 8 Learned Tokens Do for Images and Videos?," 2021.
- A. Howard et al., "Searching for MobileNetV3," 2019.
- ROBOTIS, OpenMANIPULATOR-X (robot platform and documentation).
- S. Macenski, T. Foote, B. Gerkey, C. Lalancette, W. Woodall, "Robot Operating System 2: Design, Architecture, and Uses in the Wild," 2022.
- Open Robotics, Gazebo (Harmonic) simulator.

## Author

Piyush Mishra · [github.com/peeyushkumarmisra](https://github.com/peeyushkumarmisra) · [linkedin.com/in/pkm29](https://linkedin.com/in/pkm29)

Licence: [MIT](LICENSE)
