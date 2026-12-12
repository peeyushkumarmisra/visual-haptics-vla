# Changelog

Simulation-only research prototype. Closed-loop numbers below are development results (n = 8, on the tuning episodes) unless stated otherwise. See `docs/RESULTS.md`.

## v1.0: Stage 1 + 2 and packaging (12 Dec 2026)

Code: commit `e690abe` (see the note below). Packaging: README, docs, licence.

**Stage 1: runtime fixes**
- Gripper centring controller: centring off while opening; K 150 → 400 N/m, D 7.5 → 10.
- Physics guardrail:
  - physical `gripping` separated from requested `holding`
  - `min_grip_eps` (no slip while the fingers are wider than W0)
  - `soft_cooldown` after high force
  - `in_carry` keeps the carry force when the probe is out of view
  - 2.05 N soft-probe tolerance
  - `in_soft_carry`
  - 32 unit tests
- Latch needs finger and arm stillness; 1.5 s pre-latch timeout.
- Executor: p2 = q_cmd + 0.5·Δq; the floor holds all joints; `floor_z_m` 0.024 m; E1 replay start-offset alignment.

**Stage 2: model and inference**
- 7-D proprio token (9 tokens per frame); stationary HOME rows filtered; zero-bin deadband.
- `stage2_g03` retrained (λ_grip 0.3, 12 epochs).
- `check_done` follows grip → route → release → retreat.
- ONNX Runtime capped at 2 intra-op threads.

**Results (development, n = 8, same 8 tuning episodes, seed 9012)**
- fix_guard_g01: 4/8 success on first attempts (95% CI 22–78%); 5/8 with one rerun of episode 0.
- Over-grip 0/1 scorable first attempts (0/2 in the saved episodes), 0% wrong bin; p50 / p95 23.7 / 32.9 ms.
- The Stage 2 policy also receives finger positions, so stiffness may be read from proprioception; not ablated.
- No held-out evaluation yet.

**Packaging**
- README, `docs/RESULTS.md`, `docs/ENGINEERING_LOG.md`, MIT licence, `.gitignore` update.
- Comment-only fix in `run_closed_loop_eval.sh`.

> **Note on commit `e690abe`.** Its message is the placeholder `<what you changed, in a line>`. It contains the Stage 1 + 2 code changes listed above: `gripper_centering_controller.cpp`, `controllers.yaml`, `physics_guardrail.py`, `live_inference_node.py`, `model_rt1_lite.py`, `dataset.py`, `train.py`, `export_quantize.py`, `validate_offline.py`, `config.py` and `test_policy.py`.

## v0.4: Phase 4 closed-loop bring-up (5–9 Dec 2026)

Commit `4bb1115`.
- Executor fixes:
  - F2: contact latch
  - F3: cap scope
  - F5: setpoint integration with a wind-up guard
  - F6: two-point continuous trajectories
  - F7: workspace floor
- E1 expert-action replay tool, `sim_watchdog.py`, `restart_sim.sh` and the resumable `run_closed_loop_eval.sh`.
- Results (superseded):
  - `full` n = 48: 0/48 success, over-grip 8/12 soft + light episodes, 47/48 finger jam
  - E1 executor ceiling: 5/11

## v0.3: Phase 3 model and training (29–30 Nov 2026)

Commits `e02409f`, `95f725f`, `e82584d`, `47d8309`.
- `rt1_physics_policy` package: RT1-Lite (FiLM-MobileNetV3-Small, TokenLearner, frame-causal transformer), action tokenizer, physics grip loss, guardrail, ONNX export, live inference node, 23 unit tests.
- Routing-belief head, whitened prompt embeddings, precise BatchNorm: G4 PASS (prompt-swap flip 100% / 96.9%).
- λ_grip sweep 0 / 0.1 / 0.3 / 1.0.

## v0.2: Phase 2 data pipeline (22–28 Nov 2026)

Commits `fcc472b`, `dcc48aa`, `c41ccf6`, `4a6c391`, `e56ec01`, `646a103`.
- Dual-camera stitcher (224×224), probe metrics (`eps_vis`, `dy_rel`), `rt1_interfaces` messages.
- Expert FSM with a visual squeeze probe, mystery-block spawner, episode logger, collector, audit and replay tools.
- G3 PASS: train 299/304 usable, eval 64/64, replay 3/3.

## v0.1: Phases 0–1 environment and contact physics (14 Nov 2026)

Commits `a4fcda5`, `0ad2f3c`.
- Docker environment (ROS 2 Jazzy, Gazebo Harmonic, WSL2), sorting arena, dual cameras, effort-controlled gripper, spring-plate block.
- G2 PASS: measured/predicted compression ratio 0.9950 (k 100–2000 N/m); mass threshold matches the friction prediction.
