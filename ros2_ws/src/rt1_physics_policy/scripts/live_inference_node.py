#!/usr/bin/env python3
# =============================================================================
# live_inference_node.py   (4.4)
# -----------------------------------------------------------------------------
# Target:
#   Run the ONNX policy in closed loop in Gazebo, in place of the expert FSM.
#   It offers the FSM's interface (/fsm/run_episode, /fsm/status), so the Phase 2
#   spawner, logger and collector run the evaluation unchanged.
#
# Physics / Math Implemented:
#   - 5 Hz policy tick (SIM time): ring buffer of the last 6 canvases (episode
#     start padded with the first frame, as in training) -> ONNX -> argmax bins
#     -> [dq (4 joints, rad), F (N)].
#   - Arm: q_cmd <- clip(q_cmd + dq, q_meas - w, q_meas + w), sent as a 0.2 s
#     trajectory. Integrating the COMMAND avoids gravity sag accumulating at
#     every re-target; the window w stops wind-up if the arm is blocked.
#   - 50 Hz control tick: guardrail on the held force with the LATEST probe
#     metrics, publish the force (continuously re-asserted, like the FSM).
#   - Measurement protocol (always on, guardrail or not, so ablations stay
#     comparable): W0 is latched 0.5 s after the first contact command, and no
#     squeeze above contact force is passed before it is latched. Without this,
#     eps_vis has no reference and the crush metric is undefined.
#   - MICRO_LIFT is not detected: the slip rule applies whenever the block is
#     gripped, since slipping is a hazard in every gripped phase.
#   - Episode end: DONE once the gripper has gripped, re-opened, and the arm has
#     been within 0.05 rad of home for 1 s; FAILED after max_policy_steps.
#
# Inputs & Outputs:
#   Sub : /stitched_canvas/image_raw (rgb8), /joint_states, /probe/metrics, /episode/info (latched)
#   Srv : /fsm/run_episode (std_srvs/Trigger)
#   Cli : /probe/latch_reference, /probe/clear_reference
#   Pub : /fsm/status (50 Hz), /arm_controller/joint_trajectory, /gripper/force_cmd
#   File: <guardrail_log_dir>/episode_XXXXX.json (interventions, latency)
# =============================================================================

import json
import time
import rclpy
import threading
import collections
import numpy as np
from pathlib import Path

from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import Image, JointState
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

from rt1_physics_policy.dataset import preprocess_frames
from rt1_physics_policy.export_quantize import make_session   # imports torch first (CUDA libs)
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.config import EMBEDDINGS_PATH, NUM_FRAMES
from rt1_physics_policy.physics_guardrail import GuardrailConfig, ProbeState, guard_grip_force

from rt1_interfaces.msg import EpisodeInfo, FsmStatus, ProbeMetrics
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


ARM_JOINTS  = ("joint1", "joint2", "joint3", "joint4")
RUNNING     = FsmStatus.APPROACH            # status code shown while the policy drives
RESTING     = (
    FsmStatus.IDLE, 
    FsmStatus.DONE, 
    FsmStatus.FAILED
)
STATE_NAMES = {
    FsmStatus.IDLE: "IDLE", 
    FsmStatus.HOME: "HOME", 
    RUNNING: "POLICY",
    FsmStatus.DONE: "DONE", 
    FsmStatus.FAILED: "FAILED"
}


def image_to_rgb(msg):
    if msg.encoding != "rgb8":
        raise ValueError(f"expected rgb8, got {msg.encoding}")
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3).copy()

def to_duration(seconds):
    return Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))


class LiveInference(Node):

    def __init__(self):
        super().__init__("live_inference_node")
        # --- 1. PARAMETERS ---
        declare                 = self.declare_parameter
        run_dir                 = Path(declare("run_dir", "").value)
        self.precision          = declare("precision", "fp32").value
        providers               = list(declare(
            "providers", 
            [
                "CUDAExecutionProvider", 
                "CPUExecutionProvider"
            ]
        ).value)
        embeddings_path         = declare(
            "embeddings_path", 
            str(EMBEDDINGS_PATH)
        ).value
        self.guardrail_enabled  = bool(declare("guardrail_enabled", True).value)
        self.guard              = GuardrailConfig(
            eps_max             = float(declare("eps_max", -1.0).value),
            slip_threshold_px   = float(declare("slip_threshold_px", 6.0).value),
            contact_force_n     = float(declare("contact_force_n", 0.3).value),
            regrasp_force_n     = float(declare("regrasp_force_n", 4.5).value),
            max_force_n         = float(declare("max_force_n", 7.0).value),
            metrics_max_age_s   = float(declare("metrics_max_age_s", 0.1).value))
        if self.guardrail_enabled and self.guard.eps_max <= 0.0:
            raise ValueError("guardrail_enabled needs eps_max > 0 (from physics_stats)")
        self.open_force_n       = float(declare("open_force_n", -1.0).value)
        self.home_pose          = np.array(declare("pose_home", [0.0, -1.0, 0.3, 0.7]).value)
        self.home_time_s        = float(declare("home_time_s", 1.0).value)
        self.policy_period_s    = 1.0 / float(declare("policy_rate_hz", 5.0).value)
        self.max_policy_steps   = int(declare("max_policy_steps", 200).value)
        self.joint_window_rad   = float(declare("joint_window_rad", 0.15).value)
        self.latch_settle_s     = float(declare("latch_settle_s", 0.5).value)
        self.max_frame_age_s    = float(declare("max_frame_age_s", 0.25).value)
        self.done_tolerance_rad = float(declare("done_tolerance_rad", 0.05).value)
        self.done_hold_s        = float(declare("done_hold_s", 1.0).value)
        self.log_dir            = Path(declare("guardrail_log_dir", "/workspace/data/closed_loop/guardrail").value)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # --- 2. MODEL ---
        onnx_path               = run_dir / f"model_{self.precision}.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"{onnx_path}: set run_dir, run export_quantize first")
        self.session            = make_session(onnx_path, providers)
        self.tokenizer          = ActionTokenizer.load(run_dir / "tokenizer.json")
        self.embeddings         = load_embeddings(embeddings_path)
        self.get_logger().info(
            f"{onnx_path} on {self.session.get_providers()[0]}, "
            f"guardrail {'ON' if self.guardrail_enabled else 'OFF'}"
        )
        # --- 3. STATE ---
        self.lock               = threading.Lock()
        self.latest_image       = None
        self.latest_joints      = {}
        self.latest_metrics     = None
        self.episode_info       = None
        self.phase              = FsmStatus.IDLE
        self.phase_start        = self.get_clock().now()
        self.episode_id         = 0
        self.last_run_id        = None
        self.failure_code       = ""
        self.label              = ""
        self.reset_episode_memory()
        # --- 4. ROS INTERFACES (inference runs in its own thread group) ---
        sensors                 = ReentrantCallbackGroup()
        control                 = MutuallyExclusiveCallbackGroup()
        policy                  = MutuallyExclusiveCallbackGroup()
        latched                 = QoSProfile(
                                    depth=1, 
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                    reliability=ReliabilityPolicy.RELIABLE
                                )
        self.create_subscription(
            Image, "/stitched_canvas/image_raw", 
            self.on_image, 10, callback_group=sensors
        )
        self.create_subscription(
            JointState, "/joint_states", 
            self.on_joints, 10, callback_group=sensors
        )
        self.create_subscription(
            ProbeMetrics, "/probe/metrics", 
            self.on_metrics, 10, callback_group=sensors
        )
        self.create_subscription(
            EpisodeInfo, "/episode/info", 
            self.on_info, latched, callback_group=sensors
        )
        self.create_service(
            Trigger, "/fsm/run_episode", 
            self.on_run_episode, callback_group=control
        )
        self.status_pub         = self.create_publisher(
                                    FsmStatus, "/fsm/status", 10
                                )
        self.arm_pub            = self.create_publisher(
                                    JointTrajectory, "/arm_controller/joint_trajectory", 10
                                )
        self.grip_pub           = self.create_publisher(
                                    Float64, "/gripper/force_cmd", 10
                                )
        self.latch_client       = self.create_client(
                                    Trigger, "/probe/latch_reference", callback_group=sensors
                                )
        self.clear_client       = self.create_client(
                                    Trigger, "/probe/clear_reference", callback_group=sensors
                                )
        self.create_timer(
            0.02, self.on_control_tick, 
            callback_group=control
        )
        self.create_timer(
            self.policy_period_s, self.on_policy_tick, 
            callback_group=policy
        )

    def reset_episode_memory(self):
        self.frames             = collections.deque(maxlen=NUM_FRAMES)
        self.prompt             = None
        self.q_cmd              = None
        self.force_request      = self.open_force_n
        self.force_applied      = self.open_force_n
        self.policy_steps       = 0
        self.seen_grip          = False
        self.slip_latched       = False
        self.contact_since      = None
        self.last_latch_call    = None
        self.home_since         = None
        self.events             = []
        self.rule_ticks         = collections.Counter()
        self.last_rule          = ""
        self.latencies_ms       = []
        self.stale_frames       = 0

    # --- 5. CALLBACKS: CACHES -----------------------------------------------------
    def on_image(self, msg):
        self.latest_image       = msg

    def on_joints(self, msg):
        for name, position in zip(msg.name, msg.position):
            self.latest_joints[name] = position

    def on_metrics(self, msg):
        self.latest_metrics     = msg

    def on_info(self, msg):
        self.episode_info       = msg

    # --- 6. HELPERS -------------------------------------------------------------------
    def seconds_since(self, stamp_time, now):
        return (now - stamp_time).nanoseconds * 1e-9

    def joint_vector(self):
        if not all(j in self.latest_joints for j in ARM_JOINTS):
            return None
        return np.array([self.latest_joints[j] for j in ARM_JOINTS])

    def send_arm(self, positions, duration_s):
        point                   = JointTrajectoryPoint(
                                    positions=[float(v) for v in positions],
                                    time_from_start=to_duration(duration_s)
                                )
        self.arm_pub.publish(
            JointTrajectory(
                joint_names=list(ARM_JOINTS), 
                points=[point]
            )
        )

    def publish_grip(self, force_n):
        self.grip_pub.publish(
            Float64(
                data=float(force_n)
            )
        )

    def enter(self, phase):
        self.phase = phase
        self.phase_start = self.get_clock().now()

    # --- 7. EPISODE START (same contract as the expert FSM) ---------------------------
    def on_run_episode(self, request, response):
        del request
        with self.lock:
            info                = self.episode_info
            if self.phase not in RESTING:
                response.success, response.message = False, 
                f"busy in {STATE_NAMES[self.phase]}"
            elif info is None:
                response.success, response.message = False, 
                "no /episode/info yet: call /episode/next first"
            elif info.episode_id == self.last_run_id:
                response.success, response.message = False, 
                "episode already run: call /episode/next first"
            elif info.prompt_id not in self.embeddings:
                response.success, response.message = False, 
                f"no embedding for {info.prompt_id}"
            else:
                self.reset_episode_memory()
                self.prompt     = self.embeddings[info.prompt_id][None, :]
                self.episode_id = self.last_run_id = info.episode_id
                self.failure_code= "", 
                self.label      = "reset"
                self.enter(FsmStatus.HOME)
                self.clear_client.call_async(Trigger.Request())
                self.send_arm(self.home_pose, self.home_time_s)
                response.success, response.message = True, 
                f"started episode {info.episode_id}"
        return response

    # --- 8. 50 Hz CONTROL TICK -----------------------------------------------------
    def on_control_tick(self):
        now = self.get_clock().now()
        with self.lock:
            if self.phase == FsmStatus.HOME:
                self.publish_grip(self.open_force_n)
                if self.seconds_since(self.phase_start, now) >= self.home_time_s + 0.3:
                    joints          = self.joint_vector()
                    if joints is None:
                        self.finish(FsmStatus.FAILED, "NO_JOINT_STATES")
                    else:
                        self.q_cmd  = joints.copy()
                        self.label  = "policy"
                        self.enter(RUNNING)
            elif self.phase == RUNNING:
                self.apply_guardrail(now)
                self.update_latch(now)
                self.check_done(now)
            self.publish_status(now)

    def apply_guardrail(self, now):
        metrics                     = self.latest_metrics
        latched                     = bool(metrics is not None and metrics.reference_latched)
        requested                   = self.force_request
        if requested > self.guard.contact_force_n and not latched:
            requested               = self.guard.contact_force_n    # measurement protocol, not a safety rule
        if self.guardrail_enabled:
            if metrics is None:
                probe               = ProbeState(False, False, 0.0, 0.0, float("inf"))
            else:
                probe               = ProbeState(
                                        bool(metrics.valid), 
                                        latched, 
                                        float(metrics.eps_vis),
                                        float(metrics.dy_rel_px),
                                        self.seconds_since(Time.from_msg(metrics.header.stamp), now)
                                    )
            safe, rule, self.slip_latched = guard_grip_force(
                                                requested, self.force_applied, 
                                                probe, self.guard, self.slip_latched
                                            )
        else:
            safe, rule              = requested, ""
        if rule and abs(safe - requested) > 1e-9:            # the command was changed
            self.rule_ticks[rule] += 1
            if rule != self.last_rule:
                event               = {
                    "t_sim"         : now.nanoseconds * 1e-9, 
                    "step"          : self.policy_steps, 
                    "rule"          : rule,
                    "requested_n"   : requested, 
                    "safe_n"        : safe,
                    "eps_vis"       : float(metrics.eps_vis) if metrics else None,
                    "dy_rel_px"     : float(metrics.dy_rel_px) if metrics else None
                }
                self.events.append(event)
                self.get_logger().info(
                    f"[ep {self.episode_id}] guardrail {rule}: "
                    f"{requested:.2f} -> {safe:.2f} N"
                )
            self.last_rule          = rule
        else:
            self.last_rule          = ""
        self.force_applied          = safe
        if safe >= self.guard.contact_force_n:
            self.seen_grip          = True
        self.publish_grip(safe)

    def update_latch(self, now):
        metrics = self.latest_metrics
        if self.force_applied <= 0.0:
            self.contact_since      = None
            return
        if metrics is not None and metrics.reference_latched:
            return
        if self.contact_since is None:
            self.contact_since      = now
            return
        settled                     = self.seconds_since(
                                        self.contact_since, now
                                        ) >= self.latch_settle_s
        retry_due                   = self.last_latch_call is None or self.seconds_since(
                                        self.last_latch_call, now
                                        ) >= 1.0
        if settled and retry_due:
            self.latch_client.call_async(Trigger.Request())
            self.last_latch_call    = now

    def check_done(self, now):
        joints                      = self.joint_vector()
        at_home                     = joints is not None and np.max(
                                        np.abs(joints - self.home_pose)
                                    ) < self.done_tolerance_rad
        if self.seen_grip and self.force_applied < 0.0 and at_home:
            if self.home_since is None:
                self.home_since = now
            elif self.seconds_since(self.home_since, now) >= self.done_hold_s:
                self.finish(FsmStatus.DONE, "")
        else:
            self.home_since = None

    # --- 9. 5 Hz POLICY TICK -----------------------------------------------------------
    def on_policy_tick(self):
        with self.lock:
            if self.phase != RUNNING:
                return
            image                   = self.latest_image, 
            prompt                  = self.prompt
            now                     = self.get_clock().now()
            if (image is None or self.seconds_since(Time.from_msg(image.header.stamp), now)
                    > self.max_frame_age_s):
                self.stale_frames += 1                       # skip: the arm finishes its last 0.2 s move
                return
            self.frames.append(image_to_rgb(image))
            window                  = list(self.frames)
        window                      = [window[0]] * (NUM_FRAMES - len(window)) + window
        feed                        = {
                                        "frames": preprocess_frames(np.stack(window))[None], 
                                        "prompt_embedding": prompt
                                    }
        start                       = time.perf_counter()
        logits                      = self.session.run(None, feed)[0] # runs outside the lock: 50 Hz tick continues
        latency_ms                  = 1e3 * (time.perf_counter() - start)
        action                      = self.tokenizer.decode(logits[0].argmax(axis=-1))
        with self.lock:
            if self.phase != RUNNING:
                return
            self.latencies_ms.append(latency_ms)
            joints                  = self.joint_vector()
            if joints is not None:
                self.q_cmd          = np.clip(
                                        self.q_cmd + action[:4], 
                                        joints - self.joint_window_rad,
                                        joints + self.joint_window_rad
                                    )
                self.send_arm(self.q_cmd, self.policy_period_s)
            self.force_request      = float(action[4])
            self.policy_steps      += 1
            if self.policy_steps >= self.max_policy_steps:
                self.finish(FsmStatus.FAILED, "POLICY_MAX_STEPS")

    # --- 10. EPISODE END ---------------------------------------------------------------
    def finish(self, phase, failure_code):
        self.failure_code           = failure_code
        self.label                  = failure_code or "done"
        self.enter(phase)
        self.force_request = self.force_applied = self.open_force_n
        self.publish_grip(self.open_force_n)
        if phase == FsmStatus.FAILED:
            self.send_arm(self.home_pose, 3.0)               # park clear of the next spawn
        latencies = np.array(self.latencies_ms) if self.latencies_ms else np.array([np.nan])
        record = {
            "episode_id"        : int(self.episode_id), 
            "final"             : STATE_NAMES[phase], 
            "failure_code"      : failure_code,
            "precision"         : self.precision, 
            "guardrail_enabled" : self.guardrail_enabled,
            "eps_max"           : self.guard.eps_max, 
            "policy_steps"      : self.policy_steps,
            "stale_frames"      : self.stale_frames, 
            "interventions"     : len(self.events),
            "intervention_ticks": dict(self.rule_ticks), 
            "events"            : self.events,
            "latency_ms"        : {
                                    "p50": float(np.nanpercentile(latencies, 50)),
                                    "p95": float(np.nanpercentile(latencies, 95)),
                                    "values": [round(v, 2) for v in self.latencies_ms]
                                },
        }
        (self.log_dir / f"episode_{self.episode_id:05d}.json").write_text(
                                                                    json.dumps(record, indent=1)
                                                                )
        self.get_logger().info(
            f"[ep {self.episode_id}] {STATE_NAMES[phase]} {failure_code} "
            f"after {self.policy_steps} steps, {len(self.events)} interventions"
        )

    def publish_status(self, now):
        status                      = FsmStatus()
        status.header.stamp         = now.to_msg()
        status.episode_id           = int(self.episode_id)
        status.state                = self.phase
        status.state_name           = STATE_NAMES[self.phase]
        status.step_label           = self.label
        status.failure_code         = self.failure_code
        status.grip_force_cmd_n     = float(self.force_applied)
        self.status_pub.publish(status)


def main():
    rclpy.init()
    node                            = LiveInference()
    executor                        = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
