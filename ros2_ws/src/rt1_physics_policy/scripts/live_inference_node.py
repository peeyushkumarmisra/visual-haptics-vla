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
#   - Arm (F5, setpoint integration): q_cmd <- q_cmd + clip(dq, action limits),
#     then the wind-up guard q_cmd <- clip(q_cmd, q_meas - g, q_meas + g),
#     g = windup_guard_rad = 0.5, sent as a 0.2 s trajectory. Integrating the
#     COMMAND avoids gravity sag accumulating at every re-target. The step limit
#     is the tokenizer's (the training data's) range; the guard only stops
#     wind-up if the arm is blocked. History: a window centred on q_meas
#     (0.15, then 0.35 rad) coupled the arm's tracking lag into the step size:
#     at full-size steps the lag reaches 0.18 rad, so the clip dropped expert
#     motion that integrated deltas never recover (E1, P6/P7).
#   - Executor (F6, continuous velocity): each policy tick sends ONE trajectory
#     with two points: p1 = q_cmd at T with velocity dq_applied / T, and
#     p2 = clip(q_cmd + dq_applied, q_meas +/- g) at 2T with zero velocity
#     (T = policy period, dq_applied = q_cmd(t) - q_cmd(t-1)). The arm keeps
#     moving through p1 instead of stopping every 0.2 s; p2 only matters if
#     the next tick is late. Home/park moves stay single-point, zero velocity.
#     A single zero-velocity point per tick made the arm stop and go: lead up
#     to 0.40 rad and replayed blocks dropped mid-swing (E1 with F5, P8).
#   - Logged per episode: arm_controller WARN/ERROR lines from /rosout
#     (trajectory rejections) and "grip lost" events (both fingers at the
#     closed stop while the applied force is > 0).
#   - Workspace floor (F7): after the step limit and wind-up guard, the gripper
#     tip height of the new q_cmd is computed by forward kinematics of the URDF
#     chain; below floor_z, joints 2-4 hold the previous q_cmd for that tick
#     (joint 1 and the grip still apply). The extrapolated point p2 gets the
#     same check. floor_z = lowest expert tip z over all Phase 2 train and eval
#     episodes (0.0328 m) - 5 mm. Without it the policy pushed the gripper
#     into and then through the table: DART slowed to RTF 0.05 and the arm
#     stayed trapped under the table top (step 2, 5 Dec).
#   - 50 Hz control tick: guardrail on the held force with the LATEST probe
#     metrics, publish the force (continuously re-asserted, like the FSM).
#     GuardState (soft seen / slip seen / slip latched) persists per episode.
#   - Measurement protocol: W0 is latched once the fingers have SETTLED on the
#     block (force > 0, both fingers moved < 0.2 mm per 20 ms tick for 3 ticks,
#     neither within 1 mm of a joint stop, probe valid), retried every 1 s.
#     A fixed 0.5 s timer latched mid-closing or on open fingers (W0 ~ open
#     width), so eps_vis was meaningless. The latch is requested in every
#     config (for logging); the pre-latch cap at contact force applies only
#     with the guardrail ON, so the no-guardrail ablations are not filtered.
#   - MICRO_LIFT is not detected: the slip rule applies whenever the block is
#     gripped, since slipping is a hazard in every gripped phase.
#   - DEBUG ONLY (E1): replay_episode_dir = an expert episode folder. The ONNX
#     model still runs (same timing), but its output is replaced by the logged
#     expert action [action[k, :4], grip_force_cmd[k+1]], k = first post-HOME
#     row + policy step. Step limit, wind-up guard, send_arm, guardrail and
#     latch unchanged.
#   - Episode end: DONE once the gripper has gripped, re-opened, and the arm has
#     been within 0.05 rad of home for 1 s; FAILED after max_policy_steps.
#
# Inputs & Outputs:
#   Sub : /stitched_canvas/image_raw (rgb8), /joint_states, /probe/metrics, /episode/info (latched),
#         /rosout (arm_controller warnings only)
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
from rcl_interfaces.msg import Log
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

from rt1_physics_policy.dataset import preprocess_frames
from rt1_physics_policy.export_quantize import make_session   # imports torch first (CUDA libs)
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.config import EMBED_PATH, NUMS_FRAMES
from rt1_physics_policy.physics_guardrail import GuardrailConfig, GuardState, ProbeState, guard_grip_force
from rt1_interfaces.msg import EpisodeInfo, FsmStatus, ProbeMetrics
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


ARM_JOINTS  = ("joint1", "joint2", "joint3", "joint4")
FINGER_JOINTS = ("gripper_left_joint", "gripper_right_joint")
TIP_X_M     = 0.0817 + 0.0425 + 0.0225              # F7: finger-tip end along link5 x (URDF joint + collision box)


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def gripper_tip_z(q):
    """F7: world z of the finger tip for arm joints q, from the URDF chain (link1 = world, verified vs Gazebo)."""
    rotation                = _rot_z(q[0])
    position                = np.array([0.012, 0.0, 0.0])
    position                = position + rotation @ np.array([0.0, 0.0, 0.0595]);  rotation = rotation @ _rot_y(q[1])
    position                = position + rotation @ np.array([0.024, 0.0, 0.128]); rotation = rotation @ _rot_y(q[2])
    position                = position + rotation @ np.array([0.124, 0.0, 0.0]);   rotation = rotation @ _rot_y(q[3])
    return float((position + rotation @ np.array([TIP_X_M, 0.0, 0.0]))[2])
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
                                    str(EMBED_PATH)
                                ).value
        self.guardrail_enabled  = bool(declare("guardrail_enabled", True).value)
        defaults                = GuardrailConfig()
        self.guard              = GuardrailConfig(**{name: float(declare(name, value).value)
                                    for name, value in vars(defaults).items()})
        self.open_force_n       = float(declare("open_force_n", -1.0).value)
        self.home_pose          = np.array(declare("pose_home", [0.0, -1.0, 0.3, 0.7]).value)
        self.home_time_s        = float(declare("home_time_s", 1.0).value)
        self.policy_period_s    = 1.0 / float(declare("policy_rate_hz", 5.0).value)
        self.max_policy_steps   = int(declare("max_policy_steps", 200).value)
        self.windup_guard_rad   = float(declare("windup_guard_rad", 0.5).value)         # F5 (was joint_window_rad)
        self.floor_z_m          = float(declare("floor_z_m", 0.0278).value)              # F7 workspace floor (tip z)
        self.finger_still_m     = float(declare("finger_still_m", 0.0002).value)      # per 20 ms tick
        self.finger_still_ticks = int(declare("finger_still_ticks", 3).value)
        self.finger_stop_margin = float(declare("finger_stop_margin_m", 0.001).value)
        self.finger_limits_m    = tuple(declare("finger_limits_m", [-0.011, 0.020]).value)  # URDF lower/upper
        self.max_frame_age_s    = float(declare("max_frame_age_s", 0.25).value)
        self.done_tolerance_rad = float(declare("done_tolerance_rad", 0.05).value)
        self.done_hold_s        = float(declare("done_hold_s", 1.0).value)
        self.log_dir            = Path(declare("guardrail_log_dir", "/workspace/data/closed_loop/guardrail").value)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.replay_dir         = str(declare("replay_episode_dir", "").value)   # DEBUG ONLY (E1)
        self.replay             = self.load_replay(self.replay_dir) if self.replay_dir else None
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
        self.joint_stamp        = None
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
        self.create_subscription(                            # F6: trajectory rejections are only logged
            Log, "/rosout", self.on_rosout,                  # by the controller, so read its log
            QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE), callback_group=sensors
        )
        self.controller_warnings_total = 0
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
        self.frames             = collections.deque(maxlen=NUMS_FRAMES)
        self.prompt             = None
        self.q_cmd              = None
        self.force_request      = self.open_force_n
        self.force_applied      = self.open_force_n
        self.policy_steps       = 0
        self.seen_grip          = False
        self.guard_state        = GuardState()
        self.last_fingers       = None
        self.finger_stamp       = None
        self.still_ticks        = 0
        self.last_latch_call    = None
        self.latch_calls        = []
        self.home_since         = None
        self.events             = []
        self.rule_ticks         = collections.Counter()
        self.last_rule          = ""
        self.latencies_ms       = []
        self.stale_frames       = 0
        self.guard_bind_steps   = 0                          # policy steps where the wind-up guard clipped q_cmd
        self.guard_bind_joints  = np.zeros(len(ARM_JOINTS), dtype=int)
        self.step_limit_steps   = 0                          # policy steps where dq was outside the action limits
        self.max_lead_rad       = np.zeros(len(ARM_JOINTS))  # max |q_cmd - q_meas| after the update
        self.floor_bind_steps   = 0                          # F7: policy steps where the floor held joints 2-4
        self.floor_bind_p2      = 0                          # F7: ticks where the extrapolated p2 was held
        self.min_cmd_tip_z      = float("inf")               # F7: lowest commanded tip z (after the floor)
        self.replay_trace       = []
        self.controller_warnings = []                        # F6: arm_controller WARN/ERROR during the episode
        self.grip_lost          = []                         # F6: both fingers at the closed stop while F > 0
        self.grip_lost_active   = False
        self.guard_onsets       = []                         # logging: probe reading that set soft/slip_seen

    # --- 5. CALLBACKS: CACHES -----------------------------------------------------
    def on_image(self, msg):
        self.latest_image       = msg

    def on_joints(self, msg):
        for name, position in zip(msg.name, msg.position):
            self.latest_joints[name] = position
        self.joint_stamp        = (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def on_metrics(self, msg):
        self.latest_metrics     = msg

    def on_info(self, msg):
        self.episode_info       = msg

    def on_rosout(self, msg):
        if "arm_controller" not in msg.name or msg.level < Log.WARN:
            return
        self.controller_warnings_total += 1
        entry                   = {"t_sim": self.get_clock().now().nanoseconds * 1e-9, "level": int(msg.level),
                                   "msg": msg.msg[:300]}
        with self.lock:
            if self.phase == RUNNING:
                entry["step"]   = self.policy_steps
                self.controller_warnings.append(entry)
        self.get_logger().warn(f"arm_controller [{msg.level}]: {msg.msg[:200]}")

    # --- 6. HELPERS -------------------------------------------------------------------
    def seconds_since(self, stamp_time, now):
        return (now - stamp_time).nanoseconds * 1e-9

    def joint_vector(self):
        if not all(j in self.latest_joints for j in ARM_JOINTS):
            return None
        return np.array([self.latest_joints[j] for j in ARM_JOINTS])

    def load_replay(self, episode_dir):
        """DEBUG ONLY (E1): expert actions from steps.npz, aligned to the first post-HOME row."""
        steps                   = np.load(Path(episode_dir) / "steps.npz")
        fsm, force              = steps["fsm_state"], steps["grip_force_cmd"].astype(np.float64)
        dq                      = np.where(steps["action_valid"][:, None], steps["action"][:, :4], 0.0)
        start                   = int(np.argmax(fsm != FsmStatus.HOME))
        actions                 = np.concatenate([dq[:-1], force[1:, None]], axis=1)   # row k: [dq(k), F(k+1)]
        self.get_logger().warn(
            f"DEBUG REPLAY of {episode_dir}: rows {start}..{len(actions) - 1} replace the ONNX output"
        )
        return {"dir": str(episode_dir), "start": start, "actions": actions}

    def replay_action(self, step):
        row                     = self.replay["start"] + step
        actions                 = self.replay["actions"]
        if row < len(actions):
            return row, actions[row].copy()
        return row, np.concatenate([np.zeros(4), actions[-1:, 4]])   # past the end: hold still, keep the last force

    def finger_vector(self):
        if not all(j in self.latest_joints for j in FINGER_JOINTS):
            return None
        return np.array([self.latest_joints[j] for j in FINGER_JOINTS])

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

    def send_arm_policy(self, q_cmd, dq_applied, joints):
        """F6: p1 = q_cmd at T moving at dq_applied / T; p2 = guarded extrapolation at 2T, at rest."""
        period                  = self.policy_period_s
        p1                      = JointTrajectoryPoint(
                                    positions=[float(v) for v in q_cmd],
                                    velocities=[float(v) for v in dq_applied / period],
                                    time_from_start=to_duration(period)
                                )
        q_next                  = np.clip(q_cmd + dq_applied,
                                          joints - self.windup_guard_rad,
                                          joints + self.windup_guard_rad)
        if gripper_tip_z(q_next) < self.floor_z_m:          # F7: never extrapolate through the floor
            q_next[1:]          = q_cmd[1:]
            self.floor_bind_p2 += 1
        p2                      = JointTrajectoryPoint(
                                    positions=[float(v) for v in q_next],
                                    velocities=[0.0] * len(ARM_JOINTS),
                                    time_from_start=to_duration(2.0 * period)
                                )
        self.arm_pub.publish(
            JointTrajectory(
                joint_names=list(ARM_JOINTS),
                points=[p1, p2]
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
                response.success, response.message = False, f"busy in {STATE_NAMES[self.phase]}"
            elif info is None:
                response.success, response.message = False, "no /episode/info yet: call /episode/next first"
            elif info.episode_id == self.last_run_id:
                response.success, response.message = False, "episode already run: call /episode/next first"
            elif info.prompt_id not in self.embeddings:
                response.success, response.message = False, f"no embedding for {info.prompt_id}"
            else:
                self.reset_episode_memory()
                self.prompt         = self.embeddings[info.prompt_id][None, :]
                self.episode_id     = self.last_run_id = info.episode_id
                self.failure_code   = ""
                self.label          = "reset"
                self.enter(FsmStatus.HOME)
                self.clear_client.call_async(Trigger.Request())
                self.send_arm(self.home_pose, self.home_time_s)
                response.success, response.message = True, f"started episode {info.episode_id}"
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
                self.check_grip_lost(now)
                self.update_latch(now)
                self.check_done(now)
            self.publish_status(now)

    def apply_guardrail(self, now):
        metrics                     = self.latest_metrics
        latched                     = bool(metrics is not None and metrics.reference_latched)
        requested                   = self.force_request
        if self.guardrail_enabled and requested > self.guard.contact_force_n and not latched:
            requested               = self.guard.contact_force_n    # pre-latch cap: guardrail configs only (F3)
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
            previous_state          = self.guard_state
            safe, rule, self.guard_state = guard_grip_force(
                requested, self.force_applied, probe, self.guard, self.guard_state)
            for flag in ("soft_seen", "slip_seen"):           # logging only: the reading that set each flag
                if getattr(self.guard_state, flag) and not getattr(previous_state, flag):
                    self.guard_onsets.append({
                        "flag": flag, "t_sim": now.nanoseconds * 1e-9, "step": self.policy_steps,
                        "applied_n": float(self.force_applied), "requested_n": float(requested),
                        "valid": probe.valid, "latched": probe.latched, "eps_vis": round(probe.eps_vis, 4),
                        "dy_rel_px": round(probe.dy_rel_px, 2), "age_s": round(probe.age_s, 4)})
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

    def check_grip_lost(self, now):
        """F6: both fingers at the closed stop while squeezing = nothing between them (logged once per onset)."""
        fingers                     = self.finger_vector()
        if fingers is None:
            return
        lost                        = (self.force_applied > 0.0
                                       and bool(np.all(fingers <= self.finger_limits_m[0] + 0.0005)))
        if lost and not self.grip_lost_active:
            joints                  = self.joint_vector()
            self.grip_lost.append({
                "t_sim"             : now.nanoseconds * 1e-9,
                "step"              : self.policy_steps,
                "force_n"           : float(self.force_applied),
                "joints"            : [round(float(v), 4) for v in joints] if joints is not None else None
            })
            self.get_logger().warn(
                f"[ep {self.episode_id}] grip lost at step {self.policy_steps}: "
                f"both fingers at the closed stop with {self.force_applied:.2f} N"
            )
        self.grip_lost_active       = lost

    def update_latch(self, now):
        # Finger stillness, measured on each new /joint_states sample seen by this 20 ms tick.
        fingers                     = self.finger_vector()
        if fingers is not None and self.joint_stamp != self.finger_stamp:
            if self.last_fingers is not None:
                moved               = np.max(np.abs(fingers - self.last_fingers))
                self.still_ticks    = self.still_ticks + 1 if moved < self.finger_still_m else 0
            self.last_fingers       = fingers
            self.finger_stamp       = self.joint_stamp
        metrics                     = self.latest_metrics
        if self.force_applied <= 0.0 or fingers is None or metrics is None:
            return
        if metrics.reference_latched or not metrics.valid:
            return
        lower, upper                = self.finger_limits_m
        clear_of_stops              = bool(np.all(fingers > lower + self.finger_stop_margin)
                                           and np.all(fingers < upper - self.finger_stop_margin))
        if self.still_ticks < self.finger_still_ticks or not clear_of_stops:
            return
        retry_due                   = self.last_latch_call is None or self.seconds_since(
                                        self.last_latch_call, now
                                        ) >= 1.0
        if retry_due:
            call                    = {
                "t_sim"             : now.nanoseconds * 1e-9,
                "step"              : self.policy_steps,
                "force_n"           : float(self.force_applied),
                "fingers_m"         : [round(float(v), 5) for v in fingers],
                "d_px"              : float(metrics.d_px),
                "success"           : None,
                "message"           : ""
            }
            self.latch_calls.append(call)
            future                  = self.latch_client.call_async(Trigger.Request())
            future.add_done_callback(lambda done, call=call: self.on_latch_result(done, call))
            self.last_latch_call    = now

    def on_latch_result(self, future, call):
        try:
            result                  = future.result()
            call.update(success=bool(result.success), message=result.message)
        except Exception as error:                           # service gone: record, never crash the tick
            call.update(success=False, message=f"call failed: {error}")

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
            image                   = self.latest_image
            prompt                  = self.prompt
            now                     = self.get_clock().now()
            if (image is None or self.seconds_since(Time.from_msg(image.header.stamp), now)
                    > self.max_frame_age_s):
                self.stale_frames += 1                       # skip: the arm finishes its last 0.2 s move
                return
            self.frames.append(image_to_rgb(image))
            window                  = list(self.frames)
        window                      = [window[0]] * (NUMS_FRAMES - len(window)) + window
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
            if self.replay is not None:                      # DEBUG ONLY (E1)
                row, action         = self.replay_action(self.policy_steps)
            joints                  = self.joint_vector()
            if joints is not None:
                step                = np.clip(action[:4], self.tokenizer.low[:4], self.tokenizer.high[:4])
                self.step_limit_steps += int(np.any(np.abs(step - action[:4]) > 1e-9))
                q_prev              = self.q_cmd.copy()
                unguarded           = self.q_cmd + step
                self.q_cmd          = np.clip(
                                        unguarded,
                                        joints - self.windup_guard_rad,
                                        joints + self.windup_guard_rad
                                    )
                bound               = np.abs(self.q_cmd - unguarded) > 1e-9
                self.guard_bind_steps += int(bound.any())
                self.guard_bind_joints += bound
                floor_bound         = gripper_tip_z(self.q_cmd) < self.floor_z_m         # F7
                if floor_bound:
                    self.q_cmd[1:]  = q_prev[1:]                 # hold joints 2-4; joint 1 still applies
                    self.floor_bind_steps += 1
                self.min_cmd_tip_z  = min(self.min_cmd_tip_z, gripper_tip_z(self.q_cmd))
                lead                = np.abs(self.q_cmd - joints)
                self.max_lead_rad   = np.maximum(self.max_lead_rad, lead)
                if self.replay is not None:
                    self.replay_trace.append({
                        "step": self.policy_steps, "row": int(row),
                        "q_meas": [round(float(v), 5) for v in joints],
                        "q_cmd": [round(float(v), 5) for v in self.q_cmd],
                        "dq": [round(float(v), 5) for v in action[:4]], "force_n": round(float(action[4]), 3),
                        "guard_bound": [bool(b) for b in bound],
                        "floor_bound": bool(floor_bound),
                        "lead": [round(float(v), 5) for v in lead],
                        "t_sim": self.get_clock().now().nanoseconds * 1e-9})
                self.send_arm_policy(self.q_cmd, self.q_cmd - q_prev, joints)   # F6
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
            "guard_state"       : vars(self.guard_state), 
            "policy_steps"      : self.policy_steps,
            "stale_frames"      : self.stale_frames, 
            "interventions"     : len(self.events),
            "intervention_ticks": dict(self.rule_ticks), 
            "events"            : self.events,
            "latch_calls"       : self.latch_calls,
            "controller_warnings": self.controller_warnings,
            "grip_lost"         : self.grip_lost,
            "guard_onsets"      : self.guard_onsets,
            "floor"             : {"floor_z_m": self.floor_z_m,
                                   "bind_steps": int(self.floor_bind_steps),
                                   "p2_bind_ticks": int(self.floor_bind_p2),
                                   "min_cmd_tip_z_m": round(float(self.min_cmd_tip_z), 4)
                                   if np.isfinite(self.min_cmd_tip_z) else None},
            "windup_guard"      : {"guard_rad": self.windup_guard_rad,
                                   "bind_steps": int(self.guard_bind_steps),
                                   "bind_per_joint": [int(v) for v in self.guard_bind_joints],
                                   "max_lead_rad": [round(float(v), 4) for v in self.max_lead_rad],
                                   "step_limit_steps": int(self.step_limit_steps)},
            "latency_ms"        : {
                                    "p50": float(np.nanpercentile(latencies, 50)),
                                    "p95": float(np.nanpercentile(latencies, 95)),
                                    "values": [round(v, 2) for v in self.latencies_ms]
                                },
        }
        if self.replay is not None:                          # DEBUG ONLY (E1)
            record["replay"]    = {"dir": self.replay["dir"], "start_row": self.replay["start"],
                                   "trace": self.replay_trace}
        (self.log_dir / f"episode_{self.episode_id:05d}.json").write_text(json.dumps(record, indent=1))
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
