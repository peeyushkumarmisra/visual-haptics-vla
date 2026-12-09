#!/usr/bin/env bash
# =============================================================================
# restart_sim.sh   (Phase 4, step 2 helper)
# Stop the simulation (launch, gz server/gui, bridge, robot_state_publisher), relaunch
# sim_arena.launch.py with the GUI (as in Phase 2), wait for the 3 controllers, send the arm
# home, and check RTF. Exit 0 = healthy (RTF >= 0.3 on at least 2 of 3 samples), 1 = not.
# Refuses to run while a policy stack exists.
# =============================================================================
LOGS=/workspace/data/closed_loop/logs
SIM_RE='^(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch rt1_sim_bringup sim_arena|gz sim|/bin/sh -c ruby [^ ]*/gz sim|/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge|/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher)'
STACK_RE='^(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 (launch rt1_physics_policy policy_eval|run rt1_data_pipeline collect_episodes)|python3 /workspace/ros2_ws/install/[^ ]*/(live_inference_node|mystery_spawner|episode_logger|collect_episodes)\.py|/workspace/ros2_ws/install/rt1_data_pipeline/lib/rt1_data_pipeline/(dual_cam_stitcher_node|probe_metrics_node)|timeout [0-9]+h ros2 run rt1_data_pipeline)'
source /workspace/ros2_ws/install/setup.bash
procs() { ps -eo args | grep -E "$1"; }      # anchored patterns: never match an unrelated shell
ts() { date '+%F %T'; }
if [ -n "$(procs "$STACK_RE")" ]; then echo "$(ts) restart_sim: policy stack still running, refusing"; exit 1; fi
pkill -INT -f "^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch rt1_sim_bringup sim_arena"
for _ in $(seq 1 30); do [ -z "$(procs "$SIM_RE")" ] && break; sleep 1; done
[ -n "$(procs "$SIM_RE")" ] && { pkill -TERM -f "^(gz sim|/bin/sh -c ruby [^ ]*/gz sim)"; pkill -TERM -f "^/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge"; pkill -TERM -f "^/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"; sleep 5; }
[ -n "$(procs "$SIM_RE")" ] && { pkill -KILL -f "^(gz sim|/bin/sh -c ruby [^ ]*/gz sim)"; pkill -KILL -f "^/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge"; pkill -KILL -f "^/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"; sleep 3; }
if [ -n "$(procs "$SIM_RE")" ]; then echo "$(ts) restart_sim: sim processes survive SIGKILL"; procs "$SIM_RE"; exit 1; fi
stop_sim() {
    pkill -INT -f "^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch rt1_sim_bringup sim_arena"
    for _ in $(seq 1 30); do [ -z "$(procs "$SIM_RE")" ] && break; sleep 1; done
    [ -n "$(procs "$SIM_RE")" ] && { pkill -TERM -f "^(gz sim|/bin/sh -c ruby [^ ]*/gz sim)"; pkill -TERM -f "^/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge"; pkill -TERM -f "^/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"; sleep 5; }
    [ -n "$(procs "$SIM_RE")" ] && { pkill -KILL -f "^(gz sim|/bin/sh -c ruby [^ ]*/gz sim)"; pkill -KILL -f "^/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge"; pkill -KILL -f "^/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"; sleep 3; }
}
# A GUI relaunched seconds after the previous one died with "Out of GPU memory" (WSLg had not yet
# released the old GUI's memory, 5 Dec). Wait before relaunching and retry on a GUI crash.
CRASH_RE='Out of GPU memory|RenderingAPIException|Aborted'
up=0
for try in 1 2 3; do
    sleep $(( try == 1 ? 20 : 30 ))
    LOG=$LOGS/sim_restart_$(date +%Y%m%d_%H%M%S).log
    setsid nohup bash -c "source /workspace/ros2_ws/install/setup.bash; exec ros2 launch rt1_sim_bringup sim_arena.launch.py" > "$LOG" 2>&1 < /dev/null &
    crashed=0
    for _ in $(seq 1 60); do
        grep -qE "$CRASH_RE" "$LOG" && { crashed=1; break; }
        [ "$(timeout 10 ros2 control list_controllers 2>/dev/null | grep -c ' active')" -ge 3 ] && break
        sleep 3
    done
    sleep 30                                             # the GUI crash came ~30 s after launch
    grep -qE "$CRASH_RE" "$LOG" && crashed=1
    if [ "$crashed" -eq 0 ] && [ "$(timeout 10 ros2 control list_controllers 2>/dev/null | grep -c ' active')" -ge 3 ]; then up=1; break; fi
    echo "$(ts) restart_sim: try $try failed (gui crash $crashed), log $LOG"
    stop_sim
done
if [ "$up" -ne 1 ]; then echo "$(ts) restart_sim: sim did not come up healthy in 3 tries"; exit 1; fi
ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory \
    "{joint_names: [joint1, joint2, joint3, joint4], points: [{positions: [0.0, -1.0, 0.3, 0.7], time_from_start: {sec: 3}}]}" > /dev/null 2>&1
ros2 topic pub --once /gripper/force_cmd std_msgs/msg/Float64 "{data: -1.0}" > /dev/null 2>&1
sleep 12
ok=0; samples=""
for _ in 1 2 3; do
    r=$(gz topic -e -t /world/sorting_arena/stats -n 1 2>/dev/null | grep real_time_factor | awk '{print $2}')
    samples="$samples ${r:-none}"
    awk -v r="${r:-0}" 'BEGIN{exit !(r >= 0.3)}' && ok=$((ok + 1))
    sleep 3
done
echo "$(ts) restart_sim: log $LOG, RTF samples$samples, joints $(timeout 5 ros2 topic echo --once /joint_states --field position 2>/dev/null | head -1)"
[ "$ok" -ge 2 ] && exit 0 || exit 1
