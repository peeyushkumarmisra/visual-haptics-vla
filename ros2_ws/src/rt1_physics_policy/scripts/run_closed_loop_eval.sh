#!/usr/bin/env bash
# =============================================================================
# run_closed_loop_eval.sh   (Phase 4, step 2)
# -----------------------------------------------------------------------------
# Unattended 4 x 48 closed-loop evaluation with the FROZEN executor
# (F2, F3, F5, F6, F7; windup_guard_rad 0.5 and floor_z_m from the node defaults).
# Phase 4 ran with floor_z_m 0.0278 and gripper K 150; after the Stage 1 fixes the node
# default is floor_z_m 0.024 and controllers.yaml has K 400 / D 10.
# NOTE: CONFIGS below still point at the Phase 4 models (sweep_g0.3, route_w5). The Stage 2
# development runs (stage2_g03) were launched with policy_eval.launch.py directly.
# The simulation must already be running (GUI, as in Phase 2).
#   nohup scripts/run_closed_loop_eval.sh [seconds_per_episode] > /dev/null 2>&1 &
#
# Per config (order: full, no_guardrail, no_physics, baseline):
#   1. Resume: 48 result.json -> skip; fewer -> move <config> and <config>_guardrail
#      to <config>_aborted_<timestamp> (never rm).
#   2. policy_eval.launch.py in its own process group -> logs/<config>_launch_<ts>.log
#   3. Wait for /fsm/run_episode (60 s); check there is exactly ONE live node.
#   4. Collector (48 episodes, wall timeout 1200 s per episode) + sim_watchdog.py side by side.
#   5. Watchdog exit 3 (RTF < 0.25 for > 60 s, or a robot/block link z < -0.05 m): stop the
#      config, restart the sim, move the config to <config>_invalid_<ts>, rerun it (max 2 reruns).
#      Watchdog exit 4 (grip lost at step <= 1): data-validity HARD STOP of the whole run.
#   6. SIGINT to the whole process group; wait until every stack process is gone.
#   7. Start/end times -> logs/run_times.txt
# Refuses to start while ANY stack process exists. Process patterns are anchored to the
# real command lines so they never match an unrelated shell.
# =============================================================================
ROOT=/workspace/data/closed_loop
LOGS=$ROOT/logs
SCRIPTS=/workspace/ros2_ws/src/rt1_physics_policy/scripts
mkdir -p "$LOGS"
TIMES=$LOGS/run_times.txt
SEC_PER_EP=${1:-90}
STACK_RE='^(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 (launch rt1_physics_policy policy_eval|run rt1_data_pipeline collect_episodes)|python3 /workspace/ros2_ws/install/[^ ]*/(live_inference_node|mystery_spawner|episode_logger|collect_episodes)\.py|/workspace/ros2_ws/install/rt1_data_pipeline/lib/rt1_data_pipeline/(dual_cam_stitcher_node|probe_metrics_node)|timeout [0-9]+h ros2 run rt1_data_pipeline)'
source /workspace/ros2_ws/install/setup.bash     # before set -u: setup.bash reads unset COLCON_TRACE
set -u
export PYTHONUNBUFFERED=1

log() { echo "$(date '+%F %T') $*" | tee -a "$TIMES"; }
stack_procs() { ps -eo args | grep -E "$STACK_RE"; }
sim_alive() { ps -eo args | grep -qE '^gz sim server' && timeout 10 ros2 topic echo --once /clock > /dev/null 2>&1; }

stop_group() {                       # $1 = process group id
    local pg=$1
    kill -INT -- "-$pg" 2> /dev/null
    for _ in $(seq 1 60); do [ -z "$(stack_procs)" ] && break; sleep 1; done
    if [ -n "$(stack_procs)" ]; then
        log "WARN: stack still alive 60 s after SIGINT, sending SIGTERM to group $pg"
        kill -TERM -- "-$pg" 2> /dev/null; sleep 5
    fi
    if [ -n "$(stack_procs)" ]; then
        log "ERROR: stack processes survive SIGTERM:"; stack_procs | tee -a "$TIMES"
        return 1
    fi
    sleep 5
}

move_aside() {                       # $1 = config, $2 = suffix word (aborted | invalid)
    local cfg=$1 word=$2 ts
    ts=$(date +%Y%m%d_%H%M%S)
    [ -e "$ROOT/$cfg" ] && mv "$ROOT/$cfg" "$ROOT/${cfg}_${word}_$ts"
    [ -e "$ROOT/${cfg}_guardrail" ] && mv "$ROOT/${cfg}_guardrail" "$ROOT/${cfg}_${word}_${ts}_guardrail"
    log "[$cfg] moved to ${cfg}_${word}_$ts"
}

# run_config <cfg> <run_dir> <guardrail> ; returns 0 done, 3 watchdog trip (rerun), 4 hard stop, >4 error
run_config() {
    local CFG=$1 RUN_DIR=$2 GUARD=$3 TS PG WD COL rc wd_rc up n_nodes n_proc n_done
    TS=$(date +%Y%m%d_%H%M%S)
    if ! sim_alive; then log "ERROR: simulation not running (/clock silent)"; return 5; fi
    if [ -n "$(stack_procs)" ]; then log "ERROR: stack processes exist before [$CFG]:"; stack_procs | tee -a "$TIMES"; return 6; fi
    log "[$CFG] start (run_dir $RUN_DIR, guardrail $GUARD, logs *_$TS.log)"
    setsid bash -c "exec ros2 launch rt1_physics_policy policy_eval.launch.py config:=$CFG run_dir:=$RUN_DIR \
        guardrail:=$GUARD episodes_per_cell:=6 max_policy_steps:=138" > "$LOGS/${CFG}_launch_$TS.log" 2>&1 &
    sleep 3
    PG=$(ps -eo pgid,args | grep -E "^ *[0-9]+ /usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch rt1_physics_policy policy_eval\.launch\.py config:=$CFG " | awk '{print $1}' | head -1)
    if [ -z "$PG" ]; then log "ERROR: [$CFG] launch process not found"; return 7; fi
    up=0
    for _ in $(seq 1 30); do
        ros2 service list 2> /dev/null | grep -q '^/fsm/run_episode$' && { up=1; break; }
        sleep 2
    done
    if [ "$up" -ne 1 ]; then log "ERROR: [$CFG] /fsm/run_episode did not appear within 60 s"; stop_group "$PG"; return 8; fi
    n_nodes=$(ros2 node list 2> /dev/null | grep -c '^/live_inference_node$')
    n_proc=$(ps -eo args | grep -cE '^python3 /workspace/ros2_ws/install/[^ ]*/live_inference_node\.py')
    if [ "$n_nodes" -ne 1 ] || [ "$n_proc" -ne 1 ]; then
        log "ERROR: [$CFG] two-stack condition: $n_nodes live_inference_node in the graph, $n_proc processes"
        stop_group "$PG"; return 9
    fi
    python3 "$SCRIPTS/sim_watchdog.py" --guard-dir "$ROOT/${CFG}_guardrail" > "$LOGS/${CFG}_watchdog_$TS.log" 2>&1 &
    WD=$!
    # episode_timeout_s is WALL time: a slow-but-valid sim must not abort the collector (P10).
    setsid timeout 12h ros2 run rt1_data_pipeline collect_episodes.py --ros-args -p use_sim_time:=true \
        -p data_root:=$ROOT -p split:=$CFG -p num_episodes:=48 -p episode_timeout_s:=1200.0 \
        > "$LOGS/${CFG}_collector_$TS.log" 2>&1 &
    COL=$!
    wd_rc=""
    while kill -0 "$COL" 2> /dev/null; do
        if ! kill -0 "$WD" 2> /dev/null; then wait "$WD"; wd_rc=$?; break; fi
        sleep 5
    done
    if [ -n "$wd_rc" ]; then
        log "[$CFG] WATCHDOG exit $wd_rc: $(tail -1 "$LOGS/${CFG}_watchdog_$TS.log")"
        kill -INT -- "-$COL" 2> /dev/null; sleep 3; kill -TERM -- "-$COL" 2> /dev/null
        stop_group "$PG" || return 10
        [ "$wd_rc" -eq 4 ] && return 4
        return 3
    fi
    wait "$COL"; rc=$?
    kill "$WD" 2> /dev/null; wait "$WD" 2> /dev/null
    stop_group "$PG" || return 10
    n_done=$(ls "$ROOT/$CFG"/episode_*/result.json 2> /dev/null | wc -l)
    log "[$CFG] end: collector exit $rc, $n_done result.json"
    if [ "$rc" -ne 0 ] || [ "$n_done" -lt 48 ]; then log "ERROR: [$CFG] incomplete (collector exit $rc, $n_done/48)"; return 11; fi
    return 0
}

if [ -n "$(stack_procs)" ]; then
    log "ERROR: refusing to start: stack processes already running:"; stack_procs | tee -a "$TIMES"
    exit 1
fi
log "=== step 2 start: 4 configs x 48 episodes; estimate ${SEC_PER_EP} s/episode x 192 = $(( SEC_PER_EP * 192 / 60 )) min"

CONFIGS=(
    "full         /workspace/data/runs/sweep_g0.3 true"
    "no_guardrail /workspace/data/runs/sweep_g0.3 false"
    "no_physics   /workspace/data/runs/route_w5   true"
    "baseline     /workspace/data/runs/route_w5   false"
)

for entry in "${CONFIGS[@]}"; do
    read -r CFG RUN_DIR GUARD <<< "$entry"
    n_done=$(ls "$ROOT/$CFG"/episode_*/result.json 2> /dev/null | wc -l)
    if [ "$n_done" -ge 48 ]; then log "[$CFG] already has $n_done result.json: skip"; continue; fi
    if [ -e "$ROOT/$CFG" ] || [ -e "$ROOT/${CFG}_guardrail" ]; then move_aside "$CFG" aborted; fi
    attempt=1
    while true; do
        run_config "$CFG" "$RUN_DIR" "$GUARD"; rc=$?
        [ "$rc" -eq 0 ] && break
        if [ "$rc" -eq 4 ]; then
            log "HARD STOP: [$CFG] grip lost at step <= 1 (data validity); data kept in place"; exit 4
        fi
        if [ "$rc" -eq 3 ]; then
            move_aside "$CFG" invalid
            if [ "$attempt" -ge 3 ]; then log "HARD STOP: [$CFG] watchdog tripped $attempt times"; exit 3; fi
            log "[$CFG] restarting the sim (attempt $attempt)"
            if ! "$SCRIPTS/restart_sim.sh" >> "$TIMES" 2>&1; then log "HARD STOP: sim restart unhealthy"; exit 12; fi
            attempt=$((attempt + 1))
            continue
        fi
        log "ERROR: [$CFG] run_config returned $rc: stop"; exit "$rc"
    done
done
log "=== step 2 done"
