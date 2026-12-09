#!/usr/bin/env python3
# =============================================================================
# sim_watchdog.py   (Phase 4, step 2 helper)
# -----------------------------------------------------------------------------
# Watches the simulation while a config runs and exits on a data-validity failure:
#   exit 3: RTF below --rtf-min for more than --rtf-window seconds (wall), or any
#           robot link / the block below --z-min (m)       -> restart sim, rerun config
#   exit 4: a "grip lost" event at policy step <= 1 in a new episode JSON  -> hard stop
# Prints a heartbeat line every 5 minutes. Gazebo topics are read with gz-transport.
# usage: sim_watchdog.py --guard-dir <config>_guardrail [--rtf-min 0.25 --rtf-window 60 --z-min -0.05]
# =============================================================================
import argparse
import json
import sys
import threading
import time
from pathlib import Path

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_stats_pb2 import WorldStatistics

WORLD = "sorting_arena"
ROBOT_LINKS = {"link1", "link2", "link3", "link4", "link5", "gripper_left_link", "gripper_right_link"}


def dump(state, lock):
    """Evidence at the moment of a trip: every robot link and the block (world xyz, m)."""
    with lock:
        poses = dict(state["poses"])
    for name in sorted(poses):
        print(f"    {name:20s} {poses[name]}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-dir", required=True)
    parser.add_argument("--rtf-min", type=float, default=0.25)
    parser.add_argument("--rtf-window", type=float, default=60.0)
    parser.add_argument("--z-min", type=float, default=-0.05)
    parser.add_argument("--period", type=float, default=2.0)
    args = parser.parse_args()
    lock, state = threading.Lock(), {"rtf": None, "zmin": None, "zname": None, "poses": {}}

    def on_stats(msg):
        with lock:
            state["rtf"] = msg.real_time_factor

    def on_pose(msg):
        lowest, name, poses = None, None, {}
        for pose in msg.pose:                                  # robot model is at the origin: link poses are world
            if pose.name in ROBOT_LINKS or pose.name == "mystery_block":
                poses[pose.name] = (round(pose.position.x, 3), round(pose.position.y, 3), round(pose.position.z, 3))
                if lowest is None or pose.position.z < lowest:
                    lowest, name = pose.position.z, pose.name
        with lock:
            state["zmin"], state["zname"], state["poses"] = lowest, name, poses

    node = Node()
    node.subscribe(WorldStatistics, f"/world/{WORLD}/stats", on_stats)
    node.subscribe(Pose_V, f"/world/{WORLD}/dynamic_pose/info", on_pose)
    guard_dir = Path(args.guard_dir)
    seen = set(p.name for p in guard_dir.glob("episode_*.json")) if guard_dir.exists() else set()
    low_since, last_beat, rtf_samples = None, time.monotonic(), []
    print(f"{time.strftime('%T')} watchdog start: rtf_min {args.rtf_min} for {args.rtf_window} s, z_min {args.z_min}", flush=True)
    while True:
        time.sleep(args.period)
        now = time.monotonic()
        with lock:
            rtf, zmin, zname = state["rtf"], state["zmin"], state["zname"]
        if rtf is not None:
            rtf_samples.append(rtf)
            if rtf < args.rtf_min:
                low_since = low_since or now
                if now - low_since > args.rtf_window:
                    print("  link poses at trip:", flush=True); dump(state, lock)
                    print(f"{time.strftime('%T')} WATCHDOG: RTF {rtf:.3f} < {args.rtf_min} for {now - low_since:.0f} s", flush=True)
                    sys.exit(3)
            else:
                low_since = None
        if zmin is not None and zmin < args.z_min:
            print("  link poses at trip:", flush=True); dump(state, lock)
            print(f"{time.strftime('%T')} WATCHDOG: {zname} z {zmin:+.3f} m < {args.z_min} m", flush=True)
            sys.exit(3)
        if guard_dir.exists():
            for path in sorted(guard_dir.glob("episode_*.json")):
                if path.name in seen:
                    continue
                seen.add(path.name)
                try:
                    record = json.loads(path.read_text())
                except (json.JSONDecodeError, OSError):
                    seen.discard(path.name)                    # half-written: read it next time
                    continue
                early = [g for g in record.get("grip_lost", []) if g.get("step", 99) <= 1]
                if early:
                    print(f"{time.strftime('%T')} WATCHDOG: grip lost at step {early[0]['step']} in {path.name}", flush=True)
                    sys.exit(4)
        if now - last_beat >= 300:
            recent = rtf_samples[-150:]
            print(f"{time.strftime('%T')} heartbeat: RTF now {rtf if rtf is None else round(rtf, 3)}, "
                  f"mean(5 min) {sum(recent) / max(len(recent), 1):.3f}, lowest link {zname} z {zmin if zmin is None else round(zmin, 3)}",
                  flush=True)
            last_beat, rtf_samples = now, rtf_samples[-150:]


if __name__ == "__main__":
    main()
