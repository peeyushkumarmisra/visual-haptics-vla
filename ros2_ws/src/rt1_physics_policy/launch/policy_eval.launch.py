# Closed-loop evaluation (4.5): the Phase 2 pipeline with the expert FSM replaced
# by the policy. The simulation must already be running. Run the collector
# separately with the SAME data_root and split=<config>.
#
# ros2 launch rt1_physics_policy policy_eval.launch.py config:=full \
#     run_dir:=/workspace/data/runs/route_g03 guardrail:=true precision:=fp32
#
# DEBUG ONLY (default off): replay_episode_dir:=/workspace/data/eval/episode_00000 makes the
# live node send that expert episode's logged actions instead of the ONNX output (the model
# still runs, for identical timing). Used by E1 to test the arm/gripper plumbing. Never set
# it for an evaluation run: publish the block and /episode/info for that episode yourself.
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arg = LaunchConfiguration
    sim_time = {"use_sim_time": True}
    defaults = {
        "config": "full",                          # output folder name
        "run_dir": "",
        "precision": "fp32",                       # model_<precision>.onnx
        "guardrail": "true",
        "max_policy_steps": "200",
        "seed": "9012",                            # same seed => same blocks for every config
        "episodes_per_cell": "13",                 # 8 cells x 13 = 104 episodes
        "data_root": "/workspace/data/closed_loop",
        "windup_guard_rad": "0.5",                 # F5: wind-up guard around the measured joints (was joint_window_rad)
        "replay_episode_dir": "",                  # DEBUG ONLY (E1): replay an expert episode's actions
    }

    def node(package, executable, params):
        return Node(package=package, executable=executable, output="screen",
                    parameters=[sim_time, params])

    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()] + [
            node("rt1_data_pipeline", "dual_cam_stitcher_node", {}),
            node("rt1_data_pipeline", "probe_metrics_node", {}),
            node("rt1_data_pipeline", "mystery_spawner.py",
                 {"split": "eval", "stage": "A", "seed": arg("seed"),
                  "episodes_per_cell": arg("episodes_per_cell")}),
            node("rt1_physics_policy", "live_inference_node.py",
                 {"run_dir": arg("run_dir"), "precision": arg("precision"),
                  "guardrail_enabled": arg("guardrail"),
                  "max_policy_steps": arg("max_policy_steps"),
                  "windup_guard_rad": ParameterValue(arg("windup_guard_rad"), value_type=float),
                  "replay_episode_dir": ParameterValue(arg("replay_episode_dir"), value_type=str),
                  "guardrail_log_dir": PathJoinSubstitution(
                      [arg("data_root"), [arg("config"), "_guardrail"]])}),
            node("rt1_data_pipeline", "episode_logger.py",
                 {"data_root": arg("data_root"), "split": arg("config")}),
        ])