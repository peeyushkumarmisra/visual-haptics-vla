# Closed-loop evaluation (4.5): the Phase 2 pipeline with the expert FSM replaced
# by the policy. The simulation must already be running. Run the collector
# separately with the SAME data_root and split=<config>.
#
# ros2 launch rt1_physics_policy policy_eval.launch.py config:=full \
#     run_dir:=/workspace/data/runs/phys_l03 eps_max:=0.30 guardrail:=true precision:=fp32

from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


def generate_launch_description():
    arg = LaunchConfiguration
    sim_time = {"use_sim_time": True}
    defaults = {
        "config"            : "full",       # output folder name
        "run_dir"           : "",           
        "precision"         : "fp32",       # model_<precision>.onnx
        "guardrail"         : "true",       
        "eps_max"           : "0.30",       # keep the decimal point: parameter is a double
        "max_policy_steps"  : "200",
        "seed"              : "9012",       # same seed => same blocks for every config
        "episodes_per_cell" : "13",         # 8 cells x 13 = 104 episodes
        "data_root"         : "/workspace/data/closed_loop",
    }

    def node(package, executable, params):
        return Node(
            package=package, 
            executable=executable, 
            output="screen",
            parameters=[sim_time, params]
        )

    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()] + 
        [
            node(
                "rt1_data_pipeline", 
                "dual_cam_stitcher_node", 
                {}
            ),
            node(
                "rt1_data_pipeline", 
                "probe_metrics_node", 
                {}
            ),
            node(
                "rt1_data_pipeline", 
                "mystery_spawner.py",
                {
                    "split" : "eval", 
                    "stage" : "A", 
                    "seed"  : arg("seed"),
                    "episodes_per_cell": arg("episodes_per_cell")
                }
            ),
            node(
                "rt1_physics_policy", 
                "live_inference_node.py",
                {
                    "run_dir"           : arg("run_dir"), 
                    "precision"         : arg("precision"),
                    "guardrail_enabled" : arg("guardrail"), 
                    "eps_max"           : arg("eps_max"),
                    "max_policy_steps"  : arg("max_policy_steps"),
                    "guardrail_log_dir" : PathJoinSubstitution(
                                            [
                                                arg("data_root"), 
                                                [arg("config"), "_guardrail"]
                                            ]
                                        )
                }
            ),
            node(
                "rt1_data_pipeline", 
                "episode_logger.py",
                {
                    "data_root": arg("data_root"), 
                    "split": arg("config")
                }
            ),
        ]
    )
