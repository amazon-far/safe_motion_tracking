from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    model_path = str(
        Path(get_package_share_directory("g1_control"))
        / "assets"
        / "unitree_g1"
        / "scene_flat.xml"
    )
    sim = LaunchConfiguration("sim")
    visualizer = LaunchConfiguration("visualizer")

    def float_parameter(name):
        return ParameterValue(LaunchConfiguration(name), value_type=float)

    return LaunchDescription(
        [
            DeclareLaunchArgument("policy_path"),
            DeclareLaunchArgument("recovery_policy_path"),
            DeclareLaunchArgument("motion_path"),
            DeclareLaunchArgument(
                "motion_start_frame",
                default_value="0",
                description="Zero-based motion frame used when tracking starts.",
            ),
            DeclareLaunchArgument("sim", default_value="true"),
            DeclareLaunchArgument("enable_fall_detection", default_value="true"),
            DeclareLaunchArgument("alpha_cmd", default_value="0.9"),
            DeclareLaunchArgument("safety_enabled", default_value="true"),
            DeclareLaunchArgument("model_path", default_value=model_path),
            DeclareLaunchArgument("mocap_server", default_value="192.168.123.40"),
            DeclareLaunchArgument("mocap_port", default_value="3883"),
            DeclareLaunchArgument(
                "pelvis_topic",
                default_value="/vrpn_mocap/pelvis/pose",
            ),
            DeclareLaunchArgument(
                "cylinder_topic",
                default_value="/vrpn_mocap/cylinder/pose",
            ),
            DeclareLaunchArgument("cylinder_radius", default_value="0.2"),
            DeclareLaunchArgument("workspace_xmin", default_value="-1.5"),
            DeclareLaunchArgument("workspace_xmax", default_value="1.5"),
            DeclareLaunchArgument("workspace_ymin", default_value="-2.5"),
            DeclareLaunchArgument("workspace_ymax", default_value="1.5"),
            DeclareLaunchArgument("sim_cylinder_x", default_value="0.75"),
            DeclareLaunchArgument("sim_cylinder_y", default_value="0.0"),
            DeclareLaunchArgument("sim_cylinder_z", default_value="0.0"),
            DeclareLaunchArgument("visualizer", default_value="true"),
            DeclareLaunchArgument("visualizer_font_size", default_value="16"),
            DeclareLaunchArgument(
                "visualizer_prefix",
                default_value=[
                    "xterm -T 'Safe Tracking State' -fa Monospace -fs ",
                    LaunchConfiguration("visualizer_font_size"),
                    " -e",
                ],
            ),
            Node(
                package="g1_control",
                executable="sim_node",
                condition=IfCondition(sim),
                parameters=[
                    {
                        "model_path": LaunchConfiguration("model_path"),
                        "pelvis_topic": LaunchConfiguration("pelvis_topic"),
                        "cylinder_topic": LaunchConfiguration("cylinder_topic"),
                        "cylinder_radius": float_parameter("cylinder_radius"),
                        "workspace_xmin": float_parameter("workspace_xmin"),
                        "workspace_xmax": float_parameter("workspace_xmax"),
                        "workspace_ymin": float_parameter("workspace_ymin"),
                        "workspace_ymax": float_parameter("workspace_ymax"),
                        "cylinder_x": float_parameter("sim_cylinder_x"),
                        "cylinder_y": float_parameter("sim_cylinder_y"),
                        "cylinder_z": float_parameter("sim_cylinder_z"),
                    }
                ],
                output="screen",
            ),
            Node(
                package="vrpn_mocap",
                executable="client_node",
                namespace="vrpn_mocap",
                condition=UnlessCondition(sim),
                parameters=[
                    {
                        "server": LaunchConfiguration("mocap_server"),
                        "port": ParameterValue(
                            LaunchConfiguration("mocap_port"), value_type=int
                        ),
                    }
                ],
                output="screen",
            ),
            Node(
                package="g1_control",
                executable="mocap_node",
                parameters=[
                    {
                        "pelvis_topic": LaunchConfiguration("pelvis_topic"),
                        "cylinder_topic": LaunchConfiguration("cylinder_topic"),
                        "cylinder_radius": float_parameter("cylinder_radius"),
                        "workspace_xmin": float_parameter("workspace_xmin"),
                        "workspace_xmax": float_parameter("workspace_xmax"),
                        "workspace_ymin": float_parameter("workspace_ymin"),
                        "workspace_ymax": float_parameter("workspace_ymax"),
                    }
                ],
                output="screen",
            ),
            Node(
                package="g1_control",
                executable="hardware_interface_node",
                parameters=[
                    {
                        "enable_fall_detection": ParameterValue(
                            LaunchConfiguration("enable_fall_detection"),
                            value_type=bool,
                        ),
                        "alpha_cmd": float_parameter("alpha_cmd"),
                    }
                ],
                output="screen",
            ),
            Node(
                package="g1_control",
                executable="onnx_policy_node",
                parameters=[
                    {
                        "policy_path": LaunchConfiguration("policy_path"),
                        "recovery_policy_path": LaunchConfiguration(
                            "recovery_policy_path"
                        ),
                        "motion_path": LaunchConfiguration("motion_path"),
                        "motion_start_frame": ParameterValue(
                            LaunchConfiguration("motion_start_frame"),
                            value_type=int,
                        ),
                        "model_path": LaunchConfiguration("model_path"),
                        "safety_enabled": ParameterValue(
                            LaunchConfiguration("safety_enabled"),
                            value_type=bool,
                        ),
                    }
                ],
                output="screen",
            ),
            Node(
                package="g1_control",
                executable="state_machine_node",
                parameters=[{"model_path": LaunchConfiguration("model_path")}],
                output="screen",
            ),
            Node(
                package="g1_control",
                executable="state_visualizer_node",
                condition=IfCondition(visualizer),
                prefix=LaunchConfiguration("visualizer_prefix"),
                output="log",
            ),
        ]
    )
