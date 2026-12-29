"""Start the field player, the decision node and the simulated sprayer. Stops when the field ends."""
import json
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    """Read the same settings as the rest of the project."""
    repo, data = (Path(LaunchConfiguration(k).perform(context)) for k in ("repo", "data"))
    rule = yaml.safe_load((repo / "config.yaml").read_text())["decide"]
    chosen = json.loads((repo / "results/chosen_setting.json").read_text())["chosen"]["SpareCrop"]["crop_limit"]
    groups = LaunchConfiguration("groups").perform(context).split(",")
    decision = {**rule, "crop_limit": chosen, "model": str(data / "models/segformer_b0/segformer_b0_fp32.onnx")}
    player = Node(package="sparecrop_node", executable="field_player", output="screen", parameters=[
        {"photos": str(data / "PhenoBench/val/images"), "groups": groups, "record": LaunchConfiguration("record").perform(context)}])
    return [Node(package="sparecrop_node", executable="decision_node", output="screen", parameters=[decision]),
            Node(package="sparecrop_node", executable="sprayer_sim", output="screen"), player,
            RegisterEventHandler(OnProcessExit(target_action=player, on_exit=[Shutdown()]))]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("repo"), DeclareLaunchArgument("data"), DeclareLaunchArgument("record"),
                              DeclareLaunchArgument("groups", default_value="06-05/P0037822"), OpaqueFunction(function=nodes)])
