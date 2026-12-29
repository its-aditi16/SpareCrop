#!/usr/bin/env bash
# Build the ROS 2 package and play the field. Run inside Ubuntu 24.04 with ROS 2 Jazzy:
#   bash ros2/run_demo.sh /mnt/c/Users/<you>/datasets/PhenoBench "06-05/P0037822,05-26/P0034016"
set -eo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
data="$1"; groups="${2:-06-05/P0037822}"; work="$HOME/sparecrop_ws"
source /opt/ros/jazzy/setup.bash
if [ ! -x "$work/venv/bin/colcon" ]; then   # extra Python packages, kept apart from the system ones
  mkdir -p "$work" && python3 -m venv --system-site-packages "$work/venv"
  "$work/venv/bin/pip" install -q onnxruntime colcon-common-extensions
fi
touch "$work/venv/COLCON_IGNORE"
source "$work/venv/bin/activate"
rm -rf "$work/src" && mkdir -p "$work/src" && cp -r "$repo/ros2/sparecrop_node" "$work/src/"
cd "$work" && python3 -m colcon build --packages-select sparecrop_node
source install/setup.bash
export PYTHONPATH="$repo/src:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
ros2 launch sparecrop_node demo.launch.py repo:="$repo" data:="$data" groups:="$groups" record:="$repo/results/ros_run.json"
