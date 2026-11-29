#!/bin/bash
#
# This script builds all ros2 packages, starting with the unitree ros2 underlay.

set -e

# Make sure this is run from a fresh terminal
if [[ -n "$ROS_DISTRO" ]]; then
  echo "ERROR: A ROS environment is already sourced."
  echo "Detected ROS_DISTRO=${ROS_DISTRO}"
  echo "Please run this script from a fresh terminal."
  exit 1
fi

WS_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
UNITREE_WS="$WS_ROOT/src/third_party/unitree_ros2/cyclonedds_ws"
SAFE_TRACKING_DIR="$WS_ROOT/.."

if [[ -z "$ONNXRUNTIME_ROOT" ]]; then
  case "$(uname -m)" in
    x86_64) ORT_ARCH="x64" ;;
    aarch64) ORT_ARCH="aarch64" ;;
    *) echo "ERROR: Unsupported architecture for ONNX Runtime"; exit 1 ;;
  esac
  export ONNXRUNTIME_ROOT="$HOME/software/onnxruntime-linux-$ORT_ARCH-1.29.0"
fi
if [[ ! -f "$ONNXRUNTIME_ROOT/include/onnxruntime_cxx_api.h" ]]; then
  echo "ERROR: ONNX Runtime not found at $ONNXRUNTIME_ROOT"
  exit 1
fi
echo "Using ONNX Runtime: $ONNXRUNTIME_ROOT"

# Source the venv before building
source "$SAFE_TRACKING_DIR/.venv/bin/activate"
PYTHON_EXECUTABLE=$(which python3)
echo "Using Python: $PYTHON_EXECUTABLE"

echo "--- Building Unitree Underlay (Middleware & APIs) ---"
cd "$UNITREE_WS"
colcon build --packages-select cyclonedds
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install #--cmake-args -DCMAKE_BUILD_TYPE=Release --packages-ignore cyclonedds

echo "--- Sourcing Unitree Underlay ---"
source "$UNITREE_WS/install/setup.bash"

echo "--- Building Main Workspace ---"
cd "$WS_ROOT"

colcon build --symlink-install \
    --cmake-args -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
    --packages-ignore \
        cyclonedds \
        rmw_cyclonedds_cpp \
        unitree_api \
        unitree_go \
        unitree_hg

echo "Build complete. Use 'source scripts/setup_sim.sh' or 'source scripts/setup_hardware.sh' to refresh your environment."
