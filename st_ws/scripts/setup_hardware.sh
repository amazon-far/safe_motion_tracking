#!/bin/bash
#
# This script configures the environment for working with the Unitree hardware.

WS_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

echo "Configuring environment for HARDWARE..."

# 1. Path to the Unitree internal workspace
UNITREE_WS="$WS_ROOT/src/third_party/unitree_ros2/cyclonedds_ws"

export ROS_DOMAIN_ID=0
echo "Using ROS_DOMAIN_ID=$ROS_DOMAIN_ID"

# 2. Source the Unitree Underlay
if [ -f "$UNITREE_WS/install/setup.bash" ]; then
    source "$UNITREE_WS/install/setup.bash"
    echo "✓ Unitree underlay sourced."
else
    echo "X Warning: Unitree underlay not built yet. Run 'colcon build' in $UNITREE_WS"
fi

# 3. Source your Main Workspace
if [ -f "$WS_ROOT/install/setup.bash" ]; then
    source "$WS_ROOT/install/setup.bash"
    echo "✓ Main workspace sourced."
else
    echo "! Main workspace not built yet."
fi

# 4. MuJoCo library path
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/mujoco/lib

# 5. CycloneDDS configuration: the network interface wired to the robot
CYCLONEDDS_ROBOT_INTERFACE="${1:-$CYCLONEDDS_ROBOT_INTERFACE}"
if [[ -z "$CYCLONEDDS_ROBOT_INTERFACE" ]]; then
    echo "X Pass the interface wired to the robot, e.g. 'source setup_hardware.sh eth0'"
    return 1 2>/dev/null || exit 1
fi
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces>
                            <NetworkInterface name=\"$CYCLONEDDS_ROBOT_INTERFACE\" priority=\"default\" multicast=\"default\" />
                        </Interfaces></General></Domain></CycloneDDS>"

echo "✓ Unitree ROS2 environment configured for HARDWARE (Robot: $CYCLONEDDS_ROBOT_INTERFACE)"
