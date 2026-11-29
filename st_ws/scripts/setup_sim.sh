#!/bin/bash
#
# This script configures the environment without requiring a connection to the robot.

WS_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

echo "Configuring environment for SIMULATION..."

# 1. Path to the Unitree internal workspace
UNITREE_WS="$WS_ROOT/src/third_party/unitree_ros2/cyclonedds_ws"

export ROS_DOMAIN_ID=10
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

# 5. CycloneDDS configuration (loopback for simulation)
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces>
                                <NetworkInterface name="lo" priority="default" multicast="default" />
                        </Interfaces></General></Domain></CycloneDDS>'

echo "✓ Unitree ROS2 environment configured for SIMULATION (Loopback: lo)."
