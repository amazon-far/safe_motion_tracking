# ROS2 setup guide

Our ROS2 deployment code follows that of [StanfordASL/constrainedmimic](https://github.com/stanfordASL/constrainedmimic). The following guide builds upon those instructions

## Prerequisites

### Python, Ubuntu, and ROS2 Versioning 

These instructions will assume we are using Python 3.12.3, Ubuntu 24.04, and ROS2 Jazzy. Other 3.12.x versions should work with Jazzy, but in general, I recommend running `python3` outside of any virtual environments to check what version your system python is, and match that exactly.

The code should also work for Ubuntu 22.04/ROS2 Humble/Python 3.10.x, but you'll need to tweak things to make this work. For starters, you'll need to (at least) replace any instances of `jazzy` with `humble`.


### Fetching the code

In case you have not yet cloned the repo, run the following:
```
git clone https://github.com/amazon-far/safe_motion_tracking
cd safe_motion_tracking
git submodule update --init --recursive
```

### Virtual environment

We use `uv` to manage the virtual environment. If you don't have `uv` already installed, run the following:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
# Optional, but recommended:
# echo 'eval "$(uv generate-shell-completion bash)"' >> ~/.bashrc
```

Then, in the top-level `safe_motion_tracking` directory,
```
uv venv --python 3.12.3 --system-site-packages
source .venv/bin/activate
uv pip install -e .
```

### MuJoCo

For some ROS2 nodes, I use the C++ interface for MuJoCo. This requires building from source. First, navigate back to wherever you prefer to install MuJoCo and then run:
```
git clone https://github.com/google-deepmind/mujoco
cd mujoco
git checkout 3.4.0
mkdir build
cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/opt/mujoco -DCMAKE_BUILD_TYPE=Release
cmake --build .
sudo cmake --install .
```
Note that I used version `3.4.0` and decided to install to `/opt/mujoco` -- you can change this as needed. Check out the MuJoCo [building from source documentation](https://mujoco.readthedocs.io/en/latest/programming/#building-from-source) for more details.

### ONNX

We use ONNX for policy export. When I originally worked on this project, I downloaded the official release from the [onnxruntime GitHub](https://github.com/microsoft/onnxruntime), extracted it, and pointed my `ONNXRUNTIME_ROOT` environment variable at the extracted folder. I store this in my `.bashrc`, e.g.
```
# Your location will vary
export ONNXRUNTIME_ROOT=$HOME/software/onnxruntime-linux-x64-1.29.0
```

However, as of today (11/30/2026), the onnxruntime GitHub has been (temporarily?) taken down. Presumably, the other installation [instructions](https://onnxruntime.ai/docs/install/) will be an appropriate substitute.


### ROS2 setup

First, make sure that you have ROS2 installed. See the ROS2 Jazzy installation guide [here](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)

Install the required dependencies from `unitree_ros2` to communicate via cyclonedds
```
sudo apt install ros-jazzy-rmw-cyclonedds-cpp
sudo apt install ros-jazzy-rosidl-generator-dds-idl
sudo apt install libyaml-cpp-dev
```
And some additional dependencies for this project
```
sudo apt install ros-jazzy-pinocchio
sudo apt install libglfw3-dev
sudo apt install ros-jazzy-vrpn
```

We'll also need to pull in some dependencies for `unitree_ros2`. In a fresh shell session (without sourcing `/opt/ros/jazzy/setup.bash`), run the following:
```
cd safe_motion_tracking/st_ws/src/third_party/unitree_ros2/cyclonedds_ws/src
git clone https://github.com/ros2/rmw_cyclonedds -b jazzy
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x 
```
Then, navigate back to the top-level workspace (`safe_motion_tracking/st_ws`) and run a build:
```
./scripts/build_all.sh
```
Before running the nodes in any new terminals, be sure to source the setup script. If working in sim,
```
source scripts/setup_sim.sh
```
or if working with hardware,
```
source scripts/setup_hardware.sh
```