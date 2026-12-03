# Safety-Conditioned Motion Tracking for Humanoid Robots

[![Paper](http://img.shields.io/badge/arXiv-2612.03087-B31B1B.svg)](https://arxiv.org/abs/2612.03087)


Whole-body tracking with collision avoidance

*In submission*

### Supplemental video

[![Video](https://img.youtube.com/vi/6aESRIJ5p0M/0.jpg)](https://www.youtube.com/watch?v=6aESRIJ5p0M)

(Click on the thumbnail to play, redirects to a new tab)

## Installation

```
git clone https://github.com/amazon-far/safe_motion_tracking
cd safe_motion_tracking
git submodule update --init --recursive
uv venv --python 3.12.3 --system-site-packages
source .venv/bin/activate
uv pip install -e .
```

## Getting started

This repo builds upon the [BeyondMimic](https://beyondmimic.github.io/) recipe for training whole-body tracking policies, with additional steps for enforcing collision avoidance.

### Motion retargeting

First, you'll need to have a motion you're interested in tracking. LAFAN1 is a great place to get started, and my favorite of the dataset is `dance1_subject1` -- this motion provides a nice range of easy and hard segments, with hard-to-model contact modes, for good stress-testing of the method.

The LAFAN1 dataset is available [here](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0). These motions are not retargeted to the G1, and to do this, I recommend using [frax](https://github.com/stanfordASL/frax). `frax` provides a few convenient scripts to retarget this full dataset in seconds on CPU:

```
git clone https://github.com/StanfordASL/frax
cd frax
# (activate your venv)
uv pip install -e ".[ik]"
python examples/ik/lafan1/download.py
python examples/ik/lafan1/retarget.py
```

The results will be stored in the `frax/data/lafan1_frax` folder. 

Note that LAFAN1 is a 30 Hz motion, but since our policy will run at 50 Hz, we'll upsample it. We have a helper script in this repo that will convert the `frax` format to the BeyondMimic MJLab format and store it in a `motions` folder:

```
# Remember to replace this with the actual path to your frax folder
python st_rl/common/motion path/to/frax/data/lafan1_frax/dance1_subject1.npz motions/dance1_subject1.npz
```


### Training

To train the policy, we use a 3-stage curriculum:
- Train a nominal tracking policy
- Add the safety terms to the observation terms, add penalty terms, and continue training (penalty stage)
- Add safety termination criteria (akin to constraints-as-terminations) and continue training (termination stage)

Currently, we use 30k/20k/20k iterations for the tracking/penalty/termination stages, respectively. I've experimented a bit with trying to reduce the total number of iterations, but this seems to work. I also typically use 4 GPUs with 16384 total envs (4096 each) -- `--num-gpus 4 --num-envs 16384`. This is a fair bit of compute! But, again, it's what seemed to work well.

```
MOTION_FILE=motions/dance1_subject1.npz
python st_rl/tracking/train --motion-file $MOTION_FILE
python st_rl/safe_tracking/train --motion-file $MOTION_FILE --stage penalty \
  --checkpoint logs/dance1_subject1/tracking/model_30000.pkl
python st_rl/safe_tracking/train --motion-file $MOTION_FILE --stage termination \
  --checkpoint logs/dance1_subject1/penalty/model_50000.pkl
```

For deploying on hardware, I also trained a much simpler fallback policy that I could trigger as needed -- essentially, I just wanted a simple policy that I could command the robot to reliably return to a stand from a wide distribution of states about the nominal motion. This was useful in case I noticed something going wrong, or if I just wanted to pause a test. To train this one, 

```
python st_rl/recovery/train --motion-file $MOTION_FILE
```

For training, we use JAX and [asl-rl](https://github.com/StanfordASL/asl_rl), with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) for simulation.



### Playback/Eval

To view a trained policy in a MuJoCo env, run the `play` script and point to your motion and checkpoint -- for example,

```
python st_rl/safe_tracking/play --motion-file motions/dance1_subject1.npz \
  --checkpoint logs/dance1_subject1/termination/model_70000.pkl --scene box --difficulty hard
```

Other scenes, in adddition to `box`, include `none`, `spheres`, and `cylinders`, each with difficulty `easy`/`medium`/`hard`

### ROS2 (Sim/Hardware)

To set up your ROS2 environment and dependencies, see the README in the ROS2 workspace: [st_ws/README.md](st_ws/README.md)

To test the ROS2 deployment stack in sim, 

```
source st_ws/scripts/setup_sim.sh
ros2 launch g1_control deploy.launch.py \
  policy_path:=deploy/policy.onnx \
  recovery_policy_path:=deploy/recovery_policy.onnx \
  motion_path:=deploy/motion.bin
```

This will bring up a state machine and a MuJoCo scene to replicate the communication that would be seen on the hardware. You'll need to run the `export.py` script in `safe_tracking` first to generate the ONNX files and motion binary. 

To step through the state machine in a terminal (without a connection to the Unitree controller), you can run any of the following (after running `source st_ws/scripts/setup_sim.sh`):

```
ros2 topic pub --once /g1_control/start std_msgs/msg/Empty {}
ros2 topic pub --once /g1_control/stand std_msgs/msg/Empty {}
ros2 topic pub --once /g1_control/emergency_stop std_msgs/msg/Empty {}
ros2 topic pub --once /g1_control/reset std_msgs/msg/Empty {}
```

Hardware deployment follows the same procedure. See the [ConstrainedMimic README](https://github.com/StanfordASL/constrainedmimic) for more details.



## Acknowlegments

This repo builds heavily on [BeyondMimic](https://beyondmimic.github.io/), particularly, the reference implementation in [mjlab](https://github.com/mujocolab/mjlab), which we used to validate our implementation in our [asl-rl](https://github.com/StanfordASL/asl_rl) trainer. The ROS2 deployment code builds on [ConstrainedMimic](https://github.com/StanfordASL/constrainedmimic).


## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This project is licensed under the Apache-2.0 License. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for any third-party assets (meshes, xmls).


## Citation

```
@article{morton2026safetracking,
  author={Morton, Daniel and Pavone, Marco and Sferrazza, Carlo and Sreenath, Koushil},
  title={Safety-Conditioned Motion Tracking for Humanoid Robots},
  journal={arXiv preprint arXiv:2612.03087},
  year={2026},
}
```