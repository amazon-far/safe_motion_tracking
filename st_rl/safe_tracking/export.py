"""Export policies and a motion for the ROS 2 deployment (st_ws)

    python -m st_rl.safe_tracking.export --motion-file motion.npz \\
        --checkpoint logs/motion/termination/model_70000.pkl \\
        --recovery-checkpoint logs/motion/recovery/model_30000.pkl --output-dir deploy

writes ``policy.onnx``, ``recovery_policy.onnx``, and ``motion.bin``.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import pickle
import struct
from pathlib import Path

import mujoco
import numpy as np
from asl_rl import ActorCritic, NormalizerState
from asl_rl.onnx_utils import export_to_onnx

from st_rl.common import g1
from st_rl.safe_tracking.spheres import SphereModel

TRACKING_INPUTS = 224
RECOVERY_INPUTS = 154
# motion.bin: a header (magic, version, frames, joints, spheres, fps), then the
# float32 arrays of export_motion() in order (read by onnx_policy_node.cpp)
MOTION_HEADER = struct.Struct("<8sIIIIf")
MOTION_VERSION = 1


def export_policy(checkpoint: Path, output: Path, num_inputs: int) -> None:
    with checkpoint.open("rb") as f:
        ckpt = pickle.load(f)
    cfg, params = ckpt["cfg"], ckpt["params"]
    inputs = int(np.shape(params["Dense_0"]["kernel"])[0])
    if inputs != num_inputs:
        raise ValueError(f"{checkpoint} has {inputs} inputs, expected {num_inputs}")
    model = ActorCritic(
        action_dim=int(np.shape(params["log_std"])[0]),
        actor_hidden_dims=tuple(cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(cfg["critic_hidden_dims"]),
        activation=cfg["activation"],
    )
    normalizer = None
    if cfg["obs_normalization"]:
        norm = ckpt["normalizer"]
        normalizer = NormalizerState(
            mean=np.asarray(norm["mean"]["actor"]),
            var=np.asarray(norm["var"]["actor"]),
            count=np.asarray(norm["count"]),
        )
    export_to_onnx(model, params, str(output), normalizer=normalizer)
    print(f"Wrote {output}")


def export_motion(motion_file: Path, output: Path) -> None:
    """Joint references, anchor poses, and reference sphere centers per frame."""
    model = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
    spheres = SphereModel(model)
    with np.load(motion_file) as motion:
        body_pos = np.asarray(motion["body_pos_w"])
        body_quat = np.asarray(motion["body_quat_w"])
        arrays = [
            motion["joint_pos"],
            motion["joint_vel"],
            body_pos[:, model.body(g1.ANCHOR_BODY).id - 1],
            body_quat[:, model.body(g1.ANCHOR_BODY).id - 1],
            np.asarray(
                spheres.centers_from_body_poses(
                    body_pos[:, spheres.body_ids - 1],
                    body_quat[:, spheres.body_ids - 1],
                )
            ),
        ]
        fps = float(np.asarray(motion["fps"]).reshape(-1)[0])
    frames, joints = arrays[0].shape
    with output.open("wb") as f:
        f.write(
            MOTION_HEADER.pack(
                b"STMOTION", MOTION_VERSION, frames, joints, spheres.num_spheres, fps
            )
        )
        for array in arrays:
            f.write(np.asarray(array, dtype="<f4").tobytes(order="C"))
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--recovery-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_policy(args.checkpoint, args.output_dir / "policy.onnx", TRACKING_INPUTS)
    if args.recovery_checkpoint:
        export_policy(
            args.recovery_checkpoint,
            args.output_dir / "recovery_policy.onnx",
            RECOVERY_INPUTS,
        )
    export_motion(args.motion_file, args.output_dir / "motion.bin")


if __name__ == "__main__":
    main()
