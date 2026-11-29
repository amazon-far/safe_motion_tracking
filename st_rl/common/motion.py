"""Reference motions in the mjlab / BeyondMimic ``.npz`` format

A motion holds, per frame at 50 Hz: ``joint_pos``, ``joint_vel`` (T, 29) and the
world-frame ``body_pos_w``, ``body_quat_w``, ``body_lin_vel_w``,
``body_ang_vel_w`` (T, num_bodies, ...) of every G1 body except the world.

Run this module to convert a retargeted motion from ``frax.ik`` (an ``.npz`` with
``q = [root position, root wxyz quaternion, joints]``, ``fps``, ``joint_names``)::

    python -m st_rl.common.motion frax_motion.npz motion.npz
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import mujoco
import numpy as np

from st_rl.common import g1

FPS = 50.0


class MotionLoader:
    """A reference motion sliced to the given bodies, as JAX arrays."""

    def __init__(self, motion_file: str | Path, body_indexes: Sequence[int]) -> None:
        with np.load(motion_file) as data:
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if fps != FPS:
                raise ValueError(f"{motion_file} is at {fps} fps, expected {FPS}")
            arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        body_indexes = np.asarray(body_indexes)
        self.time_step_total = int(arrays["joint_pos"].shape[0])
        self.joint_pos = jnp.asarray(arrays["joint_pos"])
        self.joint_vel = jnp.asarray(arrays["joint_vel"])
        self.body_pos_w = jnp.asarray(arrays["body_pos_w"][:, body_indexes])
        self.body_quat_w = jnp.asarray(arrays["body_quat_w"][:, body_indexes])
        self.body_lin_vel_w = jnp.asarray(arrays["body_lin_vel_w"][:, body_indexes])
        self.body_ang_vel_w = jnp.asarray(arrays["body_ang_vel_w"][:, body_indexes])


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    small = sin < 1e-6
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin))
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _resample(q: np.ndarray, fps: float) -> np.ndarray:
    """Resample (T, nq) configurations to 50 Hz (lerp, slerp for the root)."""
    times = np.arange(0.0, (len(q) - 1) / fps + 1e-9, 1.0 / FPS)
    src = times * fps
    i0 = np.minimum(np.floor(src).astype(int), len(q) - 2)
    t = (src - i0)[:, None]
    out = (1.0 - t) * q[i0] + t * q[i0 + 1]
    out[:, 3:7] = _slerp(q[i0, 3:7], q[i0 + 1, 3:7], t)
    return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    xyz = quat[..., 1:]
    t = 2.0 * np.cross(xyz, vec)
    return vec - quat[..., :1] * t + np.cross(xyz, t)


def _angular_velocity_w(quat: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity of a (T, 4) trajectory (mjlab so3 derivative)."""
    rel = _quat_mul(quat[2:], quat[:-2] * np.array([1.0, -1.0, -1.0, -1.0]))
    rel *= np.where(rel[:, :1] < 0.0, -1.0, 1.0)
    sin_half = np.linalg.norm(rel[:, 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, rel[:, :1])
    omega = rel[:, 1:] / np.maximum(sin_half, 1e-12) * angle / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]])


def convert_frax_motion(path: str | Path) -> dict[str, np.ndarray]:
    """frax.ik motion -> training motion arrays (50 Hz, MuJoCo forward kinematics)."""
    model = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
    data = mujoco.MjData(model)
    with np.load(path) as motion:
        q = np.asarray(motion["q"], dtype=np.float64)
        fps = float(motion["fps"])
        names = [str(n) for n in motion["joint_names"]]
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    q = np.concatenate([q[:, :7], q[:, [7 + names.index(n) for n in joints]]], axis=1)
    return motion_from_qpos(model, data, _resample(q, fps))


def motion_from_qpos(model, data, q: np.ndarray) -> dict[str, np.ndarray]:
    """Training motion arrays from (T, nq) 50 Hz configurations."""
    dt = 1.0 / FPS
    ang_vel_w = _angular_velocity_w(q[:, 3:7], dt)
    qvel = np.concatenate(
        [
            np.gradient(q[:, :3], dt, axis=0),
            _rotate_inverse(
                q[:, 3:7], ang_vel_w
            ),  # free-joint angular velocity is local
            np.gradient(q[:, 7:], dt, axis=0),
        ],
        axis=1,
    )
    body_pos, body_quat, body_vel = [], [], []
    velocity = np.zeros(6)
    for qpos, v in zip(q, qvel):
        data.qpos[:], data.qvel[:] = qpos, v
        mujoco.mj_forward(model, data)
        vel = []
        for body in range(1, model.nbody):
            # [angular, linear] velocity at the body origin, world orientation
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0
            )
            vel.append(velocity.copy())
        body_pos.append(data.xpos[1:].copy())
        body_quat.append(data.xquat[1:].copy())
        body_vel.append(vel)
    body_vel = np.asarray(body_vel)
    return {
        "fps": np.array([FPS]),
        "joint_pos": q[:, 7:],
        "joint_vel": qvel[:, 6:],
        "body_pos_w": np.asarray(body_pos),
        "body_quat_w": np.asarray(body_quat),
        "body_lin_vel_w": body_vel[..., 3:],
        "body_ang_vel_w": body_vel[..., :3],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a frax.ik motion for training"
    )
    parser.add_argument("input", type=Path, help="frax.ik .npz (q, fps, joint_names)")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    arrays = convert_frax_motion(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, **{k: v.astype(np.float32) for k, v in arrays.items()}
    )
    print(f"Wrote {args.output} ({len(arrays['joint_pos'])} frames at {FPS:g} Hz)")


if __name__ == "__main__":
    main()
