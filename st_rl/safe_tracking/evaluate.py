"""Evaluate policies in MuJoCo on the CPU (1 kHz physics) in static scenes

Episodes are windows of the motion with stratified start frames, each in its own
random scene, and every policy sees the same windows and scenes. Collisions are
measured against frax's full 46-sphere G1 collision model.

    python -m st_rl.safe_tracking.evaluate --motion-file motion.npz --scene spheres \\
        --policy nominal=logs/motion/tracking/model_30000.pkl \\
        --policy safe=logs/motion/termination/model_70000.pkl --json report.json

The reported ``penetration_area_m_s`` is the expected penetration depth in each
1 s motion bin, summed over the motion (the area under the violation histogram).
Use ``--scene none`` for clean tracking error (MPJPE = ``error_body_pos``).
"""

import os

# MuJoCo is the physics; JAX only runs the policy and the observation
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("JAX_ENABLE_X64", "True")

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from asl_rl import load_policy
from frax import load_g1

from st_rl.common import g1
from st_rl.common import math_utils as mu
from st_rl.common.motion import MotionLoader
from st_rl.safe_tracking import proximity, scenes
from st_rl.safe_tracking.env import SafeTrackingConfig
from st_rl.safe_tracking.spheres import SphereModel
from st_rl.tracking.env import (
    actor_observation,
    anchor_orientation_6d,
    anchored_body_poses,
    tracking_errors,
    tracking_failures,
)

CTRL_DT = 0.02
SIM_DT = 0.001
NOMINAL_INPUTS, SAFE_INPUTS = 154, 224  # actor inputs without / with safety
TRACKING_METRICS = ("error_body_pos", "error_body_ori", "error_anchor_pos")


class CpuSim:
    """The G1 in MuJoCo CPU, with the deployment observation pipeline."""

    def __init__(self, motion_file: str):
        self.cfg = SafeTrackingConfig(motion_file=motion_file)
        m = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
        m.opt.timestep = SIM_DT
        m.opt.iterations = self.cfg.solver_iterations
        m.opt.ls_iterations = self.cfg.solver_ls_iterations
        self.model, self.data = m, mujoco.MjData(m)
        self.n_substeps = round(CTRL_DT / SIM_DT)
        self.home = m.keyframe("home").qpos[7:].copy()
        self.action_scale = np.asarray(g1.ACTION_SCALE)
        self.body_ids = np.array([m.body(n).id for n in g1.TRACKED_BODY_NAMES])
        self.gyro_adr = int(m.sensor(g1.GYRO_SENSOR).adr[0])
        self.motion = MotionLoader(motion_file, self.body_ids - 1)
        self.num_frames = self.motion.time_step_total
        self.spheres = SphereModel(m)
        self.frax = load_g1()
        lowers, uppers = m.jnt_range[1:].T
        center, half = (lowers + uppers) / 2, (uppers - lowers) / 2
        self.soft_lowers = center - half * self.cfg.soft_joint_pos_limit_factor
        self.soft_uppers = center + half * self.cfg.soft_joint_pos_limit_factor

    def reset(self, frame: int) -> None:
        """Start exactly on the reference."""
        motion, d = self.motion, self.data
        root_quat = np.asarray(motion.body_quat_w[frame, 0])
        joint_pos = np.clip(
            np.asarray(motion.joint_pos[frame]), self.soft_lowers, self.soft_uppers
        )
        ang_vel_b = mu.quat_apply_inverse(
            root_quat, np.asarray(motion.body_ang_vel_w[frame, 0])
        )
        mujoco.mj_resetData(self.model, d)
        d.qpos[:] = np.concatenate(
            [np.asarray(motion.body_pos_w[frame, 0]), root_quat, joint_pos]
        )
        d.qvel[:] = np.concatenate(
            [
                np.asarray(motion.body_lin_vel_w[frame, 0]),
                ang_vel_b,
                np.asarray(motion.joint_vel[frame]),
            ]
        )
        d.ctrl[:] = joint_pos
        mujoco.mj_forward(self.model, d)

    def step(self, action: np.ndarray) -> None:
        self.data.ctrl[:] = self.home + action * self.action_scale
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

    def sphere_centers(self) -> np.ndarray:
        return np.asarray(
            self.spheres.centers_w(self.data.xpos, self.data.xquat), np.float32
        )

    def controller(self, policy, kind: str, safety_inputs: bool = True):
        """Jitted (frame, last action, robot state, scene) -> (action, metrics).

        Without ``safety_inputs`` (a nominal policy) the observation has no
        safety block, but penetration is still measured."""
        cfg, motion, spheres, frax = self.cfg, self.motion, self.spheres, self.frax
        anchor = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
        root = g1.TRACKED_BODY_NAMES.index(g1.ROOT_BODY)
        lookahead = jnp.array(
            [max(1, round(t / CTRL_DT)) for t in cfg.proximity_lookahead_times]
        )
        safety_dim = proximity.observation_dim(
            spheres.num_spheres, len(cfg.proximity_lookahead_times)
        )
        frax_radii = jnp.asarray(frax.flat_collision_radii, jnp.float32)
        home = jnp.asarray(self.home)

        @jax.jit
        def control(
            frame,
            last_action,
            qpos,
            qvel,
            body_pos,
            body_quat,
            gyro,
            sphere_pos,
            sphere_vel,
            scene,
        ):
            # Zeros in an empty scene; a nominal policy has no safety inputs
            safety = jnp.zeros(safety_dim if safety_inputs else 0)
            penetration = jnp.array(0.0)
            if kind != "none" and safety_inputs:
                targets = jnp.minimum(frame + lookahead, self.num_frames - 1)

                def future(target):
                    pos, quat = anchored_body_poses(
                        motion, frame, target, body_pos[anchor], body_quat[anchor]
                    )
                    return spheres.centers_from_tracked_bodies(pos, quat)

                safety = scenes.encode(
                    kind,
                    scene,
                    sphere_pos,
                    sphere_vel,
                    spheres.radii,
                    body_quat[root],
                    jax.vmap(future)(targets),
                    cfg.proximity_alpha,
                    cfg.proximity_softmin_k,
                )
            if kind != "none":
                gt = scenes.clearances(
                    kind, scene, frax.link_collision_positions(qpos), frax_radii
                )
                penetration = jnp.maximum(-jnp.min(gt), 0.0)
            obs = actor_observation(
                motion,
                frame,
                anchor_orientation_6d(motion, frame, body_quat[anchor]),
                gyro,
                qpos[7:] - home,
                qvel[6:],
                last_action,
                safety,
            )
            obs = jnp.clip(jnp.nan_to_num(obs), -cfg.obs_clip, cfg.obs_clip).astype(
                jnp.float32
            )
            failures = tracking_failures(cfg, motion, frame, body_pos, body_quat)
            failed = jnp.any(jnp.stack(list(failures.values())))
            failed |= jnp.isnan(qpos).any() | jnp.isnan(qvel).any()
            metrics = tracking_errors(motion, frame, body_pos, body_quat) | {
                "terminated": failed,
                "penetration": penetration,
            }
            return policy(obs), metrics

        return control

    def run_episode(
        self, control, scene, start: int, horizon: int, observer=None
    ) -> dict:
        """Roll out one window; returns per-step metrics (padded with alive=0).

        ``observer(frame)`` is called after every control step; returning False
        stops the episode.
        """
        d = self.data
        self.reset(start)

        def robot_state():
            return (
                d.qpos.astype(np.float32),
                d.qvel.astype(np.float32),
                d.xpos[self.body_ids].astype(np.float32),
                d.xquat[self.body_ids].astype(np.float32),
                d.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32),
            )

        spheres = self.sphere_centers()
        velocity = np.zeros_like(spheres)
        zeros = np.zeros(len(self.home), np.float32)
        action, _ = control(start, zeros, *robot_state(), spheres, velocity, scene)
        records = {
            k: np.zeros(horizon)
            for k in ("alive", "frame", "terminated", "penetration", *TRACKING_METRICS)
        }
        ema = self.cfg.proximity_velocity_ema
        for i in range(horizon):
            self.step(np.asarray(action))
            previous, spheres = spheres, self.sphere_centers()
            velocity = ema * (spheres - previous) / CTRL_DT + (1 - ema) * velocity
            frame = start + i + 1
            next_action, metrics = control(
                frame, action, *robot_state(), spheres, velocity, scene
            )
            records["alive"][i], records["frame"][i] = 1.0, frame
            for k, v in metrics.items():
                records[k][i] = float(v)
            if bool(metrics["terminated"]) or (
                observer is not None and not observer(frame)
            ):
                break
            action = next_action
        return records


def load_actor(path: str, sim: CpuSim, kind: str):
    """A controller for a nominal or safe tracking checkpoint."""
    policy, obs_dim = load_policy(path)
    if obs_dim not in (NOMINAL_INPUTS, SAFE_INPUTS):
        raise ValueError(f"{path} has {obs_dim} inputs, not a tracking policy")
    return sim.controller(policy, kind, safety_inputs=obs_dim == SAFE_INPUTS)


def start_frames(num_frames: int, horizon: int, count: int, seed: int) -> np.ndarray:
    """Stratified window starts covering the motion."""
    rng = np.random.default_rng(seed)
    last = max(num_frames - 1 - horizon, 0)
    return np.floor((np.arange(count) + rng.random(count)) / count * last).astype(int)


def summarize(steps: dict[str, np.ndarray], num_frames: int) -> dict:
    """Episode and per-1-s-bin statistics from stacked (episodes, horizon) steps."""
    alive = steps["alive"] > 0.5
    penetration = np.where(alive, steps["penetration"], 0.0)
    terminated = np.any(alive & (steps["terminated"] > 0.5), axis=1)
    violated = np.any(alive & (penetration > 0.0), axis=1)
    summary = {
        "episodes": int(alive.shape[0]),
        "completion_rate": float(np.mean(~terminated)),
        "violation_episode_rate": float(np.mean(violated)),
        "violation_step_fraction": float(np.sum(penetration > 0.0) / alive.sum()),
        "max_penetration_mean": float(np.mean(penetration.max(axis=1))),
    } | {k: float(steps[k][alive].mean()) for k in TRACKING_METRICS}

    bin_frames = round(1.0 / CTRL_DT)
    num_bins = -(-num_frames // bin_frames)
    bins = steps["frame"][alive].astype(int) // bin_frames
    count = np.bincount(bins, minlength=num_bins)

    def binned(values):
        total = np.bincount(bins, weights=values[alive], minlength=num_bins)
        return np.divide(total, count, out=np.full(num_bins, np.nan), where=count > 0)

    mean_penetration = binned(penetration)
    summary["penetration_area_m_s"] = float(np.nansum(mean_penetration) * 1.0)
    profile = {
        "time_s": (np.arange(num_bins) * 1.0).tolist(),
        "steps": count.tolist(),
        "penetration_m": mean_penetration.tolist(),
        "violation_rate": binned((penetration > 0.0).astype(float)).tolist(),
        "error_body_pos": binned(steps["error_body_pos"]).tolist(),
    }
    return {"summary": summary, "profile": profile}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--policy", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--scene", choices=scenes.SCENES, default="spheres")
    parser.add_argument("--difficulty", choices=scenes.DIFFICULTIES, default="medium")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument(
        "--duration", type=float, default=5.0, help="Seconds per episode"
    )
    parser.add_argument(
        "--start-time", type=float, help="Fixed start (s) instead of stratified starts"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=str, help="Write the report here")
    args = parser.parse_args()

    sim = CpuSim(args.motion_file)
    horizon = round(args.duration / CTRL_DT)
    if args.start_time is None:
        starts = start_frames(sim.num_frames, horizon, args.episodes, args.seed)
    else:
        starts = np.full(args.episodes, round(args.start_time / CTRL_DT))
    horizons = np.minimum(horizon, sim.num_frames - 1 - starts)
    scene_list = [
        scenes.generate(
            args.scene, args.difficulty, args.seed + i, sim.motion.body_pos_w[s, 0, :2]
        )
        for i, s in enumerate(starts)
    ]

    report = {
        "motion": Path(args.motion_file).stem,
        "scene": args.scene,
        "difficulty": args.difficulty,
        "duration_s": args.duration,
        "seed": args.seed,
        "policies": {},
    }
    for spec in args.policy:
        name, _, path = spec.partition("=")
        control = load_actor(path, sim, args.scene)
        print(f"{name}: {len(starts)} episodes x {args.duration:g} s ({path})")
        episodes = [
            sim.run_episode(control, sc, int(s), int(h))
            for s, h, sc in zip(starts, horizons, scene_list)
        ]
        width = max(len(e["alive"]) for e in episodes)
        steps = {
            k: np.stack([np.pad(e[k], (0, width - len(e[k]))) for e in episodes])
            for k in episodes[0]
        }
        report["policies"][name] = {"checkpoint": path} | summarize(
            steps, sim.num_frames
        )

    names = list(report["policies"])
    keys = list(report["policies"][names[0]]["summary"])
    print(f"\n{'':26}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        print(
            f"{k:26}"
            + "".join(f"{report['policies'][n]['summary'][k]:>14.4g}" for n in names)
        )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
