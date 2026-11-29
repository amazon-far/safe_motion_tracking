"""Stand recovery for deployment: return to the home pose from motion states

Episodes start at a random upright frame of the reference motion and the policy
is rewarded for reaching and holding the home pose. On the robot, this policy
holds the robot standing before and after the tracking policy runs.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from asl_rl import Environment, Observation
from flax import struct
from mujoco import mjx

from st_rl.common import g1
from st_rl.common import math_utils as mu
from st_rl.common.domain_rand import DomainRandomization, DomainRandomizer
from st_rl.common.motion import MotionLoader
from st_rl.tracking.env import (
    body_vel_w,
    push,
    reference_state,
    soft_joint_limits,
)


@dataclass(frozen=True)
class RecoveryConfig:
    motion_file: str

    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = 250
    solver_iterations: int = 10
    solver_ls_iterations: int = 20
    soft_joint_pos_limit_factor: float = 0.9

    # Actor observation noise (uniform half-widths)
    noise_anchor_ori: float = 0.05
    noise_base_ang_vel: float = 0.2
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5

    # Rewards toward the home pose: weights and exp(-err / std^2) bandwidths
    w_anchor_height: float = 0.5
    w_anchor_ori: float = 0.5
    w_joint_pose: float = 1.0
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -10.0
    std_anchor_height: float = 0.2
    std_anchor_ori: float = 0.4
    std_joint_pose: float = 0.5
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14

    # Start states: upright motion frames, with RSI noise
    source_max_tilt: float = np.deg2rad(45.0)
    source_height_margin: float = 0.25
    rsi_pose: tuple[float, ...] = (0.05, 0.05, 0.01, 0.1, 0.1, 0.2)
    rsi_vel: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
    rsi_joint_pos: float = 0.1

    # Failure (termination) and success (standing) criteria
    failure_max_tilt: float = np.deg2rad(70.0)
    failure_height_margin: float = 0.35
    success_tilt: float = np.deg2rad(10.0)
    success_height_error: float = 0.08
    success_joint_error: float = 0.15
    success_joint_velocity: float = 0.3
    success_gyro: float = 0.25
    success_steps: int = 25

    push_interval_range: tuple[float, float] = (1.0, 3.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
    dr_com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)
    dr_foot_friction_range: tuple[float, float] = (0.3, 1.2)
    dr_encoder_bias_range: tuple[float, float] = (-0.01, 0.01)

    obs_clip: float = 100.0
    reward_clip: float = 100.0
    nconmax: int = 64
    njmax: int = 256
    num_envs: int = 1


@struct.dataclass
class RecoveryState:
    data: mjx.Data
    step: jax.Array
    last_act: jax.Array
    push_interval_steps: jax.Array
    success_count: jax.Array  # consecutive standing steps
    recovered: jax.Array
    recovery_step: jax.Array
    dr: DomainRandomization


class RecoveryEnv(Environment):
    def __init__(self, cfg: RecoveryConfig):
        self.cfg = cfg
        m = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
        m.opt.timestep = cfg.sim_dt
        m.opt.iterations = cfg.solver_iterations
        m.opt.ls_iterations = cfg.solver_ls_iterations
        self._mjx_model = mjx.put_model(m, impl="warp")
        self._data_template = mjx.make_data(
            m, impl="warp", naconmax=cfg.nconmax * cfg.num_envs, njmax=cfg.njmax
        )
        self._n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)
        self._nu = m.nu

        self._default_pose = jnp.array(m.keyframe("home").qpos[7:])
        self._action_scale = jnp.array(g1.ACTION_SCALE)
        self._soft_lowers, self._soft_uppers = soft_joint_limits(
            m, cfg.soft_joint_pos_limit_factor
        )
        self._body_ids = np.array([m.body(n).id for n in g1.TRACKED_BODY_NAMES])
        self._anchor_idx = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
        self._anchor_id = m.body(g1.ANCHOR_BODY).id
        self._body_rootid = jnp.array(m.body_rootid)
        self._gyro_adr = int(m.sensor(g1.GYRO_SENSOR).adr[0])
        self._linvel_adr = int(m.sensor(g1.LOCAL_LINVEL_SENSOR).adr[0])
        self._motion = MotionLoader(cfg.motion_file, self._body_ids - 1)

        # Home-pose body targets and anchor height
        home = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, home, m.keyframe("home").id)
        mujoco.mj_forward(m, home)
        self._home_pos = jnp.array(home.xpos[self._body_ids])
        self._home_quat = jnp.array(home.xquat[self._body_ids])
        self._home_height = float(home.xpos[self._anchor_id, 2])

        # Upright motion frames to start from
        anchor_pos = np.asarray(self._motion.body_pos_w[:, self._anchor_idx])
        anchor_quat = np.asarray(self._motion.body_quat_w[:, self._anchor_idx])
        up_z = 1.0 - 2.0 * (anchor_quat[:, 1] ** 2 + anchor_quat[:, 2] ** 2)
        upright = (up_z >= np.cos(cfg.source_max_tilt)) & (
            anchor_pos[:, 2] >= self._home_height - cfg.source_height_margin
        )
        if not upright.any():
            raise ValueError("The motion has no upright frames to recover from")
        self._source_frames = jnp.array(np.flatnonzero(upright))

        self._randomizer = DomainRandomizer(
            nu=self._nu,
            torso_body_id=m.body(g1.COM_RANDOMIZATION_BODY).id,
            foot_geom_ids=tuple(m.geom(n).id for n in g1.FOOT_GEOM_NAMES),
            com_offset_half=cfg.dr_com_offset_half,
            foot_friction_range=cfg.dr_foot_friction_range,
            encoder_bias_range=cfg.dr_encoder_bias_range,
        )

    @property
    def action_dim(self) -> int:
        return self._nu

    def _targets(self, data: mjx.Data) -> tuple[jax.Array, jax.Array]:
        """Home-pose bodies re-anchored to the robot's planar anchor pose."""
        home_anchor_pos = self._home_pos[self._anchor_idx]
        home_anchor_quat = self._home_quat[self._anchor_idx]
        anchor_pos = data.xpos[self._anchor_id].at[2].set(home_anchor_pos[2])
        # Heading from the projected x-axis, so it stays defined when tilted
        yaw = mu.projected_yaw_quat(
            mu.quat_mul(data.xquat[self._anchor_id], mu.quat_inv(home_anchor_quat))
        )
        pos = anchor_pos + mu.quat_apply(yaw, self._home_pos - home_anchor_pos)
        return pos, mu.quat_mul(yaw, self._home_quat)

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, RecoveryState]:
        frame_key, rsi_key, push_key, dr_key, obs_key = jax.random.split(key, 5)
        dr = self._randomizer.sample(dr_key)
        model = self._randomizer.randomize_model(self._mjx_model, dr)
        frame = jax.random.choice(frame_key, self._source_frames)
        qpos, qvel = reference_state(
            self._motion, frame, rsi_key, self.cfg, self._soft_lowers, self._soft_uppers
        )
        data = mjx.forward(
            model, self._data_template.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        )
        low, high = self.cfg.push_interval_range
        interval = jax.random.uniform(push_key, minval=low, maxval=high)
        state = RecoveryState(
            data=data,
            step=jnp.array(0, dtype=jnp.int32),
            last_act=jnp.zeros(self._nu),
            push_interval_steps=jnp.round(interval / self.cfg.ctrl_dt).astype(
                jnp.int32
            ),
            success_count=jnp.array(0, dtype=jnp.int32),
            recovered=jnp.array(False),
            recovery_step=jnp.array(self.cfg.episode_length, dtype=jnp.int32),
            dr=dr,
        )
        return self._get_obs(state, obs_key), state

    def step(self, key: jax.Array, state: RecoveryState, action: jax.Array, ctx=None):
        cfg = self.cfg
        push_key, obs_key = jax.random.split(key)
        model = self._randomizer.randomize_model(self._mjx_model, state.dr)
        data = push(
            state.data,
            state.step,
            state.push_interval_steps,
            push_key,
            cfg.push_velocity,
        )
        ctrl = self._default_pose + action * self._action_scale - state.dr.encoder_bias
        data = jax.lax.scan(
            lambda d, _: (mjx.step(model, d.replace(ctrl=ctrl)), None),
            data,
            length=self._n_substeps,
        )[0]
        data = mjx.forward(model, data)

        step = state.step + 1
        standing = self._is_standing(data)
        success_count = jnp.where(standing, state.success_count + 1, 0)
        newly_recovered = ~state.recovered & (success_count >= cfg.success_steps)
        next_state = state.replace(
            data=data,
            step=step,
            last_act=action,
            success_count=success_count,
            recovered=state.recovered | newly_recovered,
            recovery_step=jnp.where(newly_recovered, step, state.recovery_step),
        )
        terminated = self._failed(data)
        reward, info = self._reward(data, action, state.last_act)
        info |= {
            "recovery/standing": standing.astype(jnp.float32),
            "recovery/recovered": next_state.recovered.astype(jnp.float32),
            "recovery/time_s": jnp.where(
                next_state.recovered, next_state.recovery_step * cfg.ctrl_dt, 0.0
            ),
            "recovery/failure": terminated.astype(jnp.float32),
        }
        obs = self._get_obs(next_state, obs_key)
        return obs, next_state, reward, terminated, step >= cfg.episode_length, info

    def _get_obs(self, state: RecoveryState, key: jax.Array) -> Observation:
        """Same layout as the tracking actor (without the safety block), with the
        home pose as a constant command."""
        cfg, data = self.cfg, state.data
        target_pos, target_quat = self._targets(data)
        anchor_pos, anchor_quat = (
            data.xpos[self._anchor_id],
            data.xquat[self._anchor_id],
        )
        anchor_pos_b, anchor_ori_b = mu.subtract_frame_transforms(
            anchor_pos,
            anchor_quat,
            target_pos[self._anchor_idx],
            target_quat[self._anchor_idx],
        )
        anchor_ori = mu.matrix_from_quat(anchor_ori_b)[..., :2].reshape(-1)
        command = jnp.concatenate([self._default_pose, jnp.zeros(self._nu)])
        ang_vel = data.sensordata[self._gyro_adr : self._gyro_adr + 3]
        joint_pos = data.qpos[7:] - self._default_pose
        joint_vel = data.qvel[6:]

        def noisy(x, scale, k):
            return x + jax.random.uniform(k, x.shape, minval=-scale, maxval=scale)

        k = jax.random.split(key, 4)
        actor = jnp.concatenate(
            [
                command,
                noisy(anchor_ori, cfg.noise_anchor_ori, k[0]),
                noisy(ang_vel, cfg.noise_base_ang_vel, k[1]),
                noisy(joint_pos + state.dr.encoder_bias, cfg.noise_joint_pos, k[2]),
                noisy(joint_vel, cfg.noise_joint_vel, k[3]),
                state.last_act,
            ]
        )
        body_pos, body_quat = data.xpos[self._body_ids], data.xquat[self._body_ids]
        body_pos_b, body_quat_b = mu.subtract_frame_transforms(
            jnp.broadcast_to(anchor_pos, body_pos.shape),
            jnp.broadcast_to(anchor_quat, body_quat.shape),
            body_pos,
            body_quat,
        )
        critic = jnp.concatenate(
            [
                command,
                anchor_pos_b,
                anchor_ori,
                body_pos_b.reshape(-1),
                mu.matrix_from_quat(body_quat_b)[..., :2].reshape(-1),
                data.sensordata[self._linvel_adr : self._linvel_adr + 3],
                ang_vel,
                joint_pos,
                joint_vel,
                state.last_act,
            ]
        )

        def clean(x):
            return jnp.clip(jnp.nan_to_num(x), -cfg.obs_clip, cfg.obs_clip)

        return Observation(actor=clean(actor), critic=clean(critic))

    def _reward(self, data: mjx.Data, action, last_act):
        cfg = self.cfg
        target_pos, target_quat = self._targets(data)
        body_pos, body_quat = data.xpos[self._body_ids], data.xquat[self._body_ids]
        anchor_pos, anchor_quat = (
            data.xpos[self._anchor_id],
            data.xquat[self._anchor_id],
        )
        lin_vel, ang_vel = body_vel_w(data, self._body_ids, self._body_rootid)
        qpos = data.qpos[7:]
        joint_limit = jnp.sum(
            jnp.clip(self._soft_lowers - qpos, min=0.0)
            + jnp.clip(qpos - self._soft_uppers, min=0.0)
        )

        def kernel(error, std):
            return jnp.exp(-error / std**2)

        a = self._anchor_idx
        terms = {
            "anchor_height": cfg.w_anchor_height
            * kernel(
                jnp.square(target_pos[a, 2] - anchor_pos[2]), cfg.std_anchor_height
            ),
            "anchor_ori": cfg.w_anchor_ori
            * kernel(
                mu.quat_error_magnitude(target_quat[a], anchor_quat) ** 2,
                cfg.std_anchor_ori,
            ),
            "joint_pose": cfg.w_joint_pose
            * kernel(
                jnp.mean(jnp.square(qpos - self._default_pose)), cfg.std_joint_pose
            ),
            "body_pos": cfg.w_body_pos
            * kernel(
                jnp.mean(jnp.sum(jnp.square(target_pos - body_pos), -1)),
                cfg.std_body_pos,
            ),
            "body_ori": cfg.w_body_ori
            * kernel(
                jnp.mean(mu.quat_error_magnitude(target_quat, body_quat) ** 2),
                cfg.std_body_ori,
            ),
            "body_lin_vel": cfg.w_body_lin_vel
            * kernel(jnp.mean(jnp.sum(jnp.square(lin_vel), -1)), cfg.std_body_lin_vel),
            "body_ang_vel": cfg.w_body_ang_vel
            * kernel(jnp.mean(jnp.sum(jnp.square(ang_vel), -1)), cfg.std_body_ang_vel),
            "action_rate": cfg.w_action_rate * jnp.sum(jnp.square(action - last_act)),
            "joint_limit": cfg.w_joint_limit * joint_limit,
        }
        reward = jnp.nan_to_num(sum(terms.values()) * cfg.ctrl_dt)
        reward = jnp.clip(reward, -cfg.reward_clip, cfg.reward_clip)
        return reward, {f"reward/{k}": v for k, v in terms.items()}

    def _anchor_up(self, data: mjx.Data) -> jax.Array:
        """z component of the anchor's up axis."""
        gravity_b = mu.quat_apply_inverse(
            data.xquat[self._anchor_id], jnp.array([0.0, 0.0, -1.0])
        )
        return -gravity_b[2]

    def _failed(self, data: mjx.Data) -> jax.Array:
        cfg = self.cfg
        fell = self._anchor_up(data) < jnp.cos(cfg.failure_max_tilt)
        too_low = (
            data.xpos[self._anchor_id, 2]
            < self._home_height - cfg.failure_height_margin
        )
        nan = jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()
        return fell | too_low | nan

    def _is_standing(self, data: mjx.Data) -> jax.Array:
        cfg = self.cfg
        joint_error = jnp.sqrt(jnp.mean(jnp.square(data.qpos[7:] - self._default_pose)))
        joint_speed = jnp.sqrt(jnp.mean(jnp.square(data.qvel[6:])))
        gyro = data.sensordata[self._gyro_adr : self._gyro_adr + 3]
        return (
            (self._anchor_up(data) >= jnp.cos(cfg.success_tilt))
            & (
                jnp.abs(data.xpos[self._anchor_id, 2] - self._home_height)
                <= cfg.success_height_error
            )
            & (joint_error <= cfg.success_joint_error)
            & (joint_speed <= cfg.success_joint_velocity)
            & (jnp.linalg.norm(gyro) <= cfg.success_gyro)
        )
