"""Whole-body motion tracking for the G1 (MuJoCo Warp), following BeyondMimic / mjlab

This is the nominal task: the first stage of the safety curriculum, which
st_rl.safe_tracking extends with obstacles and the proximity observation.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from asl_rl import Environment, Observation
from flax import struct
from mujoco import mjx

from st_rl.common import g1
from st_rl.common import math_utils as mu
from st_rl.common.adaptive_sampling import AdaptiveSampler
from st_rl.common.domain_rand import DomainRandomization, DomainRandomizer
from st_rl.common.motion import MotionLoader


@dataclass(frozen=True)
class TrackingConfig:
    motion_file: str

    # Timing and solver (mjlab: 200 Hz physics, 50 Hz control, 10 s episodes)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = 500
    solver_iterations: int = 20
    solver_ls_iterations: int = 35

    # Actor observation noise (uniform half-widths)
    noise_anchor_ori: float = 0.05
    noise_base_ang_vel: float = 0.2
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5

    # Tracking rewards: weights and exp(-err / std^2) bandwidths
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -10.0
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    soft_joint_pos_limit_factor: float = 0.9

    # Tracking terminations
    anchor_pos_threshold: float = 0.25  # z only
    anchor_ori_threshold: float = 0.8  # projected gravity z
    ee_body_pos_threshold: float = 0.25  # z only

    # Reference state initialization noise, (x, y, z, roll, pitch, yaw)
    rsi_pose: tuple[float, ...] = (0.05, 0.05, 0.01, 0.1, 0.1, 0.2)
    rsi_vel: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
    rsi_joint_pos: float = 0.1

    # Start-frame sampling over 1 s bins (see AdaptiveSampler)
    adaptive_uniform_ratio: float = 1.0
    adaptive_kernel_size: int = 3
    adaptive_kernel_decay: float = 0.8
    adaptive_ema_alpha: float = 0.001
    adaptive_pool_axis: str | None = None

    # Actuation delay: the PD target follows the previous action for this many
    # physics substeps (sampled per episode)
    action_delay_substeps: tuple[int, int] = (1, 3)

    # Pushes and domain randomization
    push_interval_range: tuple[float, float] = (1.0, 3.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
    dr_com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)
    dr_foot_friction_range: tuple[float, float] = (0.3, 1.6)
    dr_encoder_bias_range: tuple[float, float] = (-0.01, 0.01)

    # Guards against a diverged simulation poisoning training
    obs_clip: float = 100.0
    reward_clip: float = 100.0

    # MuJoCo Warp buffers. The contact pool is shared by all worlds on a device,
    # so it is scaled by num_envs (environments per device)
    nconmax: int = 64
    njmax: int = 256
    num_envs: int = 1


# ----------------------------------------------------------------------------
# Shared with the safe tracking task, recovery, and CPU evaluation
# ----------------------------------------------------------------------------


def anchored_body_poses(
    motion: MotionLoader,
    anchor_step: jax.Array,
    target_step: jax.Array,
    robot_anchor_pos: jax.Array,
    robot_anchor_quat: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reference bodies at ``target_step``, re-anchored at ``anchor_step``.

    The reference's planar (xy, yaw) anchor pose at ``anchor_step`` is mapped
    onto the robot's anchor, and the same rigid transform is applied to the
    bodies at ``target_step``; heights and tilt come from the reference. With
    equal steps this is the tracking target; with a future ``target_step`` it is
    where the bodies would be if the robot tracked the reference from here.
    """
    anchor = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
    ref_pos = motion.body_pos_w[target_step]
    ref_quat = motion.body_quat_w[target_step]
    ref_anchor_pos = motion.body_pos_w[anchor_step, anchor]
    ref_anchor_quat = motion.body_quat_w[anchor_step, anchor]
    delta_pos = robot_anchor_pos.at[2].set(ref_anchor_pos[2])
    delta_ori = mu.yaw_quat(
        mu.quat_mul(robot_anchor_quat, mu.quat_inv(ref_anchor_quat))
    )
    delta_ori = jnp.broadcast_to(delta_ori, ref_quat.shape)
    body_pos = delta_pos + mu.quat_apply(delta_ori, ref_pos - ref_anchor_pos)
    return body_pos, mu.quat_mul(delta_ori, ref_quat)


def actor_observation(
    motion: MotionLoader,
    frame: jax.Array,
    anchor_ori_6d: jax.Array,
    base_ang_vel: jax.Array,
    joint_pos: jax.Array,
    joint_vel: jax.Array,
    last_action: jax.Array,
    safety: jax.Array,
) -> jax.Array:
    """The deployed policy's input. ``joint_pos`` is relative to the home pose
    and ``anchor_ori_6d`` comes from anchor_orientation_6d().

    No term needs a global state estimate. Layout:
    [ref joint pos, ref joint vel, anchor ori 6D, base ang vel, joint pos,
    joint vel, last action, safety (empty for the nominal task)].
    """
    return jnp.concatenate(
        [
            motion.joint_pos[frame],
            motion.joint_vel[frame],
            anchor_ori_6d,
            base_ang_vel,
            joint_pos,
            joint_vel,
            last_action,
            safety,
        ]
    )


def anchor_orientation_6d(
    motion: MotionLoader, frame: jax.Array, robot_anchor_quat: jax.Array
) -> jax.Array:
    """Reference anchor orientation in the robot anchor frame, as 2 matrix columns."""
    ref_quat = motion.body_quat_w[frame, g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)]
    relative = mu.quat_mul(mu.quat_inv(robot_anchor_quat), ref_quat)
    return mu.matrix_from_quat(relative)[..., :2].reshape(-1)


def tracking_failures(
    cfg: TrackingConfig,
    motion: MotionLoader,
    frame: jax.Array,
    body_pos: jax.Array,
    body_quat: jax.Array,
) -> dict[str, jax.Array]:
    """mjlab tracking terminations, given the robot's tracked-body poses."""
    anchor = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
    ee = np.array([g1.TRACKED_BODY_NAMES.index(n) for n in g1.EE_BODY_NAMES])
    ref_anchor_pos = motion.body_pos_w[frame, anchor]
    ref_anchor_quat = motion.body_quat_w[frame, anchor]
    target_pos, _ = anchored_body_poses(
        motion, frame, frame, body_pos[anchor], body_quat[anchor]
    )
    gravity = jnp.array([0.0, 0.0, -1.0])
    ori_error = (
        mu.quat_apply_inverse(ref_anchor_quat, gravity)[2]
        - mu.quat_apply_inverse(body_quat[anchor], gravity)[2]
    )
    return {
        "bad_anchor_pos": jnp.abs(ref_anchor_pos[2] - body_pos[anchor, 2])
        > cfg.anchor_pos_threshold,
        "bad_anchor_ori": jnp.abs(ori_error) > cfg.anchor_ori_threshold,
        "bad_ee_pos": jnp.any(
            jnp.abs(target_pos[ee, 2] - body_pos[ee, 2]) > cfg.ee_body_pos_threshold
        ),
    }


def tracking_errors(
    motion: MotionLoader, frame: jax.Array, body_pos: jax.Array, body_quat: jax.Array
) -> dict[str, jax.Array]:
    anchor = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
    target_pos, target_quat = anchored_body_poses(
        motion, frame, frame, body_pos[anchor], body_quat[anchor]
    )
    return {
        "error_body_pos": jnp.mean(jnp.linalg.norm(target_pos - body_pos, axis=-1)),
        "error_body_ori": jnp.mean(mu.quat_error_magnitude(target_quat, body_quat)),
        "error_anchor_pos": jnp.linalg.norm(
            motion.body_pos_w[frame, anchor] - body_pos[anchor]
        ),
    }


def reference_state(
    motion: MotionLoader,
    frame: jax.Array,
    key: jax.Array,
    cfg,
    joint_lowers: jax.Array,
    joint_uppers: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """(qpos, qvel) at a reference frame with RSI noise from ``cfg.rsi_*``."""
    pose_key, vel_key, joint_key = jax.random.split(key, 3)
    pose_range, vel_range = jnp.array(cfg.rsi_pose), jnp.array(cfg.rsi_vel)
    pose = jax.random.uniform(pose_key, (6,), minval=-pose_range, maxval=pose_range)
    vel = jax.random.uniform(vel_key, (6,), minval=-vel_range, maxval=vel_range)
    root_pos = motion.body_pos_w[frame, 0] + pose[:3]
    root_quat = mu.quat_mul(
        mu.quat_from_euler_xyz(pose[3], pose[4], pose[5]), motion.body_quat_w[frame, 0]
    )
    lin_vel = motion.body_lin_vel_w[frame, 0] + vel[:3]
    ang_vel = motion.body_ang_vel_w[frame, 0] + vel[3:]
    joint_pos = motion.joint_pos[frame]
    joint_pos += jax.random.uniform(
        joint_key, joint_pos.shape, minval=-cfg.rsi_joint_pos, maxval=cfg.rsi_joint_pos
    )
    joint_pos = jnp.clip(joint_pos, joint_lowers, joint_uppers)
    qpos = jnp.concatenate([root_pos, root_quat, joint_pos])
    # Free-joint angular velocity is in the body frame
    ang_vel_b = mu.quat_apply_inverse(root_quat, ang_vel)
    return qpos, jnp.concatenate([lin_vel, ang_vel_b, motion.joint_vel[frame]])


def push(data: mjx.Data, step, interval, key: jax.Array, velocity) -> mjx.Data:
    """Random base velocity kick every ``interval`` steps."""
    limit = jnp.array(velocity)
    kick = jax.random.uniform(key, (6,), minval=-limit, maxval=limit)
    apply = jnp.mod(step + 1, interval) == 0
    return data.replace(qvel=data.qvel.at[:6].add(jnp.where(apply, kick, 0.0)))


def soft_joint_limits(m: mujoco.MjModel, factor: float) -> tuple[jax.Array, jax.Array]:
    lowers, uppers = m.jnt_range[1:].T
    center, half = (lowers + uppers) / 2, (uppers - lowers) / 2
    return jnp.array(center - half * factor), jnp.array(center + half * factor)


def body_vel_w(data: mjx.Data, body_ids, body_rootid) -> tuple[jax.Array, jax.Array]:
    """(lin, ang) world velocity of bodies at their origins."""
    cvel = data.cvel[body_ids]  # [ang, lin] about the subtree COM
    com = data.subtree_com[body_rootid[body_ids]]
    lin = cvel[:, 3:] - jnp.cross(cvel[:, :3], com - data.xpos[body_ids])
    return lin, cvel[:, :3]


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------


@struct.dataclass
class TrackingState:
    data: mjx.Data
    start_frame: jax.Array
    step: jax.Array
    last_act: jax.Array
    action_delay: jax.Array
    push_interval_steps: jax.Array
    dr: DomainRandomization
    sampler_failure_ema: jax.Array  # start-frame statistics, kept across resets


class TrackingEnv(Environment):
    """The tracking task. Subclasses add to it through the ``_init_extra``,
    ``_step_extra``, ``_extra_obs``, ``_reward_terms``, ``_failures``, and
    ``_metrics`` hooks, which receive spare random keys from reset and step."""

    def __init__(self, cfg: TrackingConfig):
        self.cfg = cfg
        m = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
        m.opt.timestep = cfg.sim_dt
        m.opt.iterations = cfg.solver_iterations
        m.opt.ls_iterations = cfg.solver_ls_iterations
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl="warp")
        # Data buffers are allocated once and only their state fields are
        # overwritten on reset (allocating inside the traced reset leaks memory)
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

        # The motion excludes the world body, so motion body j is model body j + 1
        self._body_ids = np.array([m.body(n).id for n in g1.TRACKED_BODY_NAMES])
        self._anchor_idx = g1.TRACKED_BODY_NAMES.index(g1.ANCHOR_BODY)
        self._anchor_id = m.body(g1.ANCHOR_BODY).id
        self._root_id = m.body(g1.ROOT_BODY).id
        self._body_rootid = jnp.array(m.body_rootid)
        self._linvel_adr = int(m.sensor(g1.LOCAL_LINVEL_SENSOR).adr[0])
        self._gyro_adr = int(m.sensor(g1.GYRO_SENSOR).adr[0])

        self._motion = MotionLoader(cfg.motion_file, self._body_ids - 1)
        self._num_frames = self._motion.time_step_total
        self._sampler = AdaptiveSampler(
            num_frames=self._num_frames,
            num_bins=self._num_frames // round(1 / cfg.ctrl_dt) + 1,
            kernel_size=cfg.adaptive_kernel_size,
            kernel_decay=cfg.adaptive_kernel_decay,
            uniform_ratio=cfg.adaptive_uniform_ratio,
            ema_alpha=cfg.adaptive_ema_alpha,
            pool_axis=cfg.adaptive_pool_axis,
        )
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

    def _frame(self, state: TrackingState) -> jax.Array:
        return jnp.minimum(state.start_frame + state.step, self._num_frames - 1)

    # ------------------------------------------------------------------
    # Reset and step
    # ------------------------------------------------------------------

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, TrackingState]:
        return self._reset(key, self._sampler.init())

    def reset_from(self, key: jax.Array, state: TrackingState, ctx=None):
        # Carry the start-frame failure statistics into the next episode
        return self._reset(key, state.sampler_failure_ema)

    def _reset(self, key: jax.Array, failure_ema: jax.Array):
        cfg = self.cfg
        keys = jax.random.split(key, 9)
        frame_key, rsi_key, push_key, dr_key, delay_key = keys[:5]

        dr = self._randomizer.sample(dr_key)
        model = self._randomizer.randomize_model(self._mjx_model, dr)
        frame = self._sampler.sample(failure_ema, frame_key)
        qpos, qvel = reference_state(
            self._motion, frame, rsi_key, cfg, self._soft_lowers, self._soft_uppers
        )
        data = self._data_template.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        data = mjx.forward(model, data)

        push_interval = jax.random.uniform(
            push_key,
            minval=cfg.push_interval_range[0],
            maxval=cfg.push_interval_range[1],
        )
        low, high = cfg.action_delay_substeps
        state = TrackingState(
            data=data,
            start_frame=frame,
            step=jnp.array(0, dtype=jnp.int32),
            last_act=jnp.zeros(self._nu),
            action_delay=jax.random.randint(delay_key, (), low, high + 1),
            push_interval_steps=jnp.round(push_interval / cfg.ctrl_dt).astype(
                jnp.int32
            ),
            dr=dr,
            sampler_failure_ema=failure_ema,
        )
        state = self._init_extra(state, keys[5:8])
        return self._get_obs(state, frame, keys[8]), state

    def step(self, key: jax.Array, state: TrackingState, action: jax.Array, ctx=None):
        push_key, obs_key, term_key, *extra_keys = jax.random.split(key, 5)
        model = self._randomizer.randomize_model(self._mjx_model, state.dr)
        data = push(
            state.data,
            state.step,
            state.push_interval_steps,
            push_key,
            self.cfg.push_velocity,
        )
        data = self._sim_step(model, data, state, action)
        next_state = state.replace(data=data, step=state.step + 1, last_act=action)
        next_state = self._step_extra(next_state, jnp.stack(extra_keys))
        frame = self._frame(next_state)

        reasons = self._failures(next_state, frame, term_key)
        terminated = jnp.any(jnp.stack(list(reasons.values())))
        terms = self._reward_terms(next_state, state.last_act, frame)
        # mjlab scales rewards by dt; the clip guards against a diverged sim
        reward = jnp.nan_to_num(sum(terms.values()) * self.cfg.ctrl_dt)
        reward = jnp.clip(reward, -self.cfg.reward_clip, self.cfg.reward_clip)
        truncated = (next_state.step >= self.cfg.episode_length) | (
            frame >= self._num_frames - 1
        )
        next_state = next_state.replace(
            sampler_failure_ema=self._sampler.update(
                state.sampler_failure_ema, frame, terminated
            )
        )

        info = {f"reward/{k}": v for k, v in terms.items()}
        info |= {f"termination/{k}": v.astype(jnp.float32) for k, v in reasons.items()}
        info |= self._metrics(next_state, frame)
        obs = self._get_obs(next_state, frame, obs_key)
        return obs, next_state, reward, terminated, truncated, info

    def _sim_step(self, model, data, state: TrackingState, action) -> mjx.Data:
        def substep(d, i):
            delayed = jnp.where(i < state.action_delay, state.last_act, action)
            ctrl = (
                self._default_pose
                + delayed * self._action_scale
                - state.dr.encoder_bias
            )
            return mjx.step(model, d.replace(ctrl=ctrl)), None

        data, _ = jax.lax.scan(substep, data, jnp.arange(self._n_substeps))
        return mjx.forward(model, data)  # refresh xpos, sensors, ... for the obs

    # ------------------------------------------------------------------
    # Extension hooks (no-ops for the nominal task)
    # ------------------------------------------------------------------

    def _init_extra(self, state: TrackingState, keys: jax.Array) -> TrackingState:
        """Extend the state at reset (3 keys)."""
        return state

    def _step_extra(self, state: TrackingState, keys: jax.Array) -> TrackingState:
        """Update the extension after the physics step (2 keys)."""
        return state

    def _extra_obs(self, state: TrackingState, frame) -> tuple[jax.Array, jax.Array]:
        """(actor, critic) blocks appended to the observations."""
        return jnp.zeros(0), jnp.zeros(0)

    # ------------------------------------------------------------------
    # Observation, reward, termination, metrics
    # ------------------------------------------------------------------

    def _get_obs(self, state: TrackingState, frame, key) -> Observation:
        cfg, data = self.cfg, state.data
        anchor_pos, anchor_quat = (
            data.xpos[self._anchor_id],
            data.xquat[self._anchor_id],
        )
        ang_vel = data.sensordata[self._gyro_adr : self._gyro_adr + 3]
        lin_vel = data.sensordata[self._linvel_adr : self._linvel_adr + 3]
        joint_pos = data.qpos[7:] - self._default_pose
        joint_vel = data.qvel[6:]
        anchor_ori = anchor_orientation_6d(self._motion, frame, anchor_quat)
        actor_extra, critic_extra = self._extra_obs(state, frame)

        def noisy(x, scale, k):
            return x + jax.random.uniform(k, x.shape, minval=-scale, maxval=scale)

        k = jax.random.split(key, 4)
        actor = actor_observation(
            self._motion,
            frame,
            noisy(anchor_ori, cfg.noise_anchor_ori, k[0]),
            noisy(ang_vel, cfg.noise_base_ang_vel, k[1]),
            # The actor reads biased encoders; the critic the true joint positions
            noisy(joint_pos + state.dr.encoder_bias, cfg.noise_joint_pos, k[2]),
            noisy(joint_vel, cfg.noise_joint_vel, k[3]),
            state.last_act,
            actor_extra,
        )

        # Privileged critic: clean terms, the anchor position error, base linear
        # velocity, and the tracked-body poses in the anchor frame
        body_pos_w, body_quat_w = data.xpos[self._body_ids], data.xquat[self._body_ids]
        anchor_pos_b, _ = mu.subtract_frame_transforms(
            anchor_pos,
            anchor_quat,
            self._motion.body_pos_w[frame, self._anchor_idx],
            self._motion.body_quat_w[frame, self._anchor_idx],
        )
        body_pos_b, body_quat_b = mu.subtract_frame_transforms(
            jnp.broadcast_to(anchor_pos, body_pos_w.shape),
            jnp.broadcast_to(anchor_quat, body_quat_w.shape),
            body_pos_w,
            body_quat_w,
        )
        critic = jnp.concatenate(
            [
                self._motion.joint_pos[frame],
                self._motion.joint_vel[frame],
                anchor_pos_b,
                anchor_ori,
                body_pos_b.reshape(-1),
                mu.matrix_from_quat(body_quat_b)[..., :2].reshape(-1),
                lin_vel,
                ang_vel,
                joint_pos,
                joint_vel,
                state.last_act,
                critic_extra,
            ]
        )

        def clean(x):
            return jnp.clip(jnp.nan_to_num(x), -cfg.obs_clip, cfg.obs_clip).astype(
                jnp.float32
            )

        return Observation(actor=clean(actor), critic=clean(critic))

    def _reward_terms(self, state: TrackingState, last_act, frame) -> dict:
        """Weighted reward terms (summed, then scaled by ctrl_dt)."""
        cfg, data, motion = self.cfg, state.data, self._motion
        action = state.last_act
        anchor_pos, anchor_quat = (
            data.xpos[self._anchor_id],
            data.xquat[self._anchor_id],
        )
        ref_anchor_pos = motion.body_pos_w[frame, self._anchor_idx]
        ref_anchor_quat = motion.body_quat_w[frame, self._anchor_idx]
        body_pos, body_quat = data.xpos[self._body_ids], data.xquat[self._body_ids]
        target_pos, target_quat = anchored_body_poses(
            motion, frame, frame, anchor_pos, anchor_quat
        )
        lin_vel, ang_vel = body_vel_w(data, self._body_ids, self._body_rootid)

        def kernel(error, std):
            return jnp.exp(-error / std**2)

        qpos = data.qpos[7:]
        joint_limit = jnp.sum(
            jnp.clip(self._soft_lowers - qpos, min=0.0)
            + jnp.clip(qpos - self._soft_uppers, min=0.0)
        )
        return {
            "root_pos": cfg.w_root_pos
            * kernel(
                jnp.sum(jnp.square(ref_anchor_pos - anchor_pos)), cfg.std_root_pos
            ),
            "root_ori": cfg.w_root_ori
            * kernel(
                mu.quat_error_magnitude(ref_anchor_quat, anchor_quat) ** 2,
                cfg.std_root_ori,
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
            * kernel(
                jnp.mean(
                    jnp.sum(jnp.square(motion.body_lin_vel_w[frame] - lin_vel), -1)
                ),
                cfg.std_body_lin_vel,
            ),
            "body_ang_vel": cfg.w_body_ang_vel
            * kernel(
                jnp.mean(
                    jnp.sum(jnp.square(motion.body_ang_vel_w[frame] - ang_vel), -1)
                ),
                cfg.std_body_ang_vel,
            ),
            "action_rate": cfg.w_action_rate * jnp.sum(jnp.square(action - last_act)),
            "joint_limit": cfg.w_joint_limit * joint_limit,
        }

    def _failures(self, state: TrackingState, frame, key) -> dict[str, jax.Array]:
        """Termination reasons."""
        data = state.data
        reasons = tracking_failures(
            self.cfg,
            self._motion,
            frame,
            data.xpos[self._body_ids],
            data.xquat[self._body_ids],
        )
        reasons["nan"] = jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()
        return reasons

    def _metrics(self, state: TrackingState, frame) -> dict[str, Any]:
        data = state.data
        errors = tracking_errors(
            self._motion, frame, data.xpos[self._body_ids], data.xquat[self._body_ids]
        )
        probs = self._sampler.probabilities(state.sampler_failure_ema)
        return {f"tracking/{k}": v for k, v in errors.items()} | {
            # Start-frame concentration: max bin probability x num_bins (1 = uniform)
            "sampler/max_prob_ratio": probs.max() * self._sampler.num_bins,
        }
