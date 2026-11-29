"""Safe whole-body motion tracking: the safety stages of the curriculum

The tracking task (st_rl.tracking) plus virtual obstacles and a task-space
proximity encoding of the scene, appended to the actor and critic observations
(zeros in episodes without the safety context):

- ``penalty``: on a fraction of episodes the safety context is active: virtual
  obstacles are observed and violations are penalized.
- ``termination``: additionally, persistent violations stochastically end the
  episode, once the robot has first reached the safe set.

The penalty stage starts from a nominal tracking checkpoint, zero-padded to the
wider observation (see st_rl.safe_tracking.train).
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from mujoco import mjx

from st_rl.common import math_utils as mu
from st_rl.safe_tracking import proximity
from st_rl.safe_tracking.obstacle_sampling import ObstacleSampler, ObstacleState
from st_rl.safe_tracking.spheres import SphereModel
from st_rl.tracking.env import (
    TrackingConfig,
    TrackingEnv,
    TrackingState,
    anchored_body_poses,
)

STAGES = ("penalty", "termination")


@dataclass(frozen=True)
class SafeTrackingConfig(TrackingConfig):
    stage: str = "penalty"

    # Safety context: fraction of episodes in which it is active
    safety_episode_probability: float = 0.5
    # Clearance (m) added to the sphere radii before a sphere counts as safe
    safety_margin: float = 0.02
    # Proximity p(d) decay rate (1/m), and softmin sharpness over obstacles (1/m)
    proximity_alpha: float = 2.0
    proximity_softmin_k: float = 10.0
    # Horizons (s) at which the future proximity along the reference is observed
    proximity_lookahead_times: tuple[float, ...] = (0.5, 1.0)
    # EMA weight on each new finite-differenced sphere / obstacle velocity
    proximity_velocity_ema: float = 0.5
    # Penalty reward = w_safety_violation * sum(relu(-margins))
    w_safety_violation: float = -10.0
    # Termination stage: per-step termination probability is
    # clip(scale * sum(relu(-margins)), 0, 1), after `grace_steps` unsafe steps
    safety_termination_prob_scale: float = 10.0
    safety_termination_grace_steps: int = 5

    # Obstacle perception noise seen by the actor (the critic sees the true
    # scene): a per-episode bias and a per-step noise, as uniform half-widths (m)
    obstacle_obs_pos_bias: float = 0.0
    obstacle_obs_pos_noise: float = 0.0
    obstacle_obs_radius_bias: float = 0.0
    obstacle_obs_radius_noise: float = 0.0

    # Virtual obstacles (see ObstacleSampler). Steps are at ctrl_dt
    obstacle_num_active: int = 3
    obstacle_lookahead_range: tuple[int, int] = (75, 150)
    obstacle_lifetime_range: tuple[int, int] = (150, 250)
    obstacle_pos_std: float = 0.25
    obstacle_radius_range: tuple[float, float] = (0.10, 0.35)
    obstacle_distractor_ratio: float = 0.2
    obstacle_distractor_offset: tuple[float, float] = (0.8, 1.5)
    obstacle_empty_scene_ratio: float = 0.1
    obstacle_sampling_retries: int = 8
    obstacle_clearance_margin: float = 0.05

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {self.stage!r}")


@struct.dataclass
class ProximityState:
    """One control step of history, for finite-differenced velocities.

    Obstacle arrays stack the actor's (perceived) and the critic's (true) scene.
    """

    sphere_pos_b: jax.Array  # (S, 3) pelvis frame
    sphere_vel_b: jax.Array  # (S, 3)
    obstacle_pos_b: jax.Array  # (2, N, 3) [perceived, true]
    obstacle_vel_b: jax.Array  # (2, N, 3)
    obstacle_expire: jax.Array  # (N,) a changed value means the slot respawned


@struct.dataclass
class SafeTrackingState(TrackingState):
    obstacles: ObstacleState
    perceived: ObstacleState  # the obstacles as the actor observes them
    proximity: ProximityState
    obstacle_pos_bias: jax.Array  # (N, 3) per-episode perception bias
    obstacle_radius_bias: jax.Array  # (N,)
    safety_active: jax.Array  # this episode receives the safety context
    safety_armed: jax.Array  # has been safe at some point this episode
    safety_violation_steps: jax.Array  # consecutive unsafe steps once armed


class SafeTrackingEnv(TrackingEnv):
    def __init__(self, cfg: SafeTrackingConfig):
        super().__init__(cfg)
        self._spheres = SphereModel(self._mj_model)
        self._lookahead_steps = np.array(
            [max(1, round(t / cfg.ctrl_dt)) for t in cfg.proximity_lookahead_times]
        )
        self.safety_observation_dim = proximity.observation_dim(
            self._spheres.num_spheres, len(cfg.proximity_lookahead_times)
        )
        self._obstacle_sampler = ObstacleSampler(
            num_frames=self._num_frames,
            num_active=cfg.obstacle_num_active,
            lookahead_range=cfg.obstacle_lookahead_range,
            lifetime_range=cfg.obstacle_lifetime_range,
            pos_std=cfg.obstacle_pos_std,
            radius_range=cfg.obstacle_radius_range,
            distractor_ratio=cfg.obstacle_distractor_ratio,
            distractor_offset_range=cfg.obstacle_distractor_offset,
            empty_scene_ratio=cfg.obstacle_empty_scene_ratio,
            num_retries=cfg.obstacle_sampling_retries,
            clearance_margin=cfg.obstacle_clearance_margin,
        )

    # ------------------------------------------------------------------
    # Tracking hooks
    # ------------------------------------------------------------------

    def _init_extra(self, state: TrackingState, keys) -> SafeTrackingState:
        safety_key, obstacle_key, bias_key = keys
        data, frame = state.data, state.start_frame
        safety_active = jax.random.bernoulli(
            safety_key, self.cfg.safety_episode_probability
        )
        init_key, spawn_key = jax.random.split(obstacle_key)
        obstacles = self._obstacle_sampler.init(init_key)
        obstacles = self._update_obstacles(obstacles, spawn_key, 0, frame, data)
        initialized_safe = safety_active & self._is_safe(data, obstacles)

        # Starting the history at the current state gives zero initial velocities
        bias_key, noise_key = jax.random.split(bias_key)
        pos_bias, radius_bias = self._sample_obstacle_bias(bias_key)
        perceived = self._perceived(obstacles, pos_bias, radius_bias, noise_key)
        sphere_pos_b = self._to_root(data, self._sphere_centers(data))
        obstacle_pos_b = self._obstacle_pos_b(data, obstacles, perceived)
        prox = ProximityState(
            sphere_pos_b=sphere_pos_b,
            sphere_vel_b=jnp.zeros_like(sphere_pos_b),
            obstacle_pos_b=obstacle_pos_b,
            obstacle_vel_b=jnp.zeros_like(obstacle_pos_b),
            obstacle_expire=obstacles.expire_step,
        )
        return SafeTrackingState(
            **{name: getattr(state, name) for name in state.__dataclass_fields__},
            obstacles=obstacles,
            perceived=perceived,
            proximity=prox,
            obstacle_pos_bias=pos_bias,
            obstacle_radius_bias=radius_bias,
            safety_active=safety_active,
            safety_armed=initialized_safe,
            safety_violation_steps=jnp.array(0, dtype=jnp.int32),
        )

    def _step_extra(self, state: SafeTrackingState, keys) -> SafeTrackingState:
        obstacle_key, noise_key = keys
        data = state.data
        obstacles = self._update_obstacles(
            state.obstacles, obstacle_key, state.step, self._frame(state), data
        )
        perceived = self._perceived(
            obstacles, state.obstacle_pos_bias, state.obstacle_radius_bias, noise_key
        )
        prox = self._advance_proximity(state.proximity, data, obstacles, perceived)

        # Termination is armed once the robot has been safe, and allows
        # `grace_steps` consecutive unsafe steps to recover
        safe = self._is_safe(data, obstacles)
        armed = state.safety_active & (state.safety_armed | safe)
        violation_steps = jnp.where(armed & ~safe, state.safety_violation_steps + 1, 0)
        return state.replace(
            obstacles=obstacles,
            perceived=perceived,
            proximity=prox,
            safety_armed=armed,
            safety_violation_steps=violation_steps,
        )

    def _extra_obs(self, state: SafeTrackingState, frame):
        future_b = self._future_spheres_b(state.data, frame)
        return (
            self._safety_observation(state, future_b, state.perceived, 0),
            self._safety_observation(state, future_b, state.obstacles, 1),
        )

    def _reward_terms(self, state: SafeTrackingState, last_act, frame) -> dict:
        violation = self._violation(state.data, state.obstacles)
        penalty = jnp.where(state.safety_active, violation, 0.0)
        return super()._reward_terms(state, last_act, frame) | {
            "safety_violation": self.cfg.w_safety_violation * penalty
        }

    def _failures(self, state: SafeTrackingState, frame, key):
        reasons = super()._failures(state, frame, key)
        if self.cfg.stage == "termination":
            prob = jnp.clip(
                self.cfg.safety_termination_prob_scale
                * self._violation(state.data, state.obstacles),
                0.0,
                1.0,
            )
            eligible = state.safety_armed & (
                state.safety_violation_steps > self.cfg.safety_termination_grace_steps
            )
            reasons["safety"] = eligible & (jax.random.uniform(key) < prob)
        return reasons

    def _metrics(self, state: SafeTrackingState, frame) -> dict[str, Any]:
        obstacles = state.obstacles
        margins = self._margins(state.data, obstacles)
        has_obstacle = jnp.any(obstacles.mask)
        return super()._metrics(state, frame) | {
            "safety/active": state.safety_active.astype(jnp.float32),
            "safety/armed": state.safety_armed.astype(jnp.float32),
            "safety/violation": jnp.any(margins < 0.0).astype(jnp.float32),
            "safety/violation_magnitude": jnp.sum(jax.nn.relu(-margins)),
            "safety/min_margin": jnp.where(has_obstacle, jnp.min(margins), 0.0),
            "obstacle/num_active": jnp.sum(obstacles.mask.astype(jnp.float32)),
        }

    # ------------------------------------------------------------------
    # Obstacles and the safety encoding
    # ------------------------------------------------------------------

    def _to_root(self, data: mjx.Data, points_w: jax.Array) -> jax.Array:
        pos, quat = data.xpos[self._root_id], data.xquat[self._root_id]
        return mu.quat_apply_inverse(quat, points_w - pos)

    def _sphere_centers(self, data: mjx.Data) -> jax.Array:
        return self._spheres.centers_w(data.xpos, data.xquat)

    def _update_obstacles(self, obstacles, key, step, frame, data) -> ObstacleState:
        return self._obstacle_sampler.update(
            obstacles,
            key,
            jnp.asarray(step),
            frame,
            data.qpos[:3],
            data.qpos[3:7],
            self._motion.body_pos_w[:, 0],
            self._motion.body_quat_w[:, 0],
            self._sphere_centers(data),
            self._spheres.radii,
        )

    def _sample_obstacle_bias(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        n, cfg = self.cfg.obstacle_num_active, self.cfg
        pos_key, radius_key = jax.random.split(key)
        pos, rad = cfg.obstacle_obs_pos_bias, cfg.obstacle_obs_radius_bias
        return (
            jax.random.uniform(pos_key, (n, 3), minval=-pos, maxval=pos),
            jax.random.uniform(radius_key, (n,), minval=-rad, maxval=rad),
        )

    def _perceived(self, obstacles, pos_bias, radius_bias, key) -> ObstacleState:
        """The scene as the actor perceives it."""
        cfg, n = self.cfg, self.cfg.obstacle_num_active
        pos_noise, rad_noise = cfg.obstacle_obs_pos_noise, cfg.obstacle_obs_radius_noise
        if not (
            pos_noise
            or rad_noise
            or cfg.obstacle_obs_pos_bias
            or cfg.obstacle_obs_radius_bias
        ):
            return obstacles  # noise-free perception
        pos_key, radius_key = jax.random.split(key)
        pos = obstacles.pos + pos_bias
        pos += jax.random.uniform(pos_key, (n, 3), minval=-pos_noise, maxval=pos_noise)
        radius = obstacles.radius + radius_bias
        radius += jax.random.uniform(
            radius_key, (n,), minval=-rad_noise, maxval=rad_noise
        )
        return obstacles._replace(pos=pos, radius=jnp.maximum(radius, 1e-3))

    def _obstacle_pos_b(self, data, obstacles, perceived) -> jax.Array:
        return jnp.stack(
            [self._to_root(data, perceived.pos), self._to_root(data, obstacles.pos)]
        )

    def _advance_proximity(self, prev: ProximityState, data, obstacles, perceived):
        """Finite-difference pelvis-frame velocities over one control step + EMA.

        Obstacles also move in the pelvis frame as the robot moves, so both are
        differenced. A respawned slot has no history and reports zero velocity.
        """
        a, dt = self.cfg.proximity_velocity_ema, self.cfg.ctrl_dt
        sphere_pos_b = self._to_root(data, self._sphere_centers(data))
        sphere_vel_b = (
            a * (sphere_pos_b - prev.sphere_pos_b) / dt + (1 - a) * prev.sphere_vel_b
        )
        obstacle_pos_b = self._obstacle_pos_b(data, obstacles, perceived)
        obstacle_vel_b = (
            a * (obstacle_pos_b - prev.obstacle_pos_b) / dt
            + (1 - a) * prev.obstacle_vel_b
        )
        kept = (obstacles.expire_step == prev.obstacle_expire)[None, :, None]
        return ProximityState(
            sphere_pos_b=sphere_pos_b,
            sphere_vel_b=sphere_vel_b,
            obstacle_pos_b=obstacle_pos_b,
            obstacle_vel_b=jnp.where(kept, obstacle_vel_b, 0.0),
            obstacle_expire=obstacles.expire_step,
        )

    def _future_spheres_b(self, data: mjx.Data, frame) -> jax.Array:
        """Sphere centers at each lookahead if the robot tracks the reference, (H, S, 3)."""
        anchor_pos, anchor_quat = (
            data.xpos[self._anchor_id],
            data.xquat[self._anchor_id],
        )
        targets = jnp.minimum(frame + self._lookahead_steps, self._num_frames - 1)

        def centers(target):
            pos, quat = anchored_body_poses(
                self._motion, frame, target, anchor_pos, anchor_quat
            )
            return self._to_root(
                data, self._spheres.centers_from_tracked_bodies(pos, quat)
            )

        return jax.vmap(centers)(targets)

    def _safety_observation(
        self, state: SafeTrackingState, future_b, scene: ObstacleState, row: int
    ):
        """Safety encoding; row 0 / ``scene`` is the actor's perceived scene, 1 the true one."""
        prox = state.proximity
        encoding = proximity.encode_spheres(
            prox.sphere_pos_b,
            prox.sphere_vel_b,
            self._spheres.radii,
            future_b,
            prox.obstacle_pos_b[row],
            prox.obstacle_vel_b[row],
            scene.radius,
            state.obstacles.mask,
            self.cfg.proximity_alpha,
            self.cfg.proximity_softmin_k,
        )
        return jnp.where(state.safety_active, encoding, 0.0)

    def _margins(self, data: mjx.Data, obstacles: ObstacleState) -> jax.Array:
        """Sphere-obstacle clearances minus the safety margin, (S, N); inf if absent."""
        centers = self._sphere_centers(data)
        distance = jnp.linalg.norm(centers[:, None] - obstacles.pos[None], axis=-1)
        clearance = distance - self._spheres.radii[:, None] - obstacles.radius[None]
        clearance = jnp.where(obstacles.mask[None], clearance, jnp.inf)
        return clearance - self.cfg.safety_margin

    def _violation(self, data, obstacles) -> jax.Array:
        """Total violation depth, sum(relu(-margins))."""
        return jnp.sum(jax.nn.relu(-self._margins(data, obstacles)))

    def _is_safe(self, data, obstacles) -> jax.Array:
        return jnp.all(self._margins(data, obstacles) >= 0.0)
