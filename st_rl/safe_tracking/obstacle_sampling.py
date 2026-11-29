"""Virtual obstacle sampling for safety training

Obstacles are spheres placed where the robot will be in a few seconds if it
roughly tracks the reference from where it is now. Each one stays fixed in the
world for its lifetime, then its slot respawns. Some spawns are pushed off the
path as harmless distractors, and some episodes are obstacle-free.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp


def _yaw(quat: jax.Array) -> jax.Array:
    w, x, y, z = quat
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(yaw: jax.Array, v: jax.Array) -> jax.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class ObstacleState(NamedTuple):
    """Per-environment obstacle slots (world frame)."""

    pos: jax.Array  # (num_active, 3) sphere centers
    radius: jax.Array  # (num_active,)
    expire_step: jax.Array  # (num_active,) episode step at which the slot respawns
    active: jax.Array  # (num_active,) bool, False until first spawned
    enabled: jax.Array  # () bool, False for obstacle-free episodes

    @property
    def mask(self) -> jax.Array:
        """Slots that hold a real obstacle."""
        return self.active & self.enabled


@dataclass(frozen=True)
class ObstacleSampler:
    num_frames: int  # frames in the reference motion
    num_active: int = 3  # obstacle slots alive at any time
    lookahead_range: tuple[int, int] = (75, 150)  # steps ahead of the robot
    lifetime_range: tuple[int, int] = (150, 250)  # steps until the slot respawns
    pos_std: float = 0.25  # xyz spread (m) around the nominal spawn point
    radius_range: tuple[float, float] = (0.10, 0.35)
    distractor_ratio: float = 0.2  # fraction of spawns pushed off the path
    distractor_offset_range: tuple[float, float] = (0.8, 1.5)  # lateral offset (m)
    empty_scene_ratio: float = 0.1  # fraction of obstacle-free episodes
    num_retries: int = 8  # candidates per spawn; the first clear one is kept
    clearance_margin: float = 0.05  # min gap (m) from every robot sphere at spawn

    def init(self, key: jax.Array) -> ObstacleState:
        """Empty slots; they are filled by the first update()."""
        return ObstacleState(
            pos=jnp.zeros((self.num_active, 3)),
            radius=jnp.zeros(self.num_active),
            expire_step=jnp.zeros(self.num_active, dtype=jnp.int32),
            active=jnp.zeros(self.num_active, dtype=bool),
            enabled=jax.random.bernoulli(key, 1.0 - self.empty_scene_ratio),
        )

    def update(
        self,
        state: ObstacleState,
        key: jax.Array,
        step: jax.Array,
        frame: jax.Array,
        robot_pos: jax.Array,
        robot_quat: jax.Array,
        ref_pos: jax.Array,
        ref_quat: jax.Array,
        robot_spheres: jax.Array,
        robot_sphere_radii: jax.Array,
    ) -> ObstacleState:
        """Respawn expired slots; call once per env step.

        ``step`` is the episode step and ``frame`` the current motion frame.
        ``ref_pos`` / ``ref_quat`` are the reference root trajectory over the
        whole motion. A slot respawns only once a candidate clears the robot's
        current spheres; otherwise it is retried next step.
        """
        expired = state.enabled & (step >= state.expire_step)
        keys = jax.random.split(key, self.num_active)
        new_pos, new_radius, new_expire, found = jax.vmap(
            lambda k: self._spawn(
                k,
                step,
                frame,
                robot_pos,
                robot_quat,
                ref_pos,
                ref_quat,
                robot_spheres,
                robot_sphere_radii,
            )
        )(keys)
        respawn = expired & found
        return ObstacleState(
            pos=jnp.where(respawn[:, None], new_pos, state.pos),
            radius=jnp.where(respawn, new_radius, state.radius),
            expire_step=jnp.where(respawn, new_expire, state.expire_step),
            active=state.active | respawn,
            enabled=state.enabled,
        )

    def _spawn(
        self,
        key,
        step,
        frame,
        robot_pos,
        robot_quat,
        ref_pos,
        ref_quat,
        robot_spheres,
        robot_sphere_radii,
    ):
        """Rejection-sample one obstacle: (pos, radius, expire_step, found)."""
        keys = jax.random.split(key, self.num_retries)
        positions, radii, expire_steps = jax.vmap(
            lambda k: self._candidate(
                k, step, frame, robot_pos, robot_quat, ref_pos, ref_quat
            )
        )(keys)
        gaps = (
            jnp.linalg.norm(positions[:, None, :] - robot_spheres[None, :, :], axis=-1)
            - radii[:, None]
            - robot_sphere_radii[None, :]
        )
        clear = jnp.min(gaps, axis=-1) >= self.clearance_margin
        selected = jnp.argmax(clear).astype(jnp.int32)
        return (
            positions[selected],
            radii[selected],
            expire_steps[selected],
            jnp.any(clear),
        )

    def _candidate(self, key, step, frame, robot_pos, robot_quat, ref_pos, ref_quat):
        """Propose one obstacle: (pos, radius, expire_step)."""
        look_key, noise_key, dist_key, side_key, off_key, rad_key, life_key = (
            jax.random.split(key, 7)
        )
        robot_yaw = _yaw(robot_quat)

        # The reference root displacement over the lookahead, re-anchored onto
        # the robot's current planar pose. Height comes from the reference
        lookahead = jax.random.randint(look_key, (), *self.lookahead_range)
        future_frame = jnp.clip(frame + lookahead, 0, self.num_frames - 1)
        delta_xy = _rotate_xy(
            robot_yaw - _yaw(ref_quat[frame]),
            ref_pos[future_frame, :2] - ref_pos[frame, :2],
        )
        center = jnp.concatenate([robot_pos[:2] + delta_xy, ref_pos[future_frame, 2:3]])

        # Distractors are pushed sideways off the path
        is_distractor = jax.random.bernoulli(dist_key, self.distractor_ratio)
        norm = jnp.linalg.norm(delta_xy)
        heading = jnp.where(
            norm > 1e-3,
            delta_xy / jnp.maximum(norm, 1e-6),
            jnp.array([jnp.cos(robot_yaw), jnp.sin(robot_yaw)]),
        )
        perp = jnp.array([-heading[1], heading[0]])
        side = jnp.where(jax.random.bernoulli(side_key), 1.0, -1.0)
        offset = jax.random.uniform(
            off_key,
            minval=self.distractor_offset_range[0],
            maxval=self.distractor_offset_range[1],
        )
        lateral = jnp.where(is_distractor, side * offset, 0.0) * perp

        pos = center + jax.random.normal(noise_key, (3,)) * self.pos_std
        pos = pos.at[:2].add(lateral)
        radius = jax.random.uniform(
            rad_key, minval=self.radius_range[0], maxval=self.radius_range[1]
        )
        lifetime = jax.random.randint(life_key, (), *self.lifetime_range)
        return pos, radius, step + lifetime
