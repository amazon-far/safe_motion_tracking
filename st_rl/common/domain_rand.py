"""Domain randomization (mjlab base_com / foot_friction / encoder_bias events)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from mujoco import mjx


@struct.dataclass
class DomainRandomization:
    """A single environment's sampled domain-randomization parameters."""

    com_offset: jax.Array  # (3,) torso COM offset.
    foot_friction: jax.Array  # () tangential friction shared by the foot geoms.
    encoder_bias: jax.Array  # (nu,) per-joint encoder bias.


@dataclass(frozen=True)
class DomainRandomizer:
    """Samples and applies the G1 domain-randomization terms (mjlab parity)."""

    nu: int  # number of actuated joints.
    torso_body_id: int  # body whose COM is offset.
    foot_geom_ids: tuple[int, ...]  # geoms whose friction is randomized.

    enable: bool = True

    # base_com: additive COM offset on the torso body, as per-axis half-widths
    # (x, y, z) in metres (mjlab base_com ranges {0: ±0.025, 1: ±0.05, 2: ±0.05}).
    com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)

    # foot_friction: absolute tangential friction, shared across the foot geoms
    # (mjlab foot_friction ranges (0.3, 1.2), shared_random=True).
    foot_friction_range: tuple[float, float] = (0.3, 1.2)

    # encoder_bias: additive per-joint position-encoder bias, in radians
    # (mjlab encoder_bias bias_range (-0.01, 0.01)).
    encoder_bias_range: tuple[float, float] = (-0.01, 0.01)

    def sample(self, key: jax.Array) -> DomainRandomization:
        """Sample one environment's domain-randomization parameters.

        When ``enable`` is ``False`` this returns an all-zero sample, which
        leaves the observations untouched (``randomize_model`` skips the model
        rewrite entirely).
        """
        if not self.enable:
            return DomainRandomization(
                com_offset=jnp.zeros(3),
                foot_friction=jnp.zeros(()),
                encoder_bias=jnp.zeros(self.nu),
            )

        com_key, friction_key, bias_key = jax.random.split(key, 3)
        com_half = jnp.array(self.com_offset_half)
        com_offset = jax.random.uniform(
            com_key, (3,), minval=-com_half, maxval=com_half
        )
        foot_friction = jax.random.uniform(
            friction_key,
            (),
            minval=self.foot_friction_range[0],
            maxval=self.foot_friction_range[1],
        )
        encoder_bias = jax.random.uniform(
            bias_key,
            (self.nu,),
            minval=self.encoder_bias_range[0],
            maxval=self.encoder_bias_range[1],
        )
        return DomainRandomization(
            com_offset=com_offset,
            foot_friction=foot_friction,
            encoder_bias=encoder_bias,
        )

    def randomize_model(self, model: mjx.Model, dr: DomainRandomization) -> mjx.Model:
        """Return a copy of ``model`` with the model-level DR terms applied.

        Adds ``dr.com_offset`` to the torso body's center-of-mass (``body_ipos``)
        and sets the foot geoms' tangential friction (``geom_friction[:, 0]``) to
        the shared sampled value. Only these two leaves are replaced, so under
        ``VecEnv``'s vmap they become batched while the rest of the model stays
        shared (broadcast) across environments.

        When ``enable`` is ``False`` the base model is returned untouched (the
        sampled parameters are all zero, which is *not* an identity for the
        absolute friction term, so the rewrite is skipped entirely).
        """
        if not self.enable:
            return model
        foot_geom_ids = jnp.array(self.foot_geom_ids)
        body_ipos = model.body_ipos.at[self.torso_body_id].add(dr.com_offset)
        geom_friction = model.geom_friction.at[foot_geom_ids, 0].set(dr.foot_friction)
        return model.tree_replace(
            {"body_ipos": body_ipos, "geom_friction": geom_friction}
        )
