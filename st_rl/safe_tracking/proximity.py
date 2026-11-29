"""Task-space proximity encoding of safety

For each sphere of the reduced robot model, the policy observes (in the pelvis
frame)

* ``p``: how unsafe the sphere is now,
* ``p_dot``: how fast it is becoming more or less safe,
* ``grad_p``: which direction is less safe,
* ``p`` at a few lookahead horizons, if the robot tracks the reference from its
  current state,

where ``p`` is the proximity function of the softmin clearance ``d`` to the scene

.. code-block:: text

    p(d) = exp(-alpha * d)   d >= 0     (0 far away, 1 at the boundary)
    p(d) = 1 - alpha * d     d < 0      (linear inside the unsafe set)

``p_dot`` and ``grad_p`` come from autodiff, so they stay consistent with ``p``.
"""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

# Clearance used for absent obstacle slots: exp(-alpha * d) underflows to 0
ABSENT_CLEARANCE = 1.0e3


def softmin(clearances: jax.Array, k: float, axis: int = -1) -> jax.Array:
    """Smooth minimum; underestimates the true min by at most log(n) / k."""
    return -logsumexp(-k * clearances, axis=axis) / k


def proximity_from_clearance(clearance: jax.Array, alpha: float) -> jax.Array:
    return jnp.where(
        clearance >= 0.0, jnp.exp(-alpha * clearance), 1.0 - alpha * clearance
    )


def sphere_clearances(
    sphere_pos: jax.Array,
    sphere_radius: jax.Array,
    obstacle_pos: jax.Array,
    obstacle_radius: jax.Array,
    obstacle_mask: jax.Array,
) -> jax.Array:
    """Signed clearance from one sphere to each obstacle sphere, (N,)."""
    distance = jnp.sqrt(jnp.sum(jnp.square(obstacle_pos - sphere_pos), axis=-1) + 1e-12)
    clearance = distance - obstacle_radius - sphere_radius
    return jnp.where(obstacle_mask, clearance, ABSENT_CLEARANCE)


def assemble(
    p: jax.Array, p_dot: jax.Array, grad_p: jax.Array, future_p: jax.Array
) -> jax.Array:
    """Flatten to the sphere-major layout [p, p_dot, grad_p (3), future_p (H)].

    Shapes: (S,), (S,), (S, 3), (H, S).
    """
    terms = jnp.concatenate([p[:, None], p_dot[:, None], grad_p, future_p.T], axis=-1)
    return terms.reshape(-1).astype(jnp.float32)


def observation_dim(num_spheres: int, num_horizons: int) -> int:
    return num_spheres * (5 + num_horizons)


def encode_spheres(
    sphere_pos: jax.Array,
    sphere_vel: jax.Array,
    sphere_radii: jax.Array,
    future_sphere_pos: jax.Array,
    obstacle_pos: jax.Array,
    obstacle_vel: jax.Array,
    obstacle_radius: jax.Array,
    obstacle_mask: jax.Array,
    alpha: float,
    softmin_k: float,
) -> jax.Array:
    """Safety observation against spherical obstacles, all in one frame.

    Spheres are (S, ...), obstacles (N, ...), ``future_sphere_pos`` (H, S, 3).
    ``p_dot`` is the total derivative, so it includes the obstacles' motion in
    the (moving) pelvis frame.
    """

    def p_of(x, r, o):
        clearances = sphere_clearances(x, r, o, obstacle_radius, obstacle_mask)
        return proximity_from_clearance(softmin(clearances, softmin_k), alpha)

    def metrics(x, v, r):
        p, grad_p = jax.value_and_grad(p_of)(x, r, obstacle_pos)
        _, p_dot = jax.jvp(
            lambda x_, o_: p_of(x_, r, o_), (x, obstacle_pos), (v, obstacle_vel)
        )
        return p, p_dot, grad_p

    p, p_dot, grad_p = jax.vmap(metrics)(sphere_pos, sphere_vel, sphere_radii)
    future_p = jax.vmap(
        jax.vmap(lambda x, r: p_of(x, r, obstacle_pos)), in_axes=(0, None)
    )(future_sphere_pos, sphere_radii)
    return assemble(p, p_dot, grad_p, future_p)
