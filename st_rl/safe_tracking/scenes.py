"""Static evaluation scenes and their safety observation

- ``spheres``: floating spheres, the training distribution's geometry
- ``cylinders``: infinitely tall cylinders (planar keep-out)
- ``box``: a keep-in workspace bounded by four planes
- ``none``: an empty scene, for clean tracking performance

Spheres and cylinders are scattered over a 50 m square around the start with an
obstacle-free disk at the robot; the difficulty sets their density, or the box
size.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from st_rl.common import math_utils as mu
from st_rl.safe_tracking import proximity

SCENES = ("none", "spheres", "cylinders", "box")
DIFFICULTIES = ("easy", "medium", "hard")

WORKSPACE_SIZE = 50.0  # m, square side
DENSITY = {"easy": 0.05, "medium": 0.10, "hard": 0.20}  # obstacles per m^2
BOX_HALF_EXTENT = {"easy": 4.0, "medium": 2.5, "hard": 1.25}  # m
SPHERE_HEIGHT = 1.6  # spheres lie in [0, 1.6] m
SPHERE_RADII = (0.15, 0.4)
CYLINDER_RADII = (0.16, 0.28)
ORIGIN_CLEARANCE = 0.8  # m, obstacle-free radius around the start


class Scene(NamedTuple):
    centers: jax.Array  # (N, 3) sphere / cylinder centers
    radii: jax.Array  # (N,)
    box: jax.Array  # (4,) [xmin, xmax, ymin, ymax]


def generate(kind: str, difficulty: str, seed: int, origin) -> Scene:
    """A random scene around ``origin`` (x, y)."""
    origin = np.asarray(origin, dtype=np.float64)
    centers, radii = np.zeros((0, 3)), np.zeros(0)
    box = np.zeros(4)
    if kind == "box":
        half = BOX_HALF_EXTENT[difficulty]
        box = np.array(
            [origin[0] - half, origin[0] + half, origin[1] - half, origin[1] + half]
        )
    elif kind in ("spheres", "cylinders"):
        rng = np.random.default_rng(seed)
        count = round(WORKSPACE_SIZE**2 * DENSITY[difficulty])
        radii = rng.uniform(
            *(SPHERE_RADII if kind == "spheres" else CYLINDER_RADII), size=count
        )
        xy = _sample_xy(rng, radii, origin)
        if kind == "spheres":
            z = rng.uniform(radii, SPHERE_HEIGHT - radii)
        else:
            z = np.zeros(count)
        centers = np.column_stack((xy, z))
    elif kind != "none":
        raise ValueError(f"Unknown scene {kind!r}")
    return Scene(
        jnp.asarray(centers, jnp.float32),
        jnp.asarray(radii, jnp.float32),
        jnp.asarray(box, jnp.float32),
    )


def _sample_xy(
    rng: np.random.Generator, radii: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    """Uniform in the workspace, rejecting obstacles within ORIGIN_CLEARANCE of the start."""
    half = WORKSPACE_SIZE / 2
    xy = np.empty((len(radii), 2))
    pending = np.arange(len(radii))
    while pending.size:
        r = radii[pending][:, None]
        candidates = rng.uniform(origin - half + r, origin + half - r)
        clear = (
            np.linalg.norm(candidates - origin, axis=1) - r[:, 0] >= ORIGIN_CLEARANCE
        )
        xy[pending[clear]] = candidates[clear]
        pending = pending[~clear]
    return xy


def clearances(kind: str, scene: Scene, pos: jax.Array, radii: jax.Array) -> jax.Array:
    """Signed clearance from each sphere (S, 3) to each scene primitive, (S, P)."""
    if kind == "spheres":
        delta = pos[:, None, :] - scene.centers[None]
        distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1e-12)
        return distance - radii[:, None] - scene.radii[None]
    if kind == "cylinders":
        delta = pos[:, None, :2] - scene.centers[None, :, :2]
        distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1e-12)
        return distance - radii[:, None] - scene.radii[None]
    if kind == "box":
        xmin, xmax, ymin, ymax = scene.box
        x, y = pos[:, 0], pos[:, 1]
        return (
            jnp.stack([x - xmin, xmax - x, y - ymin, ymax - y], axis=-1)
            - radii[:, None]
        )
    raise ValueError(f"Scene {kind!r} has no primitives")


def encode(
    kind: str,
    scene: Scene,
    sphere_pos_w: jax.Array,
    sphere_vel_w: jax.Array,
    sphere_radii: jax.Array,
    root_quat_w: jax.Array,
    future_pos_w: jax.Array,
    alpha: float,
    softmin_k: float,
) -> jax.Array:
    """The policy's safety observation for a static scene (world-frame inputs).

    Same layout as proximity.encode_spheres; gradients are rotated into the
    pelvis frame. A static scene makes ``p_dot = grad_p . v``.
    """

    def p_of(x, r):
        c = proximity.softmin(clearances(kind, scene, x[None], r[None])[0], softmin_k)
        return proximity.proximity_from_clearance(c, alpha)

    p, grad_w = jax.vmap(jax.value_and_grad(p_of))(sphere_pos_w, sphere_radii)
    p_dot = jnp.sum(grad_w * sphere_vel_w, axis=-1)
    grad_b = mu.quat_apply_inverse(root_quat_w, grad_w)
    future_p = jax.vmap(jax.vmap(p_of), in_axes=(0, None))(future_pos_w, sphere_radii)
    return proximity.assemble(p, p_dot, grad_b, future_p)
