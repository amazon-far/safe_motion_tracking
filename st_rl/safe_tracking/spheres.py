"""Reduced-order sphere model of the G1

A few proxy spheres (pelvis, torso, knees, feet, elbows, wrists) stand in for
the robot's collision geometry. Each sphere is attached to a tracked body, so its
current center comes from forward kinematics and its future (reference) center
from the motion's body poses.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from st_rl.common import g1
from st_rl.common import math_utils as mu


class SphereModel:
    def __init__(self, mj_model, model_file: str | Path = g1.SPHERE_MODEL_FILE):
        with open(model_file) as f:
            spheres = yaml.safe_load(f)["collision_spheres"]
        tracked = list(g1.TRACKED_BODY_NAMES)
        link_names, centers, radii = [], [], []
        for link, entries in spheres.items():
            if link not in tracked:
                raise ValueError(f"Sphere link {link!r} is not a tracked body")
            for entry in entries:
                link_names.append(link)
                centers.append(entry["center"])
                radii.append(entry["radius"])

        self.link_names = tuple(link_names)
        self.local_centers = jnp.asarray(centers, dtype=jnp.float32)
        self.radii = jnp.asarray(radii, dtype=jnp.float32)
        # MuJoCo body ids (forward kinematics) and indexes into the tracked bodies
        self.body_ids = np.array([mj_model.body(n).id for n in link_names])
        self.tracked_indexes = np.array([tracked.index(n) for n in link_names])

    @property
    def num_spheres(self) -> int:
        return len(self.link_names)

    def centers_from_body_poses(self, pos: jax.Array, quat: jax.Array) -> jax.Array:
        """Centers given each sphere's parent-body pose, (S, 3) and (S, 4)."""
        return pos + mu.quat_apply(quat, self.local_centers)

    def centers_w(self, xpos: jax.Array, xquat: jax.Array) -> jax.Array:
        """World-frame centers from MuJoCo's ``xpos`` / ``xquat`` (all bodies)."""
        return self.centers_from_body_poses(xpos[self.body_ids], xquat[self.body_ids])

    def centers_from_tracked_bodies(self, pos: jax.Array, quat: jax.Array) -> jax.Array:
        """Centers from poses of the tracked-body list, (B, 3) and (B, 4)."""
        idx = self.tracked_indexes
        return self.centers_from_body_poses(pos[idx], quat[idx])
