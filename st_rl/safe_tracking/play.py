"""Watch a policy in MuJoCo (CPU, 1 kHz physics), optionally in a static scene

    python -m st_rl.safe_tracking.play --motion-file motion.npz \\
        --checkpoint logs/motion/termination/model_70000.pkl --scene box
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("JAX_ENABLE_X64", "True")

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from st_rl.safe_tracking import scenes
from st_rl.safe_tracking.evaluate import CTRL_DT, CpuSim, load_actor

WALL_HEIGHT = 2.0  # m, drawn height of cylinders and box walls


def scene_geoms(kind: str, scene: scenes.Scene) -> list[tuple]:
    """(type, size, pos, rgba) for each scene primitive."""
    red = (0.9, 0.15, 0.1, 0.6)
    if kind == "spheres":
        return [
            (mujoco.mjtGeom.mjGEOM_SPHERE, (r, 0, 0), c, red)
            for c, r in zip(np.asarray(scene.centers), np.asarray(scene.radii))
        ]
    if kind == "cylinders":
        h = WALL_HEIGHT / 2
        return [
            (mujoco.mjtGeom.mjGEOM_CYLINDER, (r, h, 0), (c[0], c[1], h), red)
            for c, r in zip(np.asarray(scene.centers), np.asarray(scene.radii))
        ]
    if kind == "box":
        xmin, xmax, ymin, ymax = np.asarray(scene.box)
        cx, cy, h, t = (xmin + xmax) / 2, (ymin + ymax) / 2, WALL_HEIGHT / 2, 0.01
        half_x, half_y = (xmax - xmin) / 2, (ymax - ymin) / 2
        wall = (0.9, 0.15, 0.1, 0.25)
        box = mujoco.mjtGeom.mjGEOM_BOX
        return [
            (box, (t, half_y, h), (xmin, cy, h), wall),
            (box, (t, half_y, h), (xmax, cy, h), wall),
            (box, (half_x, t, h), (cx, ymin, h), wall),
            (box, (half_x, t, h), (cx, ymax, h), wall),
        ]
    return []


def add_geom(viewer, geom_type, size, pos, rgba) -> None:
    scn = viewer.user_scn
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        type=geom_type,
        size=np.asarray(size, np.float64),
        pos=np.asarray(pos, np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, np.float32),
    )
    scn.ngeom += 1


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scene", choices=scenes.SCENES, default="none")
    parser.add_argument("--difficulty", choices=scenes.DIFFICULTIES, default="medium")
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sim = CpuSim(args.motion_file)
    control = load_actor(args.checkpoint, sim, args.scene)
    start = round(args.start_time / CTRL_DT)
    scene = scenes.generate(
        args.scene, args.difficulty, args.seed, sim.motion.body_pos_w[start, 0, :2]
    )
    static_geoms = scene_geoms(args.scene, scene)

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:

        def show(frame: int) -> bool:
            viewer.user_scn.ngeom = 0
            for geom in static_geoms:
                add_geom(viewer, *geom)
            for center, radius in zip(
                sim.sphere_centers(), np.asarray(sim.spheres.radii)
            ):
                add_geom(
                    viewer,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    (radius, 0, 0),
                    center,
                    (0.2, 0.4, 1.0, 0.25),
                )
            viewer.sync()
            time.sleep(max(0.0, CTRL_DT - (time.time() - show.last)))
            show.last = time.time()
            return viewer.is_running()

        show.last = time.time()
        while viewer.is_running():
            steps = sim.run_episode(
                control, scene, start, sim.num_frames - 1 - start, show
            )
            alive = steps["alive"] > 0.5
            ended = "terminated" if steps["terminated"][alive].any() else "finished"
            print(f"Episode {ended} after {alive.sum() * CTRL_DT:.1f} s, resetting")


if __name__ == "__main__":
    main()
