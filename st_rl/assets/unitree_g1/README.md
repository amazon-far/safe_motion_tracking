# Unitree G1 MuJoCo model

`scene_flat.xml`, `unitree_g1_mjlab.xml`, and the meshes in `assets/` come from the
[mujoco_warp benchmarks](https://github.com/google-deepmind/mujoco_warp/tree/eb35c2d8f56563a60bc09bb24472722706709332/benchmarks/unitree_g1),
which are based on the [mjlab G1 configuration](https://github.com/mujocolab/mjlab/tree/6c0b6bf0dc7c3fd7e17bbfd7950ba909f4e035ba/src/mjlab/asset_zoo/robots/unitree_g1).
The `home` keyframe matches mjlab's `KNEES_BENT_KEYFRAME`.

`g1_spheres.yml` is the reduced-order sphere model used by the safety observation.
