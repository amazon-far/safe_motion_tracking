"""Unitree G1 model paths and constants."""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "unitree_g1"
SCENE_XML = ASSETS_DIR / "scene_flat.xml"
SPHERE_MODEL_FILE = ASSETS_DIR / "g1_spheres.yml"

# Pelvis IMU sensors.
LOCAL_LINVEL_SENSOR = "imu_lin_vel"
GYRO_SENSOR = "imu_ang_vel"

# Per-joint action scale (mjlab G1_ACTION_SCALE = 0.25 * effort / kp), in
# actuator order.
_HIP_PITCH_YAW = 0.5475464629911068
_HIP_ROLL_KNEE = 0.35066146637882434
_DEFAULT = 0.43857731392336724
_WRIST = 0.07450087032950714
_ARM = (_DEFAULT,) * 5 + (_WRIST,) * 2  # shoulder x3, elbow, wrist roll, pitch, yaw
_LEG = (
    _HIP_PITCH_YAW,
    _HIP_ROLL_KNEE,
    _HIP_PITCH_YAW,
    _HIP_ROLL_KNEE,
    _DEFAULT,
    _DEFAULT,
)
ACTION_SCALE = _LEG + _LEG + (_HIP_PITCH_YAW, _DEFAULT, _DEFAULT) + _ARM + _ARM

# Foot collision geoms whose friction is randomized.
FOOT_GEOM_NAMES = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)

# Body the reference motion is anchored to, and the body whose COM is randomized.
ANCHOR_BODY = "torso_link"
COM_RANDOMIZATION_BODY = "torso_link"

# Floating-base body. Safety observations are expressed in its frame, which is
# observable on hardware without a global state estimate.
ROOT_BODY = "pelvis"

# Bodies tracked by the motion command, in mjlab order.
TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# End effectors checked by the body-position termination.
EE_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
