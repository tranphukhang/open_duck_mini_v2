from pathlib import Path

import mujoco

from .bam_actuator import HomeBamActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from ..actuator_cfg import ANKLE_JOINT_NAMES, KP_FW_MAIN, KP_FW_ANKLE


# ============================================================
# 1. ROBOT MODEL
# ============================================================

ROBOT_XML = (
    Path(__file__).resolve().parents[2]
    / "xmls"
    / "open_duck_mini_v6.xml"
)

assert ROBOT_XML.exists(), f"Robot MJCF not found: {ROBOT_XML}"

ROBOT_NAME = "robot"
BASE_BODY_NAME = "base_link"


# ============================================================
# 2. JOINT, FOOT AND SENSOR NAMES
# ============================================================

JOINT_NAMES = (
    "L_hip_yaw",
    "L_hip_roll",
    "L_hip_pitch",
    "L_knee",
    "L_ankle",

    "R_hip_yaw",
    "R_hip_roll",
    "R_hip_pitch",
    "R_knee",
    "R_ankle",
)

MAIN_JOINT_NAMES = tuple(name for name in JOINT_NAMES if name not in ANKLE_JOINT_NAMES)

FOOT_GEOM_NAMES = (
    "left_foot_collision",
    "right_foot_collision",
)

FOOT_SITE_NAMES = (
    "L6_IK",
    "R6_IK",
)

COM_POS_SENSOR_NAME = "robot_com_pos"
COM_VEL_SENSOR_NAME = "robot_com_vel"


# ============================================================
# 3. ROBOT SPECIFICATION
# ============================================================

def get_spec() -> mujoco.MjSpec:
    """Load robot MJCF and add whole-robot CoM sensors."""

    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))

    # Whole-robot center of mass position.
    spec.add_sensor(
        name=COM_POS_SENSOR_NAME,
        type=mujoco.mjtSensor.mjSENS_SUBTREECOM,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=BASE_BODY_NAME,
    )

    # Whole-robot center of mass velocity.
    spec.add_sensor(
        name=COM_VEL_SENSOR_NAME,
        type=mujoco.mjtSensor.mjSENS_SUBTREELINVEL,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=BASE_BODY_NAME,
    )

    return spec


# ============================================================
# 4. BAM ACTUATOR CONFIGURATION
# ============================================================

BAM_MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL_NAME = "m5"

# Symmetric motor torque limit [Nm].
# Same as the Model-based V6 CPU simulation.
BAM_TORQUE_LIMIT = 3.324549

# Fixed command delay:
# 10 physics steps x 0.0005 s = 0.005 s.
COMMAND_DELAY_STEPS = 10

ROBOT_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        HomeBamActuatorCfg(
            motor_name=BAM_MOTOR_NAME,
            model=BAM_MODEL_NAME,
            target_names_expr=MAIN_JOINT_NAMES,
            kp_fw=KP_FW_MAIN,
            torque_limit=BAM_TORQUE_LIMIT,
            delay_min_lag=COMMAND_DELAY_STEPS,
            delay_max_lag=COMMAND_DELAY_STEPS,
        ),
        HomeBamActuatorCfg(
            motor_name=BAM_MOTOR_NAME,
            model=BAM_MODEL_NAME,
            target_names_expr=ANKLE_JOINT_NAMES,
            kp_fw=KP_FW_ANKLE,
            torque_limit=BAM_TORQUE_LIMIT,
            delay_min_lag=COMMAND_DELAY_STEPS,
            delay_max_lag=COMMAND_DELAY_STEPS,
        ),
    ),
)


# ============================================================
# 5. INITIAL STATE
# ============================================================

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.275),
    rot=(1.0, 0.0, 0.0, 0.0),

    lin_vel=(0.0, 0.0, 0.0),
    ang_vel=(0.0, 0.0, 0.0),

    joint_pos={
        "L_hip_yaw":    0.0,
        "L_hip_roll":  -0.174532925,
        "L_hip_pitch":  0.349065850,
        "L_knee":      -0.698131701,
        "L_ankle":      0.349065850,

        "R_hip_yaw":    0.0,
        "R_hip_roll":   0.174532925,
        "R_hip_pitch": -0.349065850,
        "R_knee":       0.698131701,
        "R_ankle":     -0.349065850,
    },

    joint_vel={".*": 0.0},
)


# ============================================================
# 6. MJLAB ROBOT CONFIGURATION
# ============================================================

def get_robot_cfg() -> EntityCfg:
    """Return the Open Duck Mini V6 configuration with grouped BAM M5."""

    return EntityCfg(
        spec_fn=get_spec,
        articulation=ROBOT_ARTICULATION,
        init_state=HOME_KEYFRAME,
    )
