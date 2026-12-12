import math

from bam.mjlab import bam_init

from mjlab.envs import ManagerBasedRlEnvCfg, mdp

from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg

from mjlab.scene import SceneCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.sim import MujocoCfg, SimulationCfg

from .terrain_cfg import (
    GROUND_FRICTION,
    get_terrain_cfg,
    reset_robot_on_terrain,
    out_of_terrain_patch,
)

from .robot_cfg import (
    ROBOT_NAME,
    JOINT_NAMES,
    FOOT_GEOM_NAMES,
    FOOT_SITE_NAMES,
    get_robot_cfg,
)

from .adaptive_action import (
    AdaptiveActionCfg,
    ACTION_DIM,
    CP_GAIN_NOMINAL,
    CP_GAIN_MIN,
    CP_GAIN_MAX,
    SWING_HEIGHT_NOMINAL,
    SWING_HEIGHT_MIN,
    SWING_HEIGHT_MAX,
)

from .velocity_command import SmoothVelocityCommandCfg

from .observations import (
    FOOT_CONTACT_SENSOR_NAME,
    dcm_error,
    velocity_command,
    actual_foot_positions,
    gait_phase,
    previous_requested_action,
    actual_foot_contacts,
    reference_foot_contacts,
)

from .rewards import (
    tracking_lin_vel_x,
    tracking_lin_vel_y,
    step_duration_reward,
    base_ang_vel_l2,
    step_width_violation_l2,
    cp_step_limit_violation_l2,
    action_rate_l2,
    termination_penalty,
)

from .terminations import invalid_model_based
from .reward_curriculum import reward_weights
from .push_disturbance import RandomPushCfg


# ==========================================================
# 1. SIMULATION PARAMETERS
# ==========================================================

PHYSICS_DT = 0.0005
DECIMATION = 40

CONTROL_DT = PHYSICS_DT * DECIMATION
CONTROL_FREQ = 1.0 / CONTROL_DT

EPISODE_LENGTH_S = 15.0
ENV_SPACING = 2.0

# Training-only external force disturbance. Nominal values match
# model_based/run.py; each reset samples one independent pulse.
ENABLE_RANDOM_PUSH = True
RANDOM_PUSH_CFG = RandomPushCfg(
    force_nominal=2.0,
    duration_nominal=0.12,
    randomization=0.20,
    start_time_range=(5.0, 10.0),
)


# ==========================================================
# 2. VELOCITY COMMANDS
# ==========================================================

VX_RANGE = (-0.2, 0.2)
VY_RANGE = (0.0, 0.0)
WZ_RANGE = (0.0, 0.0)

# Independently resample the target velocity of each
# environment every 5-7 seconds within an episode.
#
# SmoothVelocityCommand interpolates from the current
# reference velocity to the newly sampled target.

COMMAND_RESAMPLING_TIME_RANGE = (5.0, 7.0)


# ==========================================================
# 3. OBSERVATION DIMENSIONS
# ==========================================================

OBS_DIM = (
    2                 # DCM error XY
    + 1               # Reference velocity X
    + 3               # Base linear velocity
    + 3               # Base angular velocity
    + 3               # Projected gravity
    + 6               # Actual foot positions
    + 2               # Gait phase
    + ACTION_DIM      # Previous requested action (4)
)

CRITIC_OBS_DIM = (
    OBS_DIM
    + 2               # Actual foot contacts
    + 2               # Reference foot contacts
)


# ==========================================================
# 4. REWARD AND TERMINATION PARAMETERS
# ==========================================================

# Linear velocity tracking.
TRACKING_VEL_STD_X = 0.05
TRACKING_VEL_STD_Y = 0.10

# Normalize CP constraint violations in metres.
CP_VIOLATION_SCALE = 0.01

# Termination.
MAX_BODY_TILT_DEG = 60.0


# Initial reward weights; training updates the two regularizers per PPO rollout.
REWARD_WEIGHTS = {

    # Positive rewards.
    "tracking_lin_vel_x": 0.5,
    "tracking_lin_vel_y": 0.1,
    "step_duration_reward": 0.02,

    # Penalties.
    "flat_orientation_l2": -0.5,
    "base_ang_vel_l2": -0.01,
    "step_width_violation_l2": -0.02,
    "cp_step_limit_violation_l2": -0.01,
    **reward_weights(0),
    "termination_penalty": -100.0,
}


# ==========================================================
# 5. SIMULATION CONFIGURATION
# ==========================================================

def get_sim_cfg():

    return SimulationCfg(
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            solver="newton",
            cone="elliptic",
            tolerance=1e-10,
            gravity=(0.0, 0.0, -9.81),
            disableflags=(),
        )
    )


# ==========================================================
# 6. TERRAIN CONFIGURATION
# ==========================================================

# Terrain configuration is defined in terrain_cfg.py.


# ==========================================================
# 7. CONTACT SENSOR
# ==========================================================

def get_contact_switch_cfg():

    return ContactSensorCfg(
        name=FOOT_CONTACT_SENSOR_NAME,

        primary=ContactMatch(
            mode="geom",
            pattern=FOOT_GEOM_NAMES,
            entity=ROBOT_NAME,
        ),

        secondary=ContactMatch(
            mode="body",
            pattern="terrain",
        ),

        fields=("found",),
        reduce="mindist",
        num_slots=1,
        track_air_time=True,
    )


# ==========================================================
# 8. SCENE CONFIGURATION
# ==========================================================

def get_scene_cfg(
    num_envs=1,
    env_spacing=ENV_SPACING,
    enable_contact=True,
    terrain_mode="flat",
):

    return SceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,

        terrain=get_terrain_cfg(terrain_mode),

        entities={
            ROBOT_NAME: get_robot_cfg(),
        },

        sensors=(
            (get_contact_switch_cfg(),)
            if enable_contact
            else ()
        ),
    )


# ==========================================================
# 9. EVENT CONFIGURATION
# ==========================================================

def get_event_cfg(terrain_mode="flat", terrain_curriculum=False):

    return {
        "bam_init": EventTermCfg(
            func=bam_init,
            mode="startup",
        ),

        "reset_scene_to_default": EventTermCfg(
            func=reset_robot_on_terrain,
            mode="reset",
            params={
                "terrain_mode": terrain_mode,
                "terrain_curriculum": terrain_curriculum,
            },
        ),
    }


# ==========================================================
# 10. COMMAND CONFIGURATION
# ==========================================================

def get_command_cfg():

    return SmoothVelocityCommandCfg(
        entity_name=ROBOT_NAME,

        # Resample velocity targets within each episode.
        # The target changes smoothly through the existing
        # adaptive quintic velocity interpolation.

        resampling_time_range=COMMAND_RESAMPLING_TIME_RANGE,

        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        rel_world_envs=1.0,

        heading_command=False,
        init_velocity_prob=0.0,
        debug_vis=False,

        ranges=SmoothVelocityCommandCfg.Ranges(
            lin_vel_x=VX_RANGE,
            lin_vel_y=VY_RANGE,
            ang_vel_z=WZ_RANGE,
        ),
    )


# ==========================================================
# 11. ACTION CONFIGURATION
# ==========================================================

def get_action_cfg():

    # PPO retains raw Gaussian samples.
    # AdaptiveAction applies tanh and affine mapping.

    return AdaptiveActionCfg(
        entity_name=ROBOT_NAME,
        clip=None,
    )


# ==========================================================
# 12. OBSERVATION CONFIGURATION
# ==========================================================

def get_observation_terms():

    return {

        # 1. DCM error: 2D.
        "dcm_error": ObservationTermCfg(
            func=dcm_error,
        ),

        # 2. Velocity command: 1D.
        "velocity_command": ObservationTermCfg(
            func=velocity_command,
        ),

        # 3. Base linear velocity: 3D.
        "base_lin_vel": ObservationTermCfg(
            func=mdp.base_lin_vel,
        ),

        # 4. Base angular velocity: 3D.
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={
                "sensor_name": f"{ROBOT_NAME}/imu_ang_vel",
            },
        ),

        # 5. Projected gravity: 3D.
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
        ),

        # 6. Actual foot positions: 6D.
        "actual_foot_positions": ObservationTermCfg(
            func=actual_foot_positions,
        ),

        # 7. Gait phase: 2D.
        "gait_phase": ObservationTermCfg(
            func=gait_phase,
        ),

        # 8. Previous requested action: 4D.
        "previous_requested_action": ObservationTermCfg(
            func=previous_requested_action,
        ),
    }


def get_observation_cfg(manual_commands=False):

    if manual_commands:
        return {}

    # Critic receives all Actor observations
    # and additional contact information.

    critic_terms = get_observation_terms()

    critic_terms.update({

        "actual_foot_contacts": ObservationTermCfg(
            func=actual_foot_contacts,
        ),

        "reference_foot_contacts": ObservationTermCfg(
            func=reference_foot_contacts,
        ),
    })

    return {

        # Actor: 24D.
        "policy": ObservationGroupCfg(
            terms=get_observation_terms(),
            concatenate_terms=True,
            enable_corruption=False,
        ),

        # Critic: 28D.
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }


# ==========================================================
# 13. REWARD CONFIGURATION
# ==========================================================

def get_reward_cfg():

    return {

        # --------------------------------------------------
        # POSITIVE REWARDS
        # --------------------------------------------------

        # 1. Longitudinal CoM velocity tracking.
        "tracking_lin_vel_x": RewardTermCfg(
            func=tracking_lin_vel_x,
            weight=REWARD_WEIGHTS["tracking_lin_vel_x"],
            params={"std": TRACKING_VEL_STD_X},
        ),

        # 2. Lateral CoM velocity tracking.
        "tracking_lin_vel_y": RewardTermCfg(
            func=tracking_lin_vel_y,
            weight=REWARD_WEIGHTS["tracking_lin_vel_y"],
            params={"std": TRACKING_VEL_STD_Y},
        ),

        # 3. Prefer longer applied steps (reward rate, every control tick).
        "step_duration_reward": RewardTermCfg(
            func=step_duration_reward,
            weight=REWARD_WEIGHTS["step_duration_reward"],
        ),

        # --------------------------------------------------
        # PENALTIES
        # --------------------------------------------------

        # 4. Roll/pitch stability; independent of yaw.
        "flat_orientation_l2": RewardTermCfg(
            func=mdp.flat_orientation_l2,
            weight=REWARD_WEIGHTS["flat_orientation_l2"],
            params={"asset_cfg": SceneEntityCfg(ROBOT_NAME)},
        ),

        # 5. Body-frame angular rates about roll/pitch/yaw axes.
        "base_ang_vel_l2": RewardTermCfg(
            func=base_ang_vel_l2,
            weight=REWARD_WEIGHTS["base_ang_vel_l2"],
        ),

        # 6. Minimum step width constraint violation (before hard clamp).
        "step_width_violation_l2": RewardTermCfg(
            func=step_width_violation_l2,
            weight=REWARD_WEIGHTS["step_width_violation_l2"],
            params={"scale": CP_VIOLATION_SCALE},
        ),

        # 7. CP step limit violation (before saturation).
        "cp_step_limit_violation_l2": RewardTermCfg(
            func=cp_step_limit_violation_l2,
            weight=REWARD_WEIGHTS["cp_step_limit_violation_l2"],
            params={"scale": CP_VIOLATION_SCALE},
        ),

        # 8. Action smoothness.
        "action_rate_l2": RewardTermCfg(
            func=action_rate_l2,
            weight=REWARD_WEIGHTS["action_rate_l2"],
        ),

        # 9. Actual motor torque effort (sum of squared actuator forces).
        "joint_torques_l2": RewardTermCfg(
            func=mdp.joint_torques_l2,
            weight=REWARD_WEIGHTS["joint_torques_l2"],
            params={"asset_cfg": SceneEntityCfg(ROBOT_NAME)},
        ),

        # 10. Failure termination.
        "termination_penalty": RewardTermCfg(
            func=termination_penalty,
            weight=REWARD_WEIGHTS["termination_penalty"],
        ),
    }


# ==========================================================
# 14. TERMINATION CONFIGURATION
# ==========================================================

def get_termination_cfg(terrain_mode="flat"):

    terms = {

        "bad_orientation": TerminationTermCfg(
            func=mdp.bad_orientation,

            params={
                "limit_angle": math.radians(
                    MAX_BODY_TILT_DEG
                ),
            },

            time_out=False,
        ),

        "nan_detection": TerminationTermCfg(
            func=mdp.nan_detection,
            time_out=False,
        ),

        "invalid_model_based": TerminationTermCfg(
            func=invalid_model_based,
            time_out=False,
        ),

        "time_out": TerminationTermCfg(
            func=mdp.time_out,
            time_out=True,
        ),
    }

    if terrain_mode != "flat":
        # A finite map boundary is a truncation, not a physical fall.
        terms["out_of_terrain_patch"] = TerminationTermCfg(
            func=out_of_terrain_patch,
            time_out=True,
        )

    return terms


# ==========================================================
# 15. ENVIRONMENT CONFIGURATION
# ==========================================================

def get_env_cfg(
    num_envs=1,
    env_spacing=ENV_SPACING,
    manual_commands=False,
    terrain_mode="flat",
    terrain_curriculum=False,
):

    if terrain_curriculum and (terrain_mode != "mixed" or manual_commands):
        raise ValueError("Terrain curriculum requires mixed automatic mode")

    return ManagerBasedRlEnvCfg(

        scene=get_scene_cfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
            enable_contact=not manual_commands,
            terrain_mode=terrain_mode,
        ),

        sim=get_sim_cfg(),

        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,

        is_finite_horizon=False,
        scale_rewards_by_dt=True,

        events=get_event_cfg(terrain_mode, terrain_curriculum),

        observations=get_observation_cfg(
            manual_commands=manual_commands,
        ),

        actions={
            "adaptive_action": get_action_cfg(),
        },

        commands=(
            {}
            if manual_commands
            else {"twist": get_command_cfg()}
        ),

        rewards=(
            {}
            if manual_commands
            else get_reward_cfg()
        ),

        terminations=(
            {}
            if manual_commands
            else get_termination_cfg(terrain_mode)
        ),

        curriculum={},

        auto_reset=not manual_commands,
    )