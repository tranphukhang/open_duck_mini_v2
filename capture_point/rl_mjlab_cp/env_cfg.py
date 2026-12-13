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

from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import GeomCfg
from .bam_actuator import reset_robot_to_home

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
    tracking_lin_vel,
    gait_contact_matching,
    action_rate_l2,
    step_width_violation_binary,
    cp_step_limit_violation_binary,
    termination_penalty,
)

from .terminations import invalid_model_based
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
GROUND_FRICTION = 0.60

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

# Sample a new target at episode reset only. The command timer is
# longer than the 15 s episode; retain smooth startup interpolation.
COMMAND_RESAMPLING_TIME_RANGE = (EPISODE_LENGTH_S + 1.0,) * 2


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
    + ACTION_DIM      # Previous requested action (2)
)

CRITIC_OBS_DIM = (
    OBS_DIM
    + 2               # Actual foot contacts
    + 2               # Reference foot contacts
)


# ==========================================================
# 4. REWARD AND TERMINATION PARAMETERS
# ==========================================================

# Linear velocity tracking (joint XY exponential kernel).
TRACKING_VEL_STD = 0.06

MAX_BODY_TILT_DEG = 60.0

# Fixed rewards; no reward curriculum.
REWARD_WEIGHTS = {
    "tracking_lin_vel": 1.0,
    "gait_contact_matching": 0.5,
    "action_rate_l2": -0.005,
    "step_width_violation": -0.1,
    "cp_step_limit_violation": -0.1,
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

def get_terrain_cfg():
    """Unbounded flat plane only; same collision configuration as v3 flat."""
    return TerrainEntityCfg(
        terrain_type="plane",
        geoms=(
            GeomCfg(
                geom_names_expr=(r".*",),
                contype=1,
                conaffinity=1,
                condim=3,
                priority=1,
                friction=(GROUND_FRICTION, 0.005, 0.0001),
            ),
        ),
    )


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
):

    return SceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,

        terrain=get_terrain_cfg(),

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

def get_event_cfg():

    return {
        "bam_init": EventTermCfg(
            func=bam_init,
            mode="startup",
        ),

        "reset_scene_to_default": EventTermCfg(
            func=reset_robot_to_home,
            mode="reset",
        ),
    }


# ==========================================================
# 10. COMMAND CONFIGURATION
# ==========================================================

def get_command_cfg():

    return SmoothVelocityCommandCfg(
        entity_name=ROBOT_NAME,

        # Sample once at reset, then ramp smoothly and hold.
        # No timer-driven resampling within the episode.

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

        # 8. Previous requested action: 2D.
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

        # Actor: 22D.
        "policy": ObservationGroupCfg(
            terms=get_observation_terms(),
            concatenate_terms=True,
            enable_corruption=False,
        ),

        # Critic: 26D.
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
        "tracking_lin_vel": RewardTermCfg(
            func=tracking_lin_vel,
            weight=REWARD_WEIGHTS["tracking_lin_vel"],
            params={"std": TRACKING_VEL_STD},
        ),
        "gait_contact_matching": RewardTermCfg(
            func=gait_contact_matching,
            weight=REWARD_WEIGHTS["gait_contact_matching"],
        ),
        "action_rate_l2": RewardTermCfg(
            func=action_rate_l2,
            weight=REWARD_WEIGHTS["action_rate_l2"],
        ),
        "step_width_violation": RewardTermCfg(
            func=step_width_violation_binary,
            weight=REWARD_WEIGHTS["step_width_violation"],
        ),
        "cp_step_limit_violation": RewardTermCfg(
            func=cp_step_limit_violation_binary,
            weight=REWARD_WEIGHTS["cp_step_limit_violation"],
        ),
        "termination_penalty": RewardTermCfg(
            func=termination_penalty,
            weight=REWARD_WEIGHTS["termination_penalty"],
        ),
    }


# ==========================================================
# 14. TERMINATION CONFIGURATION
# ==========================================================

def get_termination_cfg():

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

    return terms


# ==========================================================
# 15. ENVIRONMENT CONFIGURATION
# ==========================================================

def get_env_cfg(
    num_envs=1,
    env_spacing=ENV_SPACING,
    manual_commands=False,
):

    return ManagerBasedRlEnvCfg(

        scene=get_scene_cfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
            enable_contact=not manual_commands,
        ),

        sim=get_sim_cfg(),

        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,

        is_finite_horizon=False,
        scale_rewards_by_dt=True,

        events=get_event_cfg(),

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
            else get_termination_cfg()
        ),

        curriculum={},

        auto_reset=not manual_commands,
    )