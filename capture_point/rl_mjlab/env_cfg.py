import math

from bam.mjlab import bam_init
from .bam_actuator import reset_robot_to_home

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
    velocity_command,
    swing_phase,
    planned_footholds,
    actual_foot_positions,
    reference_foot_positions,
    previous_requested_action,
)

from .rewards import (
    tracking_lin_vel,
    tracking_ang_vel_z,
    tracking_height,
    lin_vel_z,
    ang_vel_xy,
    joint_vel_l2,
    action_rate_l2,
    feet_slide,
)

from .terminations import invalid_model_based


# ==========================================================
# 1. SIMULATION PARAMETERS
# ==========================================================

PHYSICS_DT = 0.0005
DECIMATION = 40

CONTROL_DT = PHYSICS_DT * DECIMATION
CONTROL_FREQ = 1.0 / CONTROL_DT

EPISODE_LENGTH_S = 15.0
ENV_SPACING = 2.0

GROUND_FRICTION = 0.6


# ==========================================================
# 2. VELOCITY COMMANDS
# ==========================================================

VX_RANGE = (-0.2, 0.2)
VY_RANGE = (0.0, 0.0)
WZ_RANGE = (0.0, 0.0)


# ==========================================================
# 3. OBSERVATION DIMENSIONS
# ==========================================================

OBS_DIM = (
    3                     # Projected gravity
    + 3                   # Base linear velocity
    + 3                   # Base angular velocity
    + 2                   # Velocity commands
    + len(JOINT_NAMES)    # Joint positions
    + len(JOINT_NAMES)    # Joint velocities
    + 2                   # Swing phase
    + 4                   # Planned footholds
    + 6                   # Actual foot positions
    + 6                   # Reference foot positions
    + ACTION_DIM          # Previous requested action
)

CRITIC_OBS_DIM = OBS_DIM


# ==========================================================
# 4. REWARD AND TERMINATION PARAMETERS
# ==========================================================

# Linear velocity tracking.
TRACKING_VEL_STD = 0.1

# Angular velocity tracking.
TRACKING_ANG_VEL_STD = 0.5
REFERENCE_YAW_RATE = 0.0

# Height tracking.
TRACKING_HEIGHT_STD = 0.05
REFERENCE_BASE_HEIGHT = 0.275

# Termination.
MAX_BODY_TILT_DEG = 60.0


# Fixed reward weights.
REWARD_WEIGHTS = {

    # Positive rewards.
    "tracking_lin_vel": 1.0,
    "tracking_ang_vel_z": 0.5,
    "tracking_height": 0.1,

    # Penalties.
    "lin_vel_z": -0.1,
    "ang_vel_xy": -0.01,
    "joint_vel_l2": -0.00025,
    "action_rate_l2": -0.005,
    "feet_slide": -0.5,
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

    return TerrainEntityCfg(
        terrain_type="plane",

        geoms=(
            GeomCfg(
                geom_names_expr=(r"^terrain$",),
                contype=1,
                conaffinity=1,
                condim=3,
                priority=1,

                friction=(
                    GROUND_FRICTION,
                    0.005,
                    0.0001,
                ),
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

        resampling_time_range=(
            EPISODE_LENGTH_S,
            EPISODE_LENGTH_S,
        ),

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

def joint_asset():

    return SceneEntityCfg(
        name=ROBOT_NAME,
        joint_names=JOINT_NAMES,
        preserve_order=True,
    )


def get_observation_terms():

    return {

        # 1. Projected gravity: 3D
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
        ),

        # 2. Base linear velocity: 3D
        "base_lin_vel": ObservationTermCfg(
            func=mdp.base_lin_vel,
        ),

        # 3. Base angular velocity: 3D
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={
                "sensor_name": (
                    f"{ROBOT_NAME}/imu_ang_vel"
                ),
            },
        ),

        # 4. Velocity commands: 2D
        "velocity_command": ObservationTermCfg(
            func=velocity_command,
        ),

        # 5. Joint positions: 10D
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "biased": False,
                "asset_cfg": joint_asset(),
            },
        ),

        # 6. Joint velocities: 10D
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": joint_asset(),
            },
        ),

        # 7. Swing phase: 2D
        "swing_phase": ObservationTermCfg(
            func=swing_phase,
        ),

        # 8. Planned footholds: 4D
        "planned_footholds": ObservationTermCfg(
            func=planned_footholds,
        ),

        # 9. Actual foot positions: 6D
        "actual_foot_positions": ObservationTermCfg(
            func=actual_foot_positions,
        ),

        # 10. Reference foot positions: 6D
        "reference_foot_positions": ObservationTermCfg(
            func=reference_foot_positions,
        ),

        # 11. Previous requested action: 3D
        # Action after tanh, before parameter mapping.
        "previous_requested_action": ObservationTermCfg(
            func=previous_requested_action,
        ),
    }


def get_observation_cfg(manual_commands=False):

    if manual_commands:
        return {}

    # Symmetric Actor-Critic.
    # Both networks receive the same 52D policy observation.

    return {
        "policy": ObservationGroupCfg(
            terms=get_observation_terms(),
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }


# ==========================================================
# 13. REWARD CONFIGURATION
# ==========================================================

def foot_asset():

    return SceneEntityCfg(
        name=ROBOT_NAME,
        site_names=FOOT_SITE_NAMES,
        preserve_order=True,
    )


def get_reward_cfg():

    terms = {

        # --------------------------------------------------
        # POSITIVE REWARDS
        # --------------------------------------------------

        # 1. Tracking linear velocity XY.
        "tracking_lin_vel": (
            tracking_lin_vel,
            {
                "std": TRACKING_VEL_STD,
            },
        ),

        # 2. Tracking angular velocity Z.
        "tracking_ang_vel_z": (
            tracking_ang_vel_z,
            {
                "std": TRACKING_ANG_VEL_STD,
                "reference": REFERENCE_YAW_RATE,
            },
        ),

        # 3. Tracking height.
        "tracking_height": (
            tracking_height,
            {
                "std": TRACKING_HEIGHT_STD,
                "reference_height": REFERENCE_BASE_HEIGHT,
            },
        ),

        # --------------------------------------------------
        # PENALTIES
        # --------------------------------------------------

        # 4. Linear velocity Z.
        "lin_vel_z": (
            lin_vel_z,
            {},
        ),

        # 5. Angular velocity XY.
        "ang_vel_xy": (
            ang_vel_xy,
            {},
        ),

        # 6. Joint velocity.
        "joint_vel_l2": (
            joint_vel_l2,
            {},
        ),

        # 7. Action smoothness.
        # Computed after tanh, before parameter mapping.
        "action_rate_l2": (
            action_rate_l2,
            {},
        ),

        # 8. Feet slide.
        # Actual foot velocity during ground contact.
        "feet_slide": (
            feet_slide,
            {
                "asset_cfg": foot_asset(),
            },
        ),
    }

    return {
        name: RewardTermCfg(
            func=func,
            weight=REWARD_WEIGHTS[name],
            params=params,
        )
        for name, (func, params) in terms.items()
    }


# ==========================================================
# 14. TERMINATION CONFIGURATION
# ==========================================================

def get_termination_cfg():

    return {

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