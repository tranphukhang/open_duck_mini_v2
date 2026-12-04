import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import GeomCfg

from .robot_cfg import (
    ROBOT_NAME,
    JOINT_NAMES,
    FOOT_GEOM_NAMES,
    get_robot_cfg,
)

from .residual_action import ResidualActionCfg
from .velocity_command import SmoothVelocityCommandCfg

from .observations import (
    FOOT_CONTACT_SENSOR_NAME,
    model_based_joint_position,
    velocity_command,
    gait_phase,
    gait_reference_contact,
    foot_contact,
    foot_air_time,
)

from .rewards import (
    tracking_lin_vel,
    gait_contact_matching,
    foot_width_penalty,
    ang_vel_xy,
    residual_l2,
)

from .terminations import invalid_model_based


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

PHYSICS_DT = 0.0005
DECIMATION = 40

CONTROL_DT = PHYSICS_DT * DECIMATION
CONTROL_FREQ = 1.0 / CONTROL_DT

EPISODE_LENGTH_S = 20.0
ENV_SPACING = 2.0


# ============================================================
# 2. ACTION AND VELOCITY COMMAND
# ============================================================

ACTION_SCALE = 0.1

VX_RANGE = (-0.1, 0.2)
VY_RANGE = (0.0, 0.0)
WZ_RANGE = (0.0, 0.0)


# ============================================================
# 3. OBSERVATION AND ACTION DIMENSIONS
# ============================================================

OBS_DIM = 6 + 3 * len(JOINT_NAMES) + 2 + 2

PRIVILEGED_OBS_DIM = 6

CRITIC_OBS_DIM = OBS_DIM + PRIVILEGED_OBS_DIM

ACTION_DIM = len(JOINT_NAMES)


# ============================================================
# 4. REWARD PARAMETERS
# ============================================================

TRACKING_VEL_STD = 0.05
MIN_FOOT_WIDTH = 0.12

MAX_BODY_TILT_DEG = 60.0

REWARD_WEIGHTS = {
    "tracking_lin_vel": 1.0,
    "gait_contact_matching": 1.0,
    "foot_width_penalty": -2.0,
    "flat_orientation": -1.0,
    "ang_vel_xy": -0.05,
    "residual_l2": -0.05,
    "action_rate_l2": -0.002,
    "joint_pos_limits": -1.0,
    "termination": -10.0,
}


# ============================================================
# 5. SIMULATION CONFIGURATION
# ============================================================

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


# ============================================================
# 6. TERRAIN CONFIGURATION
# ============================================================

def get_terrain_cfg():
    return TerrainEntityCfg(
        terrain_type="plane",
        geoms=(
            GeomCfg(
                geom_names_expr=(r"^terrain$",),
                contype=1,
                conaffinity=1,
                condim=3,
                priority=0,
                friction=(0.8, 0.005, 0.0001),
            ),
        ),
    )


# ============================================================
# 7. CONTACT SENSOR CONFIGURATION
# ============================================================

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


# ============================================================
# 8. SCENE CONFIGURATION
# ============================================================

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


# ============================================================
# 9. VELOCITY COMMAND CONFIGURATION
# ============================================================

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


# ============================================================
# 10. RESIDUAL ACTION CONFIGURATION
# ============================================================

def get_action_cfg():
    return ResidualActionCfg(
        entity_name=ROBOT_NAME,
        scale=ACTION_SCALE,
        clip=None,
    )


def joint_asset():
    return SceneEntityCfg(
        name=ROBOT_NAME,
        joint_names=JOINT_NAMES,
        preserve_order=True,
    )


# ============================================================
# 11. POLICY OBSERVATIONS
# ============================================================

def get_observation_terms():
    return {
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
        ),

        "body_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={
                "sensor_name": f"{ROBOT_NAME}/imu_ang_vel",
            },
        ),

        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "biased": False,
                "asset_cfg": joint_asset(),
            },
        ),

        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": joint_asset(),
            },
        ),

        "model_based_joint_pos": ObservationTermCfg(
            func=model_based_joint_position,
        ),

        "velocity_command": ObservationTermCfg(
            func=velocity_command,
        ),

        "gait_phase": ObservationTermCfg(
            func=gait_phase,
        ),
    }


# ============================================================
# 12. PRIVILEGED OBSERVATIONS
# ============================================================

def get_privileged_observation_terms():
    return {
        "gait_contact_ref": ObservationTermCfg(
            func=gait_reference_contact,
        ),

        "foot_contact": ObservationTermCfg(
            func=foot_contact,
        ),

        "foot_air_time": ObservationTermCfg(
            func=foot_air_time,
        ),
    }


# ============================================================
# 13. OBSERVATION CONFIGURATION
# ============================================================

def get_observation_cfg(manual_commands=False):

    groups = {
        "policy": ObservationGroupCfg(
            terms=get_observation_terms(),
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    if not manual_commands:

        groups["privileged"] = ObservationGroupCfg(
            terms=get_privileged_observation_terms(),
            concatenate_terms=True,
            enable_corruption=False,
        )

    return groups


# ============================================================
# 14. REWARD CONFIGURATION
# ============================================================

def get_reward_cfg():

    terms = {
        "tracking_lin_vel": (
            tracking_lin_vel,
            {
                "std": TRACKING_VEL_STD,
            },
        ),

        "gait_contact_matching": (
            gait_contact_matching,
            {},
        ),

        "foot_width_penalty": (
            foot_width_penalty,
            {
                "min_width": MIN_FOOT_WIDTH,
            },
        ),

        "flat_orientation": (
            mdp.flat_orientation_l2,
            {
                "asset_cfg": SceneEntityCfg(
                    name=ROBOT_NAME,
                ),
            },
        ),

        "ang_vel_xy": (
            ang_vel_xy,
            {},
        ),

        "residual_l2": (
            residual_l2,
            {},
        ),

        "action_rate_l2": (
            mdp.action_rate_l2,
            {},
        ),

        "joint_pos_limits": (
            mdp.joint_pos_limits,
            {
                "asset_cfg": joint_asset(),
            },
        ),

        "termination": (
            mdp.is_terminated,
            {},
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


# ============================================================
# 15. TERMINATION CONFIGURATION
# ============================================================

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


# ============================================================
# 16. CURRICULUM CONFIGURATION
# ============================================================

def get_curriculum_cfg():
    return {
        "action_rate_curriculum": CurriculumTermCfg(
            func=mdp.reward_curriculum,
            params={
                "reward_name": "action_rate_l2",
                "stages": [
                    {
                        "step": 0,
                        "weight": -0.002,
                    },
                    {
                        "step": 1920,
                        "weight": -0.004,
                    },
                    {
                        "step": 3840,
                        "weight": -0.006,
                    },
                    {
                        "step": 5760,
                        "weight": -0.008,
                    },
                    {
                        "step": 7680,
                        "weight": -0.010,
                    },
                ],
            },
        ),
    }


# ============================================================
# 17. ENVIRONMENT CONFIGURATION
# ============================================================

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

        observations=get_observation_cfg(
            manual_commands=manual_commands,
        ),

        actions={
            "residual_action": get_action_cfg(),
        },

        commands=(
            {}
            if manual_commands
            else {
                "twist": get_command_cfg(),
            }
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

        curriculum=(
            {}
            if manual_commands
            else get_curriculum_cfg()
        ),

        auto_reset=not manual_commands,
    )