import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import GeomCfg

from .robot_cfg import ROBOT_NAME, JOINT_NAMES, get_robot_cfg
from .residual_action import ResidualActionCfg
from .velocity_command import SmoothVelocityCommandCfg
from .observations import model_based_joint_position, velocity_command, gait_phase
from .rewards import tracking_lin_vel, ang_vel_xy, residual_l2
from .terminations import invalid_model_based

PHYSICS_DT = 0.0005
DECIMATION = 40
CONTROL_DT = PHYSICS_DT * DECIMATION
CONTROL_FREQ = 1.0 / CONTROL_DT
EPISODE_LENGTH_S = 20.0
ENV_SPACING = 2.0

ACTION_SCALE = 0.1
VX_RANGE = (-0.1, 0.2)
VY_RANGE = (0.0, 0.0)
WZ_RANGE = (0.0, 0.0)

OBS_DIM = 6 + 3 * len(JOINT_NAMES) + 2 + 2
ACTION_DIM = len(JOINT_NAMES)
TRACKING_VEL_STD = 0.1
MAX_BODY_TILT_DEG = 60.0
REWARD_WEIGHTS = {
    "tracking_lin_vel": 2.0,
    "flat_orientation": -1.0,
    "ang_vel_xy": -0.05,
    "residual_l2": -0.01,
    "action_rate_l2": -0.01,
    "joint_vel_l2": -0.0001,
    "joint_pos_limits": -1.0,
    "termination": -10.0,
}


def get_sim_cfg():
    return SimulationCfg(mujoco=MujocoCfg(
        timestep=PHYSICS_DT, integrator="implicitfast", solver="newton",
        cone="elliptic", tolerance=1e-10, gravity=(0.0, 0.0, -9.81),
        disableflags=(),
    ))


def get_terrain_cfg():
    return TerrainEntityCfg(terrain_type="plane", geoms=(GeomCfg(
        geom_names_expr=(r"^terrain$",), contype=1, conaffinity=1,
        condim=3, priority=0, friction=(0.8, 0.005, 0.0001),
    ),))


def get_scene_cfg(num_envs=1, env_spacing=ENV_SPACING):
    return SceneCfg(
        num_envs=num_envs, env_spacing=env_spacing, terrain=get_terrain_cfg(),
        entities={ROBOT_NAME: get_robot_cfg()}, sensors=(),
    )


def get_command_cfg():
    return SmoothVelocityCommandCfg(
        entity_name=ROBOT_NAME,
        resampling_time_range=(EPISODE_LENGTH_S, EPISODE_LENGTH_S),
        rel_standing_envs=0.0, rel_heading_envs=0.0, rel_forward_envs=0.0,
        rel_world_envs=1.0, heading_command=False, init_velocity_prob=0.0,
        debug_vis=False,
        ranges=SmoothVelocityCommandCfg.Ranges(
            lin_vel_x=VX_RANGE, lin_vel_y=VY_RANGE, ang_vel_z=WZ_RANGE,
        ),
    )


def get_action_cfg():
    return ResidualActionCfg(entity_name=ROBOT_NAME, scale=ACTION_SCALE, clip=None)


def joint_asset():
    return SceneEntityCfg(name=ROBOT_NAME, joint_names=JOINT_NAMES, preserve_order=True)


def get_observation_terms():
    # Preserve the original 40D ordering exactly for existing checkpoints.
    return {
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "body_ang_vel": ObservationTermCfg(func=mdp.builtin_sensor,
            params={"sensor_name": f"{ROBOT_NAME}/imu_ang_vel"}),
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel,
            params={"biased": False, "asset_cfg": joint_asset()}),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel,
            params={"asset_cfg": joint_asset()}),
        "model_based_joint_pos": ObservationTermCfg(func=model_based_joint_position),
        "velocity_command": ObservationTermCfg(func=velocity_command),
        "gait_phase": ObservationTermCfg(func=gait_phase),
    }


def get_observation_cfg():
    return {"policy": ObservationGroupCfg(
        terms=get_observation_terms(), concatenate_terms=True, enable_corruption=False,
    )}


def get_reward_cfg():
    terms = {
        "tracking_lin_vel": (tracking_lin_vel, {"std": TRACKING_VEL_STD}),
        "flat_orientation": (mdp.flat_orientation_l2, {"asset_cfg": SceneEntityCfg(name=ROBOT_NAME)}),
        "ang_vel_xy": (ang_vel_xy, {}),
        "residual_l2": (residual_l2, {}),
        "action_rate_l2": (mdp.action_rate_l2, {}),
        "joint_vel_l2": (mdp.joint_vel_l2, {"asset_cfg": joint_asset()}),
        "joint_pos_limits": (mdp.joint_pos_limits, {"asset_cfg": joint_asset()}),
        "termination": (mdp.is_terminated, {}),
    }
    return {name: RewardTermCfg(func=func, weight=REWARD_WEIGHTS[name], params=params)
            for name, (func, params) in terms.items()}


def get_termination_cfg():
    return {
        "bad_orientation": TerminationTermCfg(func=mdp.bad_orientation,
            params={"limit_angle": math.radians(MAX_BODY_TILT_DEG)}, time_out=False),
        "nan_detection": TerminationTermCfg(func=mdp.nan_detection, time_out=False),
        "invalid_model_based": TerminationTermCfg(func=invalid_model_based, time_out=False),
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    }


def get_env_cfg(num_envs=1, env_spacing=ENV_SPACING, manual_commands=False):
    return ManagerBasedRlEnvCfg(
        scene=get_scene_cfg(num_envs, env_spacing), sim=get_sim_cfg(),
        decimation=DECIMATION, episode_length_s=EPISODE_LENGTH_S,
        is_finite_horizon=False, scale_rewards_by_dt=True,
        observations=get_observation_cfg(), actions={"residual_action": get_action_cfg()},
        commands={} if manual_commands else {"twist": get_command_cfg()},
        rewards={} if manual_commands else get_reward_cfg(),
        terminations={} if manual_commands else get_termination_cfg(),
        curriculum={}, auto_reset=not manual_commands,
    )
