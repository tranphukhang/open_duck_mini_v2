from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import GeomCfg

from .robot_cfg import (
    ROBOT_NAME,
    JOINT_NAMES,
    get_robot_cfg,
)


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
# 2. PHYSICS CONFIGURATION
# ============================================================

def get_sim_cfg() -> SimulationCfg:
    """Return the MuJoCo Warp simulation configuration."""

    return SimulationCfg(
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            solver="newton",
            cone="elliptic",
            tolerance=1e-10,
            gravity=(0.0, 0.0, -9.81),
            disableflags=(),
        ),
    )


# ============================================================
# 3. TERRAIN CONFIGURATION
# ============================================================

def get_terrain_cfg() -> TerrainEntityCfg:
    """Return the flat terrain configuration."""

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
# 4. SCENE CONFIGURATION
# ============================================================

def get_scene_cfg(
    num_envs: int = 1,
    env_spacing: float = ENV_SPACING,
) -> SceneCfg:
    """Return the robot and terrain scene."""

    return SceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,

        terrain=get_terrain_cfg(),

        entities={
            ROBOT_NAME: get_robot_cfg(),
        },

        sensors=(),
    )


# ============================================================
# 5. TEMPORARY ACTION FOR INITIAL TESTING
# ============================================================

def get_home_action_cfg() -> JointPositionActionCfg:
    """Temporary action that holds the default joint positions.

    This is only used to validate the robot and physics scene.
    It will be replaced by the residual action later.
    """

    return JointPositionActionCfg(
        entity_name=ROBOT_NAME,
        actuator_names=JOINT_NAMES,
        scale=0.0,
        use_default_offset=True,
    )


# ============================================================
# 6. ENVIRONMENT CONFIGURATION
# ============================================================

def get_env_cfg(
    num_envs: int = 1,
    env_spacing: float = ENV_SPACING,
) -> ManagerBasedRlEnvCfg:
    """Return the initial Model-Based + RL environment."""

    return ManagerBasedRlEnvCfg(
        scene=get_scene_cfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
        ),

        sim=get_sim_cfg(),

        decimation=DECIMATION,

        episode_length_s=EPISODE_LENGTH_S,

        is_finite_horizon=False,
        scale_rewards_by_dt=True,

        observations={},

        actions={
            "hold_home": get_home_action_cfg(),
        },

        commands={},

        rewards={},

        terminations={},

        curriculum={},

        auto_reset=False,
    )