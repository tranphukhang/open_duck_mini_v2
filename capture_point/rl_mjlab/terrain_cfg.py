"""MJLab terrain configuration for Open Duck Mini V6."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxRandomGridTerrainCfg,
    TerrainEntityCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.spec_config import GeomCfg

from .bam_actuator import reset_robot_to_home
from .terrain_curriculum import assign_mixed_terrain
from ..terrain_params import (
    GROUND_FRICTION, TERRAIN_SEED, TERRAIN_SIZE, TERRAIN_BORDER_WIDTH,
    TERRAIN_EDGE_MARGIN, GRID_WIDTH, GRID_HEIGHT_RANGE, GRID_PLATFORM_WIDTH,
    GRID_BORDER_WIDTH,
)

if TYPE_CHECKING:
    from .env import ModelBasedEnv


TERRAIN_MODES = ("flat", "rough", "mixed")


def _collision_cfg():
    return (
        GeomCfg(
            geom_names_expr=(r".*",),
            contype=1,
            conaffinity=1,
            condim=3,
            priority=1,
            friction=(GROUND_FRICTION, 0.005, 0.0001),
        ),
    )


def get_terrain_cfg(terrain_mode: str = "flat") -> TerrainEntityCfg:
    if terrain_mode not in TERRAIN_MODES:
        raise ValueError(f"Unknown terrain mode: {terrain_mode!r}")
    if terrain_mode == "flat":
        return TerrainEntityCfg(terrain_type="plane", geoms=_collision_cfg())

    sub_terrains = {}
    if terrain_mode == "mixed":
        sub_terrains["flat"] = BoxFlatTerrainCfg(proportion=0.5)
    sub_terrains["rough"] = BoxRandomGridTerrainCfg(
        proportion=0.5 if terrain_mode == "mixed" else 1.0,
        grid_width=GRID_WIDTH,
        grid_height_range=GRID_HEIGHT_RANGE,
        platform_width=GRID_PLATFORM_WIDTH,
        border_width=GRID_BORDER_WIDTH,
        holes=False,
        merge_similar_heights=False,
    )
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=TERRAIN_SEED,
            size=TERRAIN_SIZE,
            num_rows=1,
            num_cols=len(sub_terrains),
            border_width=TERRAIN_BORDER_WIDTH,
            curriculum=True,  # one fixed column per terrain, not a training curriculum
            sub_terrains=sub_terrains,
        ),
        geoms=_collision_cfg(),
    )


@torch.no_grad()
def reset_robot_on_terrain(
    env: ModelBasedEnv,
    env_ids: torch.Tensor | None = None,
    terrain_mode: str = "flat",
    terrain_curriculum: bool = False,
) -> None:
    """Sample mixed terrain independently for each resetting environment."""
    if terrain_curriculum and terrain_mode != "mixed":
        raise ValueError("Terrain curriculum requires mixed terrain")
    if terrain_mode == "mixed" and terrain_curriculum:
        # Before the PPO wrapper is configured (including the first reset),
        # every environment starts on flat terrain.
        probability = getattr(env, "terrain_rough_probability", 0.0)
        assign_mixed_terrain(env, env_ids, probability)
    elif terrain_mode == "mixed":
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        terrain = env.scene.terrain
        if terrain is None or terrain.terrain_origins is None:
            raise RuntimeError("Mixed mode requires generated terrain origins.")
        if tuple(terrain.terrain_origins.shape[:2]) != (1, 2):
            raise RuntimeError("Mixed mode requires one row and two columns.")
        # Both columns have equal probability at each reset.
        terrain.randomize_env_origins(env_ids)

    # MJLab adds env_origin (including the platform z) to the home pose.
    # This helper also resets the BAM joint-position targets.
    reset_robot_to_home(env, env_ids)


@torch.no_grad()
def out_of_terrain_patch(env: ModelBasedEnv) -> torch.Tensor:
    """True when the actual base is near the assigned finite patch edge."""
    base_id = env.model_based_manager.adapter.base_id
    base_xy = env.sim.data.xpos[:, base_id, :2]
    local_xy = base_xy - env.scene.env_origins[:, :2]
    bounds = local_xy.new_tensor(TERRAIN_SIZE) * 0.5 - TERRAIN_EDGE_MARGIN
    return (local_xy.abs() >= bounds).any(dim=-1)
