"""Native MJLab terrain configuration for Open Duck Mini V6."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainEntityCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.spec_config import GeomCfg

from .bam_actuator import reset_robot_to_home

if TYPE_CHECKING:
    from .env import ModelBasedEnv


TERRAIN_MODES = ("flat", "rough", "mixed")
TERRAIN_SEED = 42
TERRAIN_SIZE = (8.0, 3.0)  # x, y [m] per patch
TERRAIN_BORDER_WIDTH = 2.0  # outer safety border [m]
TERRAIN_EDGE_MARGIN = 0.20  # terminate before leaving the assigned patch [m]
GROUND_FRICTION = 0.6
ROUGH_NOISE_RANGE = (0.0, 0.01)
ROUGH_HORIZONTAL_SCALE = 0.025
ROUGH_VERTICAL_SCALE = 0.0005
ROUGH_NOISE_STEP = 0.0005
ROUGH_DOWNSAMPLED_SCALE = 0.05


def _collision_cfg():
    # This config belongs to the terrain entity, not the robot entity.
    # Generated terrains may contain terrain_0, terrain_1, ... geoms.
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

    # Preserve the original unbounded flat plane for standalone baseline tests.
    if terrain_mode == "flat":
        return TerrainEntityCfg(terrain_type="plane", geoms=_collision_cfg())

    sub_terrains = {}
    if terrain_mode == "mixed":
        sub_terrains["flat"] = BoxFlatTerrainCfg(proportion=0.5)

    sub_terrains["rough"] = HfRandomUniformTerrainCfg(
        proportion=0.5 if terrain_mode == "mixed" else 1.0,
        noise_range=ROUGH_NOISE_RANGE,
        noise_step=ROUGH_NOISE_STEP,
        horizontal_scale=ROUGH_HORIZONTAL_SCALE,
        vertical_scale=ROUGH_VERTICAL_SCALE,
        downsampled_scale=ROUGH_DOWNSAMPLED_SCALE,
        border_width=0.0,  # no artificial flat home or internal border
    )

    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=TERRAIN_SEED,
            size=TERRAIN_SIZE,
            num_rows=1,
            num_cols=len(sub_terrains),
            border_width=TERRAIN_BORDER_WIDTH,
            curriculum=True,  # deterministic layout; not a training curriculum
            sub_terrains=sub_terrains,
        ),
        geoms=_collision_cfg(),
    )


@torch.no_grad()
def reset_robot_on_terrain(
    env: ModelBasedEnv,
    env_ids: torch.Tensor | None = None,
    terrain_mode: str = "flat",
) -> None:
    """Select a patch independently for each resetting environment."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

    if terrain_mode == "mixed":
        terrain = env.scene.terrain
        if terrain is None or terrain.terrain_origins is None:
            raise RuntimeError("Mixed terrain requires a generated terrain grid.")
        if tuple(terrain.terrain_origins.shape[:2]) != (1, 2):
            raise RuntimeError("Mixed terrain requires exactly one row and two columns.")

        # On current MJLab main this samples both indices uniformly, giving
        # P(flat)=P(rough)=0.5, with replacement, at every reset.
        randomize = getattr(terrain, "randomize_env_origins", None)
        if callable(randomize):
            randomize(env_ids)
        else:
            # Compatibility for versions exposing the grid tensors but not
            # the convenience method. Do not move any non-reset environments.
            terrain.terrain_levels[env_ids] = 0
            terrain.terrain_types[env_ids] = torch.randint(
                0, 2, (env_ids.numel(),), device=env.device
            )
            terrain.env_origins[env_ids] = terrain.terrain_origins[
                terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
            ]

    # MJLab adds the selected env_origin (including spawn z) to the home pose.
    # The existing helper also resets BAM joint-position targets.
    reset_robot_to_home(env, env_ids)


@torch.no_grad()
def out_of_terrain_patch(env: ModelBasedEnv) -> torch.Tensor:
    """Terminate before crossing the boundary of the assigned finite patch.

    Use actual world base position, not the reanchored CoM planning state.
    Only registered for generated terrain, never the infinite flat plane.
    """
    base_id = env.model_based_manager.adapter.base_id
    base_xy = env.sim.data.xpos[:, base_id, :2]
    local_xy = base_xy - env.scene.env_origins[:, :2]
    bounds = local_xy.new_tensor(TERRAIN_SIZE) * 0.5 - TERRAIN_EDGE_MARGIN
    return (local_xy.abs() >= bounds).any(dim=-1)
