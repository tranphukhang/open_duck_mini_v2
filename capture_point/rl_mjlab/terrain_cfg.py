"""Native MJLab flat-terrain configuration for Open Duck Mini V6."""
from __future__ import annotations

from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import GeomCfg

TERRAIN_MODES = ("flat",)
GROUND_FRICTION = 0.6


def get_terrain_cfg(terrain_mode: str = "flat") -> TerrainEntityCfg:
    if terrain_mode not in TERRAIN_MODES:
        raise ValueError(f"Unknown terrain mode: {terrain_mode!r}")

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
