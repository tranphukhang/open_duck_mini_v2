"""Terrain proportion curriculum for mixed MJLab terrain.

The clock counts vectorized control steps, not individual transitions or
simulation substeps. A terrain change is permitted only at episode reset.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

FLAT_WARMUP_ITERATIONS = 300
MIXED_FULL_ITERATION = 900
MAX_ROUGH_PROBABILITY = 0.5


def rough_probability(iteration: int) -> float:
    """Fixed absolute-iteration schedule, independent of max_iterations."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if not 0 <= FLAT_WARMUP_ITERATIONS < MIXED_FULL_ITERATION:
        raise ValueError("Invalid terrain curriculum iteration bounds")
    if not 0.0 <= MAX_ROUGH_PROBABILITY <= 1.0:
        raise ValueError("Invalid maximum rough probability")
    alpha = (iteration - FLAT_WARMUP_ITERATIONS) / (
        MIXED_FULL_ITERATION - FLAT_WARMUP_ITERATIONS
    )
    return MAX_ROUGH_PROBABILITY * min(1.0, max(0.0, alpha))


@dataclass
class TerrainCurriculumClock:
    iteration: int
    steps_per_iteration: int
    step_in_iteration: int = 0

    def __post_init__(self):
        if self.iteration < 0 or self.steps_per_iteration < 1:
            raise ValueError("Invalid curriculum clock")
        if not 0 <= self.step_in_iteration < self.steps_per_iteration:
            raise ValueError("Invalid rollout step")

    @property
    def probability(self) -> float:
        return rough_probability(self.iteration)

    def advance(self) -> int | None:
        """Advance after a successful vecenv step; return completed iteration."""
        self.step_in_iteration += 1
        if self.step_in_iteration == self.steps_per_iteration:
            completed = self.iteration
            self.iteration += 1
            self.step_in_iteration = 0
            return completed
        return None


@torch.no_grad()
def assign_mixed_terrain(env, env_ids, probability: float) -> None:
    """Assign only resetting rows: flat column 0, rough column 1."""
    p = float(probability)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("Rough probability must be in [0, 1]")
    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
        raise RuntimeError("Mixed curriculum requires generated terrain origins")
    if tuple(terrain.terrain_origins.shape) != (1, 2, 3):
        raise RuntimeError("Expected one row and two terrain columns")
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.ndim != 1:
        raise ValueError("env_ids must be a one-dimensional index tensor")
    if p == 0.0:
        types = torch.zeros_like(ids)
    elif p == 1.0:
        types = torch.ones_like(ids)
    else:
        types = (torch.rand(ids.shape, device=ids.device) < p).long()
    terrain.terrain_levels[ids] = 0
    terrain.terrain_types[ids] = types
    terrain.env_origins[ids] = terrain.terrain_origins[0, types]
