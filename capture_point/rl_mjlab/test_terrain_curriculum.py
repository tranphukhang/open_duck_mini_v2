"""CPU-only regression test for the terrain curriculum; no MJLab required.
Run from repository root: python -m capture_point.rl_mjlab.test_terrain_curriculum
"""
from types import SimpleNamespace
import math
import torch

from .terrain_curriculum import (
    rough_probability, TerrainCurriculumClock, assign_mixed_terrain,
    FLAT_WARMUP_ITERATIONS, MIXED_FULL_ITERATION, MAX_ROUGH_PROBABILITY,
)


def main():
    start = FLAT_WARMUP_ITERATIONS
    end = MIXED_FULL_ITERATION
    pmax = MAX_ROUGH_PROBABILITY
    assert rough_probability(0) == 0
    assert rough_probability(start) == 0
    assert math.isclose(rough_probability((start + end)//2),
                        pmax*((end-start)//2)/(end-start))
    assert rough_probability(end) == pmax
    assert rough_probability(end+10000) == pmax
    assert all(rough_probability(i) <= rough_probability(i+1)
               for i in range(end+10))
    clock = TerrainCurriculumClock(start_iteration := end-1, 96)
    for _ in range(95):
        assert clock.advance() is None
        assert clock.iteration == start_iteration
    assert clock.advance() == start_iteration
    assert clock.iteration == end and clock.probability == pmax
    assert TerrainCurriculumClock(end+20, 96).probability == pmax

    n = 16384
    origins = torch.tensor([[[0., -2., 0.], [0., 2., .005]]])
    terrain = SimpleNamespace(terrain_origins=origins,
                              terrain_levels=torch.zeros(n, dtype=torch.long),
                              terrain_types=torch.ones(n, dtype=torch.long),
                              env_origins=origins[0,1].repeat(n,1))
    env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain),
                          num_envs=n, device="cpu")
    assign_mixed_terrain(env, None, 0.)
    assert not terrain.terrain_types.any()
    assert torch.equal(terrain.env_origins, origins[0,0].repeat(n,1))
    ids = torch.arange(0, n, 2)
    assign_mixed_terrain(env, ids, 1.)
    assert (terrain.terrain_types[ids] == 1).all()
    assert (terrain.terrain_types[1::2] == 0).all()
    assert torch.equal(terrain.env_origins[ids], origins[0,1].repeat(len(ids),1))
    assert torch.equal(terrain.env_origins[1::2], origins[0,0].repeat(n//2,1))
    before = terrain.env_origins.clone()
    assign_mixed_terrain(env, torch.empty(0, dtype=torch.long), .5)
    assert torch.equal(before, terrain.env_origins)
    torch.manual_seed(42)
    for p in (.125, .25, .5):
        assign_mixed_terrain(env, None, p)
        actual = terrain.terrain_types.float().mean().item()
        assert abs(actual-p) < .02, (p, actual)
        assert torch.equal(terrain.env_origins, origins[0,terrain.terrain_types])
        print(f"target={p:.3f} | sampled={actual:.3f}")
    print("PASS: schedule, rollout clock/resume, full and partial reset, sampling")


if __name__ == "__main__":
    main()
