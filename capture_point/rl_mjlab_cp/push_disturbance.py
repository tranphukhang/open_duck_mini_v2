"""One independently sampled horizontal force pulse per training episode.

The base body's xfrc_applied slot is reserved for this disturbance. No other
writer may use that slot concurrently. All other bodies and qfrc_applied
are untouched. Timing is counted in physics steps, not policy steps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class RandomPushCfg:
    force_nominal: float = 2.0
    duration_nominal: float = 0.12
    randomization: float = 0.20
    start_time_range: tuple[float, float] = (5.0, 10.0)

    @property
    def force_range(self):
        return (self.force_nominal * (1.0 - self.randomization),
                self.force_nominal * (1.0 + self.randomization))

    @property
    def duration_range(self):
        return (self.duration_nominal * (1.0 - self.randomization),
                self.duration_nominal * (1.0 + self.randomization))


class RandomPushDisturbance:
    """Batched pulse scheduler and equivalent wrench at the base-body CoM."""

    def __init__(self, env, cfg: RandomPushCfg):
        self.env = env
        self.cfg = cfg
        self.dt = float(env.physics_dt)
        self.decimation = int(env.cfg.decimation)
        self.substep = 0
        if self.decimation < 1:
            raise ValueError("decimation must be positive")
        self.base_id = env.model_based_manager.adapter.base_id
        self.device = torch.device(env.device)
        self.num_envs = env.num_envs
        if not (self.dt > 0 and cfg.force_nominal > 0 and cfg.duration_nominal > 0
                and 0 <= cfg.randomization < 1
                and 0 <= cfg.start_time_range[0] <= cfg.start_time_range[1]):
            raise ValueError("Invalid random push configuration")

        def tick_bounds(bounds):
            # Tolerance avoids excluding exact integer endpoints due to float error.
            lo = math.ceil(bounds[0] / self.dt - 1e-8)
            hi = math.floor(bounds[1] / self.dt + 1e-8)
            if lo > hi:
                raise ValueError("Push interval contains no physics ticks")
            return lo, hi

        self.start_bounds = tick_bounds(cfg.start_time_range)
        self.duration_bounds = tick_bounds(cfg.duration_range)
        if self.duration_bounds[0] < 1:
            raise ValueError("Push must last at least one physics tick")
        if (self.start_bounds[1] + self.duration_bounds[1]) * self.dt > env.cfg.episode_length_s + 1e-8:
            raise ValueError("Push may extend beyond the episode time limit")
        n = self.num_envs
        self.ids = torch.arange(n, device=self.device)
        self.age = torch.zeros(n, dtype=torch.long, device=self.device)
        self.start = torch.zeros_like(self.age)
        self.duration = torch.zeros_like(self.age)
        self.force = torch.zeros((n, 3), device=self.device)
        self.armed = torch.zeros(n, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = self.ids if env_ids is None else env_ids
        n = len(ids)
        lo, hi = self.start_bounds
        self.start[ids] = torch.randint(lo, hi + 1, (n,), device=self.device)
        lo, hi = self.duration_bounds
        self.duration[ids] = torch.randint(lo, hi + 1, (n,), device=self.device)
        lo, hi = self.cfg.force_range
        magnitude = lo + (hi - lo) * torch.rand(n, device=self.device)
        angle = 2.0 * math.pi * torch.rand(n, device=self.device)
        self.force[ids] = torch.stack((magnitude * angle.cos(),
                                       magnitude * angle.sin(),
                                       torch.zeros_like(magnitude)), dim=1)
        self.age[ids] = 0
        self.armed[ids] = True
        self.env.sim.data.xfrc_applied[ids, self.base_id, :] = 0.0

    @torch.no_grad()
    def begin_control_tick(self):
        self.substep = 0

    @torch.no_grad()
    def apply_substep(self):
        """Called exactly once before each physics step by AdaptiveAction."""
        if self.substep >= self.decimation:
            raise RuntimeError("Too many random push physics substeps")
        age = self.age + self.substep
        end = self.start + self.duration
        active = self.armed & (age >= self.start) & (age < end)
        f = torch.where(active[:, None], self.force, 0.0)
        data = self.env.sim.data
        # xfrc_applied force acts at the base-body inertial CoM (xipos).
        # Shift the application point to the robot subtree CoM, as mj_applyFT
        # does in model_based/run.py. Derived positions may lag by one substep
        # in MJLab; no extra sim.forward() is inserted in the decimation loop.
        offset = data.subtree_com[:, self.base_id, :] - data.xipos[:, self.base_id, :]
        offset = torch.where(active[:, None], offset, 0.0)
        torque = torch.cross(offset, f, dim=-1)
        data.xfrc_applied[:, self.base_id, :3] = f
        data.xfrc_applied[:, self.base_id, 3:] = torque

        self.substep += 1

    @torch.no_grad()
    def end_control_tick(self):
        """Clear expired wrench immediately after the final physics substep.

        Also handles a pulse ending exactly at a control-tick boundary.
        The next apply_substep refreshes the wrench for ongoing pulses.
        """
        if self.substep != self.decimation:
            raise RuntimeError("Unexpected number of random push physics substeps")
        self.age.add_(self.decimation)
        self.armed.logical_and_(self.age < self.start + self.duration)
        slot = self.env.sim.data.xfrc_applied[:, self.base_id, :]
        slot.copy_(torch.where(self.armed[:, None], slot, 0.0))
