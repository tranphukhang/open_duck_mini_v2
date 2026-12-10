from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand, UniformVelocityCommandCfg,
)

from ..model_based.velocity_preview import VelocityPreview

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

RAMP_REF_VELOCITY = 0.1
RAMP_REF_CYCLES = 2.0
RAMP_MIN_CYCLES = 0.5


@dataclass(kw_only=True)
class SmoothVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env: ManagerBasedRlEnv) -> SmoothVelocityCommand:
        return SmoothVelocityCommand(self, env)


class SmoothVelocityCommand(UniformVelocityCommand):
    """World-frame command with adaptive quintic interpolation."""
    cfg: SmoothVelocityCommandCfg

    def __init__(self, cfg, env):
        if (cfg.rel_world_envs != 1.0 or cfg.rel_forward_envs != 0.0
                or cfg.rel_standing_envs != 0.0 or cfg.heading_command
                or cfg.init_velocity_prob != 0.0):
            raise ValueError("SmoothVelocityCommand requires world-frame commands.")
        super().__init__(cfg, env)
        self.period_phase = env.model_based_manager.config.period_phase
        self.target_velocity_w = torch.zeros_like(self.vel_command_w)
        self.start_velocity_w = torch.zeros_like(self.vel_command_w)
        self.ramp_duration = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ramp_elapsed = torch.zeros_like(self.ramp_duration)

    @torch.no_grad()
    def _resample_command(self, env_ids):
        start_w = self.vel_command_w[env_ids].clone()
        start_b = self.vel_command_b[env_ids].clone()
        super()._resample_command(env_ids)
        target_w = self.vel_command_w[env_ids].clone()
        self.target_velocity_w[env_ids] = target_w
        self.start_velocity_w[env_ids] = start_w
        delta = torch.linalg.vector_norm(target_w[:, :2] - start_w[:, :2], dim=-1)
        cycles = (RAMP_REF_CYCLES * delta / RAMP_REF_VELOCITY).clamp_min(RAMP_MIN_CYCLES)
        duration = self.period_phase * cycles
        self.ramp_duration[env_ids] = torch.where(delta > 0.0, duration, 0.0)
        self.ramp_elapsed[env_ids] = 0.0
        self.vel_command_w[env_ids] = start_w
        self.vel_command_b[env_ids] = start_b
        self.is_world_env[env_ids] = True
        self.is_forward_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_heading_env[env_ids] = False

    @torch.no_grad()
    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        duration = self.ramp_duration[ids]
        safe_duration = torch.where(duration > 0.0, duration, 1.0)
        s = (self.ramp_elapsed[ids] / safe_duration).clamp(0.0, 1.0)
        s = torch.where(duration > 0.0, s, 1.0)
        sigma = (s**3 * (10.0 + s * (-15.0 + 6.0 * s))).unsqueeze(-1)
        start, target = self.start_velocity_w[ids], self.target_velocity_w[ids]
        velocity = start + sigma * (target - start)
        self.vel_command_w[ids] = torch.where((s >= 1.0).unsqueeze(-1), target, velocity)
        super()._update_command(env_ids)

    @torch.no_grad()
    def get_velocity_preview(self) -> VelocityPreview:
        """Snapshot of the known horizontal command at the current tick."""
        return VelocityPreview.from_ramp(
            self.start_velocity_w[:, :2],
            self.target_velocity_w[:, :2],
            self.ramp_elapsed,
            self.ramp_duration,
        )

    @torch.no_grad()
    def compute(self, dt, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ramp_elapsed[ids] += dt
        super().compute(dt=dt, env_ids=env_ids)

    @torch.no_grad()
    def reset(self, env_ids):
        if not isinstance(env_ids, torch.Tensor):
            raise TypeError("Expected tensor of reset environment IDs.")
        self.vel_command_w[env_ids] = 0.0
        self.vel_command_b[env_ids] = 0.0
        self.start_velocity_w[env_ids] = 0.0
        self.target_velocity_w[env_ids] = 0.0
        self.ramp_duration[env_ids] = 0.0
        self.ramp_elapsed[env_ids] = 0.0
        return super().reset(env_ids)
