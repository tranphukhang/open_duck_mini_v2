import torch

from .config import BaselineConfig


class VelocityCommand:
    def __init__(self, cfg: BaselineConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.ramp_ticks = cfg.ramp_ticks

        # One ramp state per environment: [vx, vy, wz]
        self.start = torch.zeros(
            (num_envs, 3), device=self.device, dtype=self.dtype
        )
        self.target = torch.zeros_like(self.start)

        self.elapsed = torch.full(
            (num_envs,), self.ramp_ticks,
            device=self.device, dtype=torch.long
        )

    def _indices(self, env_ids=None):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    def reset(self, env_ids=None):
        ids = self._indices(env_ids)
        self.start[ids] = 0.0
        self.target[ids] = 0.0
        self.elapsed[ids] = self.ramp_ticks

    def current(self):
        """Current reference velocity: [num_envs, 3]."""
        if self.ramp_ticks == 0:
            return self.target.clone()

        alpha = self.elapsed.to(self.dtype) / self.ramp_ticks
        alpha = alpha.clamp(0.0, 1.0).unsqueeze(-1)

        return self.start + alpha * (self.target - self.start)

    def set_target(self, target, env_ids=None):
        """Update requested velocities without restarting unchanged ramps."""
        ids = self._indices(env_ids)
        target = torch.as_tensor(
            target, device=self.device, dtype=self.dtype
        )

        if target.shape != (ids.numel(), 3):
            raise ValueError("Expected target shape [num_selected_envs, 3]")

        current = self.current()[ids]
        changed = (target != self.target[ids]).any(dim=-1)

        self.start[ids] = torch.where(
            changed.unsqueeze(-1), current, self.start[ids]
        )
        self.elapsed[ids] = torch.where(
            changed, torch.zeros_like(self.elapsed[ids]),
            self.elapsed[ids]
        )
        self.target[ids] = target

    def preview(self, num_ticks: int):
        """Reference from k to k+num_ticks, shape [N, H+1, 3]."""
        if num_ticks < 0:
            raise ValueError("num_ticks must be nonnegative")

        if self.ramp_ticks == 0:
            return self.target[:, None, :].expand(
                -1, num_ticks + 1, -1
            ).clone()

        offsets = torch.arange(num_ticks + 1, device=self.device)
        ticks = self.elapsed[:, None] + offsets[None, :]
        alpha = (ticks.to(self.dtype) / self.ramp_ticks).clamp(0.0, 1.0)

        return self.start[:, None, :] + alpha[:, :, None] * (
            self.target - self.start
        )[:, None, :]

    def stop_signals(self):
        """Return stop request and completed velocity ramp."""
        stop_requested = (self.target == 0.0).all(dim=-1)
        ramp_finished = self.elapsed >= self.ramp_ticks
        stopped = stop_requested & ramp_finished
        return stop_requested, stopped

    def advance(self):
        """Advance one control tick, called after controller evaluation."""
        self.elapsed.add_(1).clamp_(max=self.ramp_ticks)