from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ============================================================
# 1. ADAPTIVE VELOCITY RAMP PARAMETERS
# ============================================================

# Same parameters as model_based/run_common.py.

RAMP_REF_VELOCITY = 0.1

RAMP_REF_CYCLES = 2.0

RAMP_MIN_CYCLES = 0.5


# ============================================================
# 2. COMMAND CONFIGURATION
# ============================================================

@dataclass(kw_only=True)
class SmoothVelocityCommandCfg(UniformVelocityCommandCfg):

    def build(
        self,
        env: ManagerBasedRlEnv,
    ) -> SmoothVelocityCommand:

        return SmoothVelocityCommand(self, env)


# ============================================================
# 3. SMOOTH VELOCITY COMMAND
# ============================================================

class SmoothVelocityCommand(UniformVelocityCommand):
    """World-frame velocity command with quintic interpolation."""

    cfg: SmoothVelocityCommandCfg

    def __init__(
        self,
        cfg: SmoothVelocityCommandCfg,
        env: ManagerBasedRlEnv,
    ) -> None:

        # This command is intended for the current
        # world-aligned Model-Based walking controller.

        if (
            cfg.rel_world_envs != 1.0
            or cfg.rel_forward_envs != 0.0
            or cfg.rel_standing_envs != 0.0
            or cfg.heading_command
            or cfg.init_velocity_prob != 0.0
        ):
            raise ValueError(
                "SmoothVelocityCommand requires "
                "world-frame velocity commands."
            )

        super().__init__(cfg, env)

        # Read gait period directly from Model-Based.

        self.period_phase = (
            env.model_based_manager.config.period_phase
        )

        # ----------------------------------------------------
        # 3.1. VELOCITY BUFFERS
        # ----------------------------------------------------

        self.target_velocity_w = torch.zeros_like(
            self.vel_command_w
        )

        self.start_velocity_w = torch.zeros_like(
            self.vel_command_w
        )

        # ----------------------------------------------------
        # 3.2. RAMP TIME BUFFERS
        # ----------------------------------------------------

        self.ramp_duration = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

        self.ramp_elapsed = torch.zeros_like(
            self.ramp_duration
        )

    # ========================================================
    # 4. SAMPLE NEW VELOCITY TARGETS
    # ========================================================

    @torch.no_grad()
    def _resample_command(
        self,
        env_ids: torch.Tensor,
    ) -> None:

        # Preserve the current interpolated velocity.

        start_w = self.vel_command_w[env_ids].clone()

        start_b = self.vel_command_b[env_ids].clone()

        # Use the original MJLab random command generator.

        super()._resample_command(env_ids)

        # Store the newly sampled velocity as the target.

        target_w = self.vel_command_w[env_ids].clone()

        self.target_velocity_w[env_ids] = target_w

        self.start_velocity_w[env_ids] = start_w

        # ----------------------------------------------------
        # 4.1. ADAPTIVE RAMP DURATION
        # ----------------------------------------------------

        delta_velocity = torch.linalg.vector_norm(
            target_w[:, :2] - start_w[:, :2],
            dim=-1,
        )

        ramp_cycles = torch.maximum(
            torch.full_like(
                delta_velocity,
                RAMP_MIN_CYCLES,
            ),
            RAMP_REF_CYCLES
            * delta_velocity
            / RAMP_REF_VELOCITY,
        )

        duration = (
            self.period_phase * ramp_cycles
        )

        # No interpolation is needed if the target
        # velocity has not changed.

        duration = torch.where(
            delta_velocity > 0.0,
            duration,
            torch.zeros_like(duration),
        )

        self.ramp_duration[env_ids] = duration

        self.ramp_elapsed[env_ids] = 0.0

        # ----------------------------------------------------
        # 4.2. RESTORE CURRENT VELOCITY
        # ----------------------------------------------------

        # The sampled target must not be applied immediately.

        self.vel_command_w[env_ids] = start_w

        self.vel_command_b[env_ids] = start_b

        # Keep all environments in world-frame mode.

        self.is_world_env[env_ids] = True
        self.is_forward_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_heading_env[env_ids] = False

    # ========================================================
    # 5. QUINTIC INTERPOLATION
    # ========================================================

    @torch.no_grad()
    def _update_command(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> None:

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        duration = self.ramp_duration[ids]

        elapsed = self.ramp_elapsed[ids]

        # Avoid division by zero.

        safe_duration = torch.where(
            duration > 0.0,
            duration,
            torch.ones_like(duration),
        )

        # Normalized interpolation time.

        s = torch.clamp(
            elapsed / safe_duration,
            min=0.0,
            max=1.0,
        )

        s = torch.where(
            duration > 0.0,
            s,
            torch.ones_like(s),
        )

        # Quintic smoothstep:
        #
        # sigma = 10*s^3 - 15*s^4 + 6*s^5

        sigma = (
            s**3
            * (10.0 + s * (-15.0 + 6.0 * s))
        ).unsqueeze(-1)

        start = self.start_velocity_w[ids]

        target = self.target_velocity_w[ids]

        velocity = (
            start + sigma * (target - start)
        )

        # Reach the exact target after interpolation.

        velocity = torch.where(
            (s >= 1.0).unsqueeze(-1),
            target,
            velocity,
        )

        # Update the smooth world-frame command.

        self.vel_command_w[ids] = velocity

        # Retain MJLab's world-to-body transformation.

        super()._update_command(env_ids)

    # ========================================================
    # 6. ADVANCE COMMAND TIME
    # ========================================================

    @torch.no_grad()
    def compute(
        self,
        dt: float | torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        # MJLab supports scalar dt and per-environment dt.
        #
        # After automatic reset:
        #   dt = 0 for reset environments.
        #   dt = control timestep for other environments.

        self.ramp_elapsed[ids] += dt

        # Retain MJLab's command timers, resampling,
        # metrics and command update mechanisms.

        super().compute(
            dt=dt,
            env_ids=env_ids,
        )

    # ========================================================
    # 7. RESET
    # ========================================================

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | slice | None,
    ) -> dict[str, float]:

        if not isinstance(env_ids, torch.Tensor):
            raise TypeError(
                "Expected tensor of reset environment IDs."
            )

        # Every reset environment starts from zero
        # reference velocity.

        self.vel_command_w[env_ids] = 0.0

        self.vel_command_b[env_ids] = 0.0

        self.start_velocity_w[env_ids] = 0.0

        self.target_velocity_w[env_ids] = 0.0

        self.ramp_duration[env_ids] = 0.0

        self.ramp_elapsed[env_ids] = 0.0

        # MJLab samples the next random target velocity
        # through the overridden _resample_command().

        return super().reset(env_ids)