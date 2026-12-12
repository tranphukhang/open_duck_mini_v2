from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. SEPARATE VELOCITY TRACKING X / Y
# ==========================================================

def tracking_lin_vel_x(
    env: ModelBasedEnv,
    std: float = 0.03,
) -> torch.Tensor:
    """Track world-X CoM velocity at the end of the executed transition."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, 0]
    error = env.velocity_ref_next[:, 0] - actual
    return torch.exp(-error.square() / std**2)


def tracking_lin_vel_y(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:
    """Track world-Y CoM velocity, allowing natural lateral weight transfer."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, 1]
    error = env.velocity_ref_next[:, 1] - actual
    return torch.exp(-error.square() / std**2)

# ==========================================================
# 3. ACTION SMOOTHNESS
# ==========================================================

def action_rate_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """
    Penalize changes of all four requested actions
    after tanh and before physical parameter mapping.
    """

    term = env.action_manager.get_term(
        "adaptive_action"
    )

    delta = (
        term.requested_action
        - term.previous_requested_action
    )

    return delta.square().sum(dim=-1)


# ==========================================================
# 4. TERMINATION PENALTY
# ==========================================================

def termination_penalty(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """Penalize failures, excluding ordinary time-limit truncation."""

    return env.termination_manager.terminated.float()
