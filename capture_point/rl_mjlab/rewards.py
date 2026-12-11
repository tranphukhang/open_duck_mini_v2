from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. VELOCITY TRACKING
# ==========================================================

def tracking_lin_vel(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:

    """Track horizontal CoM velocity against the executed preview at t_(k+1).

    The reference was cached before physics and is not a resampled command.
    MJLab evaluates this reward after physics, before auto-reset.
    """

    actual = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, :2]

    error = (
        env.velocity_ref_next - actual
    ).square().sum(dim=-1)

    return torch.exp(-error / std**2)


# ==========================================================
# 2. ACTION SMOOTHNESS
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
# 3. TERMINATION PENALTY
# ==========================================================

def termination_penalty(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """Penalize failures, excluding ordinary time-limit truncation."""

    return env.termination_manager.terminated.float()
