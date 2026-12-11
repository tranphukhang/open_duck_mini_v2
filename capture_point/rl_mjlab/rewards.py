from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .adaptive_action import (
    CP_GAIN_NOMINAL, SWING_HEIGHT_NOMINAL, STEP_TICKS_NOMINAL,
    map_parameters, normalize_parameters,
)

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
# 2. NOMINAL PHYSICAL PARAMETER REGULARIZATION
# ==========================================================

def nominal_parameter_l2(env: ModelBasedEnv) -> torch.Tensor:
    """Mean squared deviation of mapped REQUESTED physical parameters.

    Use the same mapping as AdaptiveAction, including integer step ticks.
    Evaluate before update gates (not the held/applied controller parameters).
    Renormalize mapped parameters by their half-ranges to remove units.
    """
    action = env.action_manager.get_term("adaptive_action").requested_action
    gain, height, step_ticks = map_parameters(action)
    mapped = normalize_parameters(gain, height, step_ticks)

    gain_nom = gain.new_tensor(CP_GAIN_NOMINAL).expand_as(gain)
    height_nom = torch.full_like(height, SWING_HEIGHT_NOMINAL)
    ticks_nom = torch.full_like(step_ticks, STEP_TICKS_NOMINAL)
    nominal = normalize_parameters(gain_nom, height_nom, ticks_nom)
    return (mapped - nominal).square().mean(dim=-1)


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
