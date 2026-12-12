from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .adaptive_action import STEP_TICKS_MIN, STEP_TICKS_MAX

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. SEPARATE VELOCITY TRACKING X / Y
# ==========================================================

def tracking_lin_vel_x(
    env: ModelBasedEnv,
    std: float = 0.05,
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
# 2. CAPTURE POINT CONSTRAINT VIOLATIONS
# ==========================================================

def cp_constraint_violations(output):
    """Return eligible mask, width violation (B,), CP excess (B,2), in m.

    Use the executed controller tick, not the next prepared observation.
    CP excess is measured after the dead-zone and before step saturation.
    Width violation is measured after step saturation and before width clamp.
    """
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")

    eligible = output.cp_adjust_allowed.bool() & output.valid.bool()
    width = torch.where(
        eligible, output.cp_width_violation,
        torch.zeros_like(output.cp_width_violation),
    )
    excess = output.cp_deadzone - output.cp_limited
    excess = torch.where(
        eligible[:, None], excess, torch.zeros_like(excess),
    )
    return eligible, width, excess


def step_width_violation_l2(
    env: ModelBasedEnv,
    scale: float = 0.01,
) -> torch.Tensor:
    """Squared normalized pre-clamp width violation; nonnegative cost."""
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    _, width, _ = cp_constraint_violations(env.model_based_manager.output)
    return (width / scale).square()


def cp_step_limit_violation_l2(
    env: ModelBasedEnv,
    scale: float = 0.01,
) -> torch.Tensor:
    """Sum of squared normalized excess CP corrections in X and Y."""
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    _, _, excess = cp_constraint_violations(env.model_based_manager.output)
    return (excess / scale).square().sum(dim=-1)


# ==========================================================
# 3. APPLIED STEP DURATION AND BASE ANGULAR VELOCITY
# ==========================================================

def step_duration_reward(env: ModelBasedEnv) -> torch.Tensor:
    """Prefer longer applied steps; return a reward rate in [0, 1].

    Evaluate every control tick, including ticks when timing cannot change.
    RewardManager integrates the rate using dt. Never use requested timing.
    """
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")

    ticks = output.step_ticks.float()
    score = ((ticks - STEP_TICKS_MIN) /
             (STEP_TICKS_MAX - STEP_TICKS_MIN)).clamp(0.0, 1.0)
    return torch.where(output.valid.bool(), score, torch.zeros_like(score))


def base_ang_vel_l2(env: ModelBasedEnv) -> torch.Tensor:
    """Squared body-frame angular velocity around X/Y/Z (rad/s)^2."""
    omega = env.scene[f"{ROBOT_NAME}/imu_ang_vel"].data
    # Same gyro as the existing actor observation. Do not differentiate Euler
    # angles. Reject nonfinite rows; termination handles invalid robot states.
    finite = torch.isfinite(omega).all(dim=1)
    safe = torch.where(finite[:, None], omega, 0.0)
    return safe.square().sum(dim=1)


# ==========================================================
# 4. ACTION SMOOTHNESS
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
# 5. TERMINATION PENALTY
# ==========================================================

def termination_penalty(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """Penalize failures, excluding ordinary time-limit truncation."""

    return env.termination_manager.terminated.float()
