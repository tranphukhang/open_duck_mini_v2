from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .observations import actual_foot_contacts

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. SEPARATE VELOCITY TRACKING X / Y
# ==========================================================

def tracking_lin_vel(env: ModelBasedEnv, std: float = 0.1) -> torch.Tensor:
    """World-XY CoM velocity tracking, with the executed transition's reference."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, :2]
    error = (env.velocity_ref_next - actual).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def gait_contact_score(contact_actual: torch.Tensor, contact_ref: torch.Tensor) -> torch.Tensor:
    """Both correct: +1; one wrong: -0.5; both wrong: -1 (old CP reward)."""
    if (contact_actual.shape != contact_ref.shape
            or contact_ref.ndim != 2 or contact_ref.shape[1] != 2):
        raise ValueError("Contact tensors must have shape (num_envs, 2).")
    mismatch = ((contact_actual > 0.5) != (contact_ref > 0.5)).sum(dim=1)
    return (1.0 - 1.5 * mismatch.float()).clamp_min(-1.0)


def gait_contact_matching(env: ModelBasedEnv) -> torch.Tensor:
    """Use executed planned contact and sensed contact before auto-reset."""
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Gait reward requires executed Model-Based output")
    actual = actual_foot_contacts(env)
    reference = output.contact
    score = gait_contact_score(actual, reference)
    if getattr(env, "_cp_collect_diagnostics", False):
        # Snapshot diagnostics before MJLab's partial auto-reset. These values
        # are NOT terms in the reward and do not modify the returned score.
        with torch.no_grad():
            actual_b, ref_b = actual.bool(), reference.bool()
            exact = (actual_b == ref_b).all(dim=1)
            ss = ref_b.sum(dim=1) == 1
            ds = ref_b.sum(dim=1) == 2
            forces = env.scene[ROBOT_NAME].data.actuator_force
            env._cp_tick_diagnostics = torch.stack((
                action_rate_l2(env).sum(),
                forces.square().sum(),
                base_ang_vel_l2(env).sum(),
                exact.float().sum(),
                (ss & exact).float().sum(), ss.float().sum(),
                (ds & exact).float().sum(), ds.float().sum(),
                (ss & actual_b.all(dim=1)).float().sum(),
            ))
    return score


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


def step_width_violation_binary(env: ModelBasedEnv) -> torch.Tensor:
    """One for a planned landing that requires minimum-width clamping.

    Evaluate the candidate after CP step saturation, before width clamp.
    No adjustment-window/validity mask, tolerance, or magnitude weighting.
    """
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")
    return (output.cp_width_violation_unmasked > 0.0).float()


def cp_step_limit_violation_binary(env: ModelBasedEnv) -> torch.Tensor:
    """One if either CP correction axis exceeds its configured limit.

    Compare the post-dead-zone requested correction to its saturated value.
    Count either/both axes as one event; no mask or numerical tolerance.
    """
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")
    excess = (output.cp_deadzone - output.cp_limited).abs()
    return (excess > 0.0).any(dim=-1).float()


# ==========================================================
# 3. BASE ANGULAR VELOCITY
# ==========================================================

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
    Squared changes of both requested actions after tanh and before
    physical parameter mapping; also used for rollout diagnostics.
    AdaptiveAction makes the first tick after reset contribute zero.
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
