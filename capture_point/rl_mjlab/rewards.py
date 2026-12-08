from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .observations import actual_foot_contacts

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. VELOCITY TRACKING
# ==========================================================

def tracking_lin_vel(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:

    """Whole-robot CoM horizontal velocity tracking in world axes."""

    actual = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, :2]

    error = (
        env.velocity_command - actual
    ).square().sum(dim=-1)

    return torch.exp(-error / std**2)


# ==========================================================
# 2. GAIT CONTACT MATCHING
# ==========================================================

def gait_contact_score(
    contact_actual: torch.Tensor,
    contact_ref: torch.Tensor,
) -> torch.Tensor:

    """
    Both correct: +1.0
    One wrong:    -0.5
    Both wrong:   -1.0
    """

    if (
        contact_actual.shape != contact_ref.shape
        or contact_ref.ndim != 2
        or contact_ref.shape[1] != 2
    ):
        raise ValueError(
            "Contact tensors must have shape (num_envs, 2)."
        )

    mismatch = (
        (contact_actual > 0.5)
        != (contact_ref > 0.5)
    ).sum(dim=1)

    return (
        1.0 - 1.5 * mismatch.float()
    ).clamp_min(-1.0)


def gait_contact_matching(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """Compare executed reference contacts with contacts after physics."""

    output = env.model_based_manager.output

    if output is None:
        raise RuntimeError(
            "Gait reward requires a Model-Based output."
        )

    contact_ref = output.contact
    contact_actual = actual_foot_contacts(env)

    reward = gait_contact_score(
        contact_actual,
        contact_ref,
    )

    reference = contact_ref.bool()
    actual = contact_actual.bool()

    exact = (actual == reference).all(dim=1)

    ss = reference.sum(dim=1) == 1
    ds = reference.sum(dim=1) == 2

    def masked_rate(mask, condition):

        return (
            (mask & condition).float().sum()
            / mask.float().sum().clamp_min(1.0)
        )

    logs = env.extras.get("log")

    if isinstance(logs, dict):

        logs["Metrics/gait_exact_match_rate"] = (
            exact.float().mean()
        )

        logs["Metrics/gait_ss_match_rate"] = (
            masked_rate(ss, exact)
        )

        logs["Metrics/gait_ds_match_rate"] = (
            masked_rate(ds, exact)
        )

        logs["Metrics/gait_ss_double_contact_rate"] = (
            masked_rate(ss, actual.all(dim=1))
        )

    return reward


# ==========================================================
# 3. ACTION SMOOTHNESS
# ==========================================================

def action_rate_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """
    Penalize changes of all three requested actions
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


# ==========================================================
# 5. CAPTURE POINT STEP LIMIT PENALTY
# ==========================================================

def cp_step_limit(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """
    Penalize the normalized CP correction exceeding
    the configured step limits.

    The correction is evaluated after dead-zone
    and before saturation.

    No penalty is applied when:
        - CP correction is within the step limits.
        - Footstep adjustment is not allowed.
    """

    manager = env.model_based_manager
    output = manager.output

    if output is None:
        raise RuntimeError(
            "CP step limit reward requires a Model-Based output."
        )

    # CP correction after dead-zone, before saturation.
    correction = output.cp_deadzone

    # Step limits for X and Y, in metres.
    limit = correction.new_tensor(
        manager.config.step_limit
    )

    # Evaluate only ticks with an allowed landing adjustment.
    allowed = output.cp_adjust_allowed

    correction = torch.where(
        allowed[:, None],
        correction,
        torch.zeros_like(correction),
    )

    # Normalized excess beyond the feasible correction range.
    excess = torch.clamp(
        correction.abs() / limit - 1.0,
        min=0.0,
    )

    # Sum squared violations along X and Y.
    penalty = excess.square().sum(dim=-1)

    return penalty