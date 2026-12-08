from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .observations import actual_foot_contacts

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def tracking_lin_vel(env: ModelBasedEnv, std: float = 0.1) -> torch.Tensor:
    """Whole-robot CoM horizontal velocity tracking in world axes."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, :2]
    error = (env.velocity_command - actual).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def gait_contact_score(contact_actual: torch.Tensor, contact_ref: torch.Tensor) -> torch.Tensor:
    """Both correct: +1; one wrong: -0.5; both wrong: -1."""
    if (contact_actual.shape != contact_ref.shape
            or contact_ref.ndim != 2 or contact_ref.shape[1] != 2):
        raise ValueError("Contact tensors must have shape (num_envs, 2).")
    mismatch = ((contact_actual > 0.5) != (contact_ref > 0.5)).sum(dim=1)
    return (1.0 - 1.5 * mismatch.float()).clamp_min(-1.0)


def gait_contact_matching(env: ModelBasedEnv) -> torch.Tensor:
    """Compare the executed tick's reference with contacts after physics."""
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Gait reward requires a Model-Based output.")
    contact_ref = output.contact
    contact_actual = actual_foot_contacts(env)
    reward = gait_contact_score(contact_actual, contact_ref)

    reference = contact_ref.bool()
    actual = contact_actual.bool()
    exact = (actual == reference).all(dim=1)
    ss = reference.sum(dim=1) == 1
    ds = reference.sum(dim=1) == 2

    def masked_rate(mask, condition):
        return (mask & condition).float().sum() / mask.float().sum().clamp_min(1.0)

    logs = env.extras.get("log")
    if isinstance(logs, dict):
        logs["Metrics/gait_exact_match_rate"] = exact.float().mean()
        logs["Metrics/gait_ss_match_rate"] = masked_rate(ss, exact)
        logs["Metrics/gait_ds_match_rate"] = masked_rate(ds, exact)
        logs["Metrics/gait_ss_double_contact_rate"] = masked_rate(ss, actual.all(dim=1))
    return reward


def action_rate_l2(env: ModelBasedEnv) -> torch.Tensor:
    """Smooth all three requested actions after tanh; first tick reset is zero."""
    term = env.action_manager.get_term("adaptive_action")
    delta = term.requested_action - term.previous_requested_action
    return delta.square().sum(dim=-1)


def termination_penalty(env: ModelBasedEnv) -> torch.Tensor:
    """Failures only, not ordinary time-limit truncation."""
    return env.termination_manager.terminated.float()
