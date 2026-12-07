from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env import ModelBasedEnv


FOOT_CONTACT_SENSOR_NAME = "feet_contact"


def velocity_command(
    env: ModelBasedEnv,
) -> torch.Tensor:

    return env.velocity_command


def swing_phase(
    env: ModelBasedEnv,
) -> torch.Tensor:

    return (
        env.model_based_manager.swing_phase
    )


def planned_footholds(
    env: ModelBasedEnv,
) -> torch.Tensor:

    return (
        env.model_based_manager.planned_footholds_b
    )


def actual_foot_positions(
    env: ModelBasedEnv,
) -> torch.Tensor:

    return (
        env.model_based_manager.actual_foot_positions_b
    )


def reference_foot_positions(
    env: ModelBasedEnv,
) -> torch.Tensor:

    return (
        env.model_based_manager.reference_foot_positions_b
    )


def previous_applied_action(
    env: ModelBasedEnv,
) -> torch.Tensor:

    # At observation time t_k, applied_action
    # stores the parameters applied at t_(k-1).

    return env.action_manager.get_term(
        "adaptive_action"
    ).applied_action