from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..env import ModelBasedEnv


def model_based_joint_position(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Nominal joint position after load compensation.

    Shape: (num_envs, 10)
    Unit: rad
    """

    return env.model_based_manager.q_mb


def velocity_command(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Velocity reference used by the Model-Based controller.

    Shape: (num_envs, 2)
    Unit: m/s
    Frame: world-aligned planning frame
    """

    return env.velocity_command