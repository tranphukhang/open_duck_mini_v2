from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..env import ModelBasedEnv


def gait_phase(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Gait phase synchronized with Model-Based.

    Shape: (num_envs, 2)
    """

    period = env.model_based_manager.config.period_phase

    phase = (
        2.0 * math.pi
        * env.gait_time
        / period
    )

    return torch.stack(
        (
            torch.sin(phase),
            torch.cos(phase),
        ),
        dim=-1,
    )