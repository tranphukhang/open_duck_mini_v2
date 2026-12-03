from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def invalid_model_based(env: ModelBasedEnv) -> torch.Tensor:
    output = env.model_based_manager.output
    if output is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return ~output.valid
