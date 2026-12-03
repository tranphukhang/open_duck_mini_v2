from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def model_based_joint_position(env: ModelBasedEnv) -> torch.Tensor:
    return env.model_based_manager.q_mb


def velocity_command(env: ModelBasedEnv) -> torch.Tensor:
    return env.velocity_command


def gait_phase(env: ModelBasedEnv) -> torch.Tensor:
    phase = 2.0 * math.pi * env.gait_time / env.model_based_manager.config.period_phase
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)
