from __future__ import annotations

import torch
from mjlab.envs import mdp
from typing import TYPE_CHECKING
from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def tracking_lin_vel(env: ModelBasedEnv, std: float = 0.1) -> torch.Tensor:
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, :2]
    error = (env.velocity_command - actual).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def ang_vel_xy(env: ModelBasedEnv) -> torch.Tensor:
    return mdp.base_ang_vel(env)[:, :2].square().sum(dim=-1)


def residual_l2(env: ModelBasedEnv) -> torch.Tensor:
    return env.action_manager.get_term("residual_action").raw_action.square().sum(dim=-1)
