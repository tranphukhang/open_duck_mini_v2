from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def tracking_lin_vel(env: ModelBasedEnv, std: float = 0.1) -> torch.Tensor:
    # Both command and CoM velocity are in world-parallel axes.
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, :2]
    error = (env.velocity_command - actual).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def ang_vel_xy(env: ModelBasedEnv) -> torch.Tensor:
    return mdp.base_ang_vel(env)[:, :2].square().sum(dim=-1)


def ang_vel_z(env: ModelBasedEnv) -> torch.Tensor:
    # Reference yaw rate = 0; body-frame omega_z penalty.
    return mdp.base_ang_vel(env)[:, 2].square()


def joint_torques_l2(env: ModelBasedEnv) -> torch.Tensor:
    # Actual generalized joint torque from the actuator transmission,
    # NOT q_cmd, predicted gravity torque or a position-control target.
    robot = env.scene[ROBOT_NAME]
    ids = env.model_based_manager.adapter.joint_ids
    return robot.data.qfrc_actuator[:, ids].square().sum(dim=-1)


def action_rate_l2(env: ModelBasedEnv) -> torch.Tensor:
    # Raw Gaussian samples before AdaptiveAction clipping and height latching.
    # Requires wrapper clip_actions=None (as in agent_cfg.py).
    return (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=-1)
