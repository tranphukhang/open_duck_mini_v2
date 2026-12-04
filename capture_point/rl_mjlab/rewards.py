from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .observations import gait_reference_contact, foot_contact

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def tracking_lin_vel(
    env: ModelBasedEnv,
    std: float = 0.05,
) -> torch.Tensor:

    actual = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, :2]

    error = (
        env.velocity_command - actual
    ).square().sum(dim=-1)

    return torch.exp(-error / std**2)


def gait_contact_matching(
    env: ModelBasedEnv,
) -> torch.Tensor:

    reference = gait_reference_contact(env) > 0.5
    actual = foot_contact(env) > 0.5

    mismatch_count = (
        actual != reference
    ).sum(dim=-1)

    return (
        1.0 - 1.5 * mismatch_count.float()
    ).clamp_min(-1.0)


def foot_width_penalty(
    env: ModelBasedEnv,
    min_width: float = 0.12,
) -> torch.Tensor:

    adapter = env.model_based_manager.adapter

    feet = env.sim.data.site_xpos[
        :, adapter.foot_site_ids, :
    ]

    quat = env.scene[ROBOT_NAME].data.root_link_quat_w

    w, x, y, z = quat.unbind(dim=-1)

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y.square() + z.square())

    normalizer = torch.sqrt(
        sin_yaw.square() + cos_yaw.square()
    ).clamp_min(1e-6)

    diff = feet[:, 0, :2] - feet[:, 1, :2]

    width = (
        -sin_yaw * diff[:, 0]
        + cos_yaw * diff[:, 1]
    ) / normalizer

    return (
        (min_width - width).clamp_min(0.0) / min_width
    ).square()


def ang_vel_xy(env: ModelBasedEnv) -> torch.Tensor:
    return mdp.base_ang_vel(env)[:, :2].square().sum(dim=-1)


def residual_l2(env: ModelBasedEnv) -> torch.Tensor:
    return env.action_manager.get_term(
        "residual_action"
    ).raw_action.square().sum(dim=-1)