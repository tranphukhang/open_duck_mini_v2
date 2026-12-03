from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..robot_cfg import (
    ROBOT_NAME,
    COM_VEL_SENSOR_NAME,
)

if TYPE_CHECKING:
    from ..env import ModelBasedEnv


def tracking_lin_vel(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:
    """Reward tracking the horizontal CoM velocity.

    Reference and measured velocities are expressed
    in the world-aligned planning frame.

    Output shape: (num_envs,)
    """

    # Smoothed velocity reference used by Model-Based.

    velocity_ref = env.velocity_command

    # Actual whole-robot CoM velocity in world frame.

    velocity_actual = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, :2]

    # Squared horizontal velocity tracking error.

    velocity_error = torch.sum(
        torch.square(
            velocity_ref - velocity_actual
        ),
        dim=-1,
    )

    # Exponential tracking reward.

    return torch.exp(
        -velocity_error / std**2
    )