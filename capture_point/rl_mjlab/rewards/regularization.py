from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp

if TYPE_CHECKING:
    from ..env import ModelBasedEnv


# ============================================================
# 1. BODY ANGULAR VELOCITY PENALTY
# ============================================================

def ang_vel_xy(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Penalize roll and pitch angular velocities.

    Angular velocity is expressed in the body frame.

    Output shape: (num_envs,)
    """

    angular_velocity = mdp.base_ang_vel(env)

    return torch.sum(
        torch.square(
            angular_velocity[:, :2]
        ),
        dim=-1,
    )


# ============================================================
# 2. RESIDUAL ACTION PENALTY
# ============================================================

def residual_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Penalize excessive residual policy actions.

    The nominal Model-Based joint commands
    are not penalized.

    Output shape: (num_envs,)
    """

    action = env.action_manager.get_term(
        "residual_action"
    ).raw_action

    return torch.sum(
        torch.square(action),
        dim=-1,
    )