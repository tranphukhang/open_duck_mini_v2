from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .robot_cfg import (
    ROBOT_NAME,
    COM_VEL_SENSOR_NAME,
)

from .observations import FOOT_CONTACT_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. TRACKING LINEAR VELOCITY XY
# ==========================================================

def tracking_lin_vel(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:

    # Actual whole-robot CoM velocity in world frame.
    actual = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, :2]

    # Reference velocity in world-parallel axes.
    reference = env.velocity_command

    error = (
        reference - actual
    ).square().sum(dim=-1)

    return torch.exp(
        -error / std**2
    )


# ==========================================================
# 2. TRACKING ANGULAR VELOCITY Z
# ==========================================================

def tracking_ang_vel_z(
    env: ModelBasedEnv,
    std: float = 0.5,
    reference: float = 0.0,
) -> torch.Tensor:

    robot = env.scene[ROBOT_NAME]

    # Angular velocity around the world Z axis.
    omega_z = robot.data.root_link_ang_vel_w[:, 2]

    error = (
        omega_z - reference
    ).square()

    return torch.exp(
        -error / std**2
    )


# ==========================================================
# 3. TRACKING HEIGHT
# ==========================================================

def tracking_height(
    env: ModelBasedEnv,
    std: float = 0.05,
    reference_height: float = 0.275,
) -> torch.Tensor:

    robot = env.scene[ROBOT_NAME]

    # Actual base height relative to environment origin.
    height = (
        robot.data.root_link_pos_w[:, 2]
        - env.scene.env_origins[:, 2]
    )

    error = (
        height - reference_height
    ).square()

    return torch.exp(
        -error / std**2
    )


# ==========================================================
# 4. LINEAR VELOCITY Z
# ==========================================================

def lin_vel_z(
    env: ModelBasedEnv,
) -> torch.Tensor:

    # Whole-robot CoM vertical velocity in world frame.
    velocity_z = env.scene[
        f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
    ].data[:, 2]

    return velocity_z.square()


# ==========================================================
# 5. ANGULAR VELOCITY XY
# ==========================================================

def ang_vel_xy(
    env: ModelBasedEnv,
) -> torch.Tensor:

    # Base angular velocity in body frame.
    omega_xy = mdp.base_ang_vel(env)[:, :2]

    return omega_xy.square().sum(dim=-1)


# ==========================================================
# 6. JOINT VELOCITY
# ==========================================================

def joint_vel_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:

    robot = env.scene[ROBOT_NAME]

    joint_ids = (
        env.model_based_manager.adapter.joint_ids
    )

    joint_vel = robot.data.joint_vel[
        :, joint_ids
    ]

    return joint_vel.square().sum(dim=-1)


# ==========================================================
# 7. ACTION SMOOTHNESS
# ==========================================================

def action_rate_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:

    term = env.action_manager.get_term(
        "adaptive_action"
    )

    # Both actions are after tanh and before mapping.
    current_action = term.requested_action

    previous_action = (
        term.previous_requested_action
    )

    action_delta = (
        current_action - previous_action
    )

    return action_delta.square().sum(dim=-1)


# ==========================================================
# 8. FEET SLIDE
# ==========================================================

def feet_slide(
    env: ModelBasedEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:

    robot = env.scene[asset_cfg.name]

    sensor = env.scene[
        FOOT_CONTACT_SENSOR_NAME
    ]

    found = sensor.data.found

    if found is None:
        raise RuntimeError(
            "Foot contact sensor requires the 'found' field."
        )

    # Contact states ordered as [Left, Right].
    contacts = (
        found[:, env.foot_contact_ids] > 0
    )

    # Actual foot-site linear velocity in world frame.
    #
    # Shape: (num_envs, 2, 2)
    # Feet: Left, Right
    # Components: vx, vy
    foot_vel_xy = robot.data.site_lin_vel_w[
        :, asset_cfg.site_ids, :2
    ]

    # L2 norm, not squared L2 norm.
    foot_speed_xy = torch.linalg.vector_norm(
        foot_vel_xy,
        dim=-1,
    )

    # Penalize horizontal motion only for contacting feet.
    penalty = (
        foot_speed_xy
        * contacts.to(dtype=foot_speed_xy.dtype)
    )

    return penalty.sum(dim=-1)