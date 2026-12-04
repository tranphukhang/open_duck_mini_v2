from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env import ModelBasedEnv


FOOT_CONTACT_SENSOR_NAME = "feet_contact"


def com_position_error(env: ModelBasedEnv) -> torch.Tensor:
    # Measured minus planned CoM, same t_k and {P} frame used by CP.
    return env.model_based_manager.controller.com_position_error


def com_velocity_error(env: ModelBasedEnv) -> torch.Tensor:
    return env.model_based_manager.controller.com_velocity_error


def velocity_command(env: ModelBasedEnv) -> torch.Tensor:
    return env.velocity_command


def gait_phase(env: ModelBasedEnv) -> torch.Tensor:
    phase = 2.0 * math.pi * env.gait_time / env.model_based_manager.config.period_phase
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)


def previous_applied_action(env: ModelBasedEnv) -> torch.Tensor:
    # When constructing observation o_k, applied_action stores a_(k-1).
    # previous_applied_action on the term itself is a_(k-2) at this time.
    return env.action_manager.get_term("adaptive_action").applied_action


def gait_reference_contact(env: ModelBasedEnv) -> torch.Tensor:
    controller = env.model_based_manager.controller
    # Current planned contacts at t_k; not measured contacts.
    if controller.contact is None:
        return env.velocity_command.new_ones((env.num_envs, 2))
    return controller.contact.float()


def foot_contact(env: ModelBasedEnv) -> torch.Tensor:
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    found = sensor.data.found[:, env.foot_contact_ids]
    return (found > 0).float()


def foot_air_time(env: ModelBasedEnv) -> torch.Tensor:
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    return sensor.data.current_air_time[:, env.foot_contact_ids]
