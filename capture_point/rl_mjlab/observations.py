from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env import ModelBasedEnv


FOOT_CONTACT_SENSOR_NAME = "feet_contact"


def model_based_joint_position(env: ModelBasedEnv) -> torch.Tensor:
    return env.model_based_manager.q_mb


def velocity_command(env: ModelBasedEnv) -> torch.Tensor:
    return env.velocity_command


def gait_phase(env: ModelBasedEnv) -> torch.Tensor:
    phase = (
        2.0 * math.pi * env.gait_time
        / env.model_based_manager.config.period_phase
    )
    return torch.stack(
        (torch.sin(phase), torch.cos(phase)),
        dim=-1,
    )


def gait_reference_contact(env: ModelBasedEnv) -> torch.Tensor:
    manager = env.model_based_manager
    output = manager.output

    # Observation Manager may query before the first Model-Based step.
    if output is None:
        return manager.q_mb.new_ones((env.num_envs, 2))

    return output.contact.float()


def foot_contact(env: ModelBasedEnv) -> torch.Tensor:
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    found = sensor.data.found[:, env.foot_contact_ids]

    return (found > 0).float()


def foot_air_time(env: ModelBasedEnv) -> torch.Tensor:
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]

    return sensor.data.current_air_time[:, env.foot_contact_ids]