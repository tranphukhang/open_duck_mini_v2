
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env import ModelBasedEnv


FOOT_CONTACT_SENSOR_NAME = "feet_contact"


def dcm_error(env: ModelBasedEnv) -> torch.Tensor:
    """DCM error XY at the prepared time t_k, planning frame (m)."""
    return env.model_based_manager.dcm_error


def velocity_command(env: ModelBasedEnv) -> torch.Tensor:
    """Reference X velocity in world-parallel axes (m/s)."""
    return env.velocity_command[:, :1]


def actual_foot_positions(env: ModelBasedEnv) -> torch.Tensor:
    """Actual foot positions in body frame: [Lx,Ly,Lz,Rx,Ry,Rz] (m)."""
    return env.model_based_manager.actual_foot_positions_b


def gait_phase(env: ModelBasedEnv) -> torch.Tensor:
    """[sin(phi), cos(phi)] over the complete gait cycle."""
    return env.model_based_manager.gait_phase


def previous_requested_action(env: ModelBasedEnv) -> torch.Tensor:
    """Previous policy action after tanh, before physical mapping."""
    return env.action_manager.get_term("adaptive_action").requested_action


def applied_swing_height(env: ModelBasedEnv) -> torch.Tensor:
    """Currently applied swing height (m).

    Updated during the first half of planned SSP and held
    during the second half of SSP and throughout DSP.
    """
    return env.model_based_manager.controller.applied_swing_height.unsqueeze(-1)


def actual_foot_contacts(env: ModelBasedEnv) -> torch.Tensor:
    """Actual contacts in [left, right] order; critic only."""
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    found = sensor.data.found
    if found is None:
        raise RuntimeError("Foot contact sensor requires the found field.")
    return (found[:, env.foot_contact_ids] > 0).float()


def reference_foot_contacts(env: ModelBasedEnv) -> torch.Tensor:
    """Planned contacts at current time, critic only."""
    contact = env.model_based_manager.controller.contact
    if contact is None:
        # Observation manager probes shapes before the first controller reset.
        return torch.ones_like(env.velocity_command)
    return contact.float()
