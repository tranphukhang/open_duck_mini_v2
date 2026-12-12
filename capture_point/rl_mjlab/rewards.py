from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME

if TYPE_CHECKING:
    from .env import ModelBasedEnv


# ==========================================================
# 1. SEPARATE VELOCITY TRACKING X / Y
# ==========================================================

def tracking_lin_vel_x(
    env: ModelBasedEnv,
    std: float = 0.05,
) -> torch.Tensor:
    """Track world-X CoM velocity at the end of the executed transition."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, 0]
    error = env.velocity_ref_next[:, 0] - actual
    return torch.exp(-error.square() / std**2)


def tracking_lin_vel_y(
    env: ModelBasedEnv,
    std: float = 0.1,
) -> torch.Tensor:
    """Track world-Y CoM velocity, allowing natural lateral weight transfer."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, 1]
    error = env.velocity_ref_next[:, 1] - actual
    return torch.exp(-error.square() / std**2)

# ==========================================================
# 2. CAPTURE POINT CONSTRAINT VIOLATIONS
# ==========================================================

def cp_constraint_violations(output):
    """Return eligible mask, width violation (B,), CP excess (B,2), in m.

    Use the executed controller tick, not the next prepared observation.
    CP excess is measured after the dead-zone and before step saturation.
    Width violation is measured after step saturation and before width clamp.
    """
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")

    eligible = output.cp_adjust_allowed.bool() & output.valid.bool()
    width = torch.where(
        eligible, output.cp_width_violation,
        torch.zeros_like(output.cp_width_violation),
    )
    excess = output.cp_deadzone - output.cp_limited
    excess = torch.where(
        eligible[:, None], excess, torch.zeros_like(excess),
    )
    return eligible, width, excess


def step_width_violation_l2(
    env: ModelBasedEnv,
    scale: float = 0.01,
) -> torch.Tensor:
    """Squared normalized pre-clamp width violation; nonnegative cost."""
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    _, width, _ = cp_constraint_violations(env.model_based_manager.output)
    return (width / scale).square()


def cp_step_limit_violation_l2(
    env: ModelBasedEnv,
    scale: float = 0.01,
) -> torch.Tensor:
    """Sum of squared normalized excess CP corrections in X and Y."""
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    _, _, excess = cp_constraint_violations(env.model_based_manager.output)
    return (excess / scale).square().sum(dim=-1)


# ==========================================================
# 3. ADAPTIVE FEET AIR TIME AND BASE ANGULAR VELOCITY
# ==========================================================

class AdaptiveAirTimeTracker:
    """Track actual flights of the planned swing foot in L/R order.

    State is per environment and per foot. Reference SSP is latched at
    measured takeoff, not looked up at the later touchdown. Reward is
    paid once per planned step. No physics or policy calls here.
    """

    def __init__(self, num_envs, device):
        shape = (num_envs, 2)
        self.ref = torch.zeros(shape, device=device)
        self.flight_step = torch.full(shape, -1, dtype=torch.long, device=device)
        self.last_landed_step = torch.full_like(self.flight_step, -1)
        # Snapshot of executed reward tick, retained through partial auto-reset.
        self.last_air_s = torch.zeros_like(self.ref)
        self.last_ref_s = torch.zeros_like(self.ref)
        self.last_landed = torch.zeros(shape, dtype=torch.bool, device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ref[ids] = 0.0
        self.flight_step[ids] = -1
        self.last_landed_step[ids] = -1
        if env_ids is None:
            self.last_air_s.zero_()
            self.last_ref_s.zero_()
            self.last_landed.zero_()

    @torch.no_grad()
    def update(self, output, contact, first_air, first_contact, last_air,
               dt, failed, min_air=0.12, max_air=0.20):
        if not (0.0 <= min_air < max_air and dt > 0.0):
            raise ValueError("Invalid air-time thresholds or control dt")
        if output is None:
            raise RuntimeError("Missing executed Model-Based output")

        j = output.j_now[:, None]
        foot = torch.arange(2, device=j.device)[None, :]
        swing = foot == (1 - j.remainder(2))
        support = contact.flip(dims=(1,))
        valid = (output.valid.bool() & ~failed.bool())[:, None]
        ssp = ((output.step_ticks - output.dsp_ticks).float() * dt)[:, None]

        # Only the planned swing foot may start a rewarded flight, with the
        # opposite foot on ground. A new measured takeoff clears old flight.
        start = (first_air & ~contact & swing & ~output.contact.bool()
                 & support & valid & (j != self.last_landed_step))
        self.ref.copy_(torch.where(first_air, torch.where(start, ssp, 0.0), self.ref))
        self.flight_step.copy_(torch.where(first_air, torch.where(start, j, -1),
                                           self.flight_step))

        # Permit landing in the same or next scheduled step, but never reward
        # prolonged flight into later steps or flight without opposite support.
        age = j - self.flight_step
        active = ((self.ref > 0.0) & (age >= 0) & (age <= 1)
                  & support & valid & (self.flight_step != self.last_landed_step))
        landed = active & first_contact & contact & torch.isfinite(last_air) & (last_air > 0.0)
        self.last_landed.copy_(landed)
        self.last_air_s.copy_(torch.where(landed, last_air, 0.0))
        self.last_ref_s.copy_(torch.where(landed, self.ref, 0.0))
        # Cap credited air time at the SSP of this flight and the fixed maximum.
        credited = torch.minimum(self.last_air_s, self.last_ref_s).clamp(max=max_air)
        score = ((credited - min_air) / (max_air - min_air)).clamp(0.0, 1.0)
        self.last_landed_step.copy_(torch.where(landed, self.flight_step,
                                               self.last_landed_step))
        keep = active & ~contact
        self.ref.copy_(torch.where(keep, self.ref, 0.0))
        self.flight_step.copy_(torch.where(keep, self.flight_step, -1))
        # RewardManager multiplies rates by dt; undo that for event rewards.
        return score.sum(dim=1) / dt


def adaptive_feet_air_time(
    env: ModelBasedEnv,
    min_air: float = 0.12,
    max_air: float = 0.20,
) -> torch.Tensor:
    """Positive touchdown bonus, normalized by fixed air-time thresholds."""
    from .observations import FOOT_CONTACT_SENSOR_NAME

    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    data = sensor.data
    if data.found is None or data.last_air_time is None:
        raise RuntimeError("Feet contact sensor must track air time")
    ids = env.foot_contact_ids  # same left/right ordering as critic contacts
    return env.air_time_tracker.update(
        env.model_based_manager.output,
        data.found[:, ids] > 0,
        sensor.compute_first_air(env.step_dt)[:, ids],
        sensor.compute_first_contact(env.step_dt)[:, ids],
        data.last_air_time[:, ids],
        env.step_dt,
        env.termination_manager.terminated,
        min_air=min_air, max_air=max_air,
    )


def base_ang_vel_l2(env: ModelBasedEnv) -> torch.Tensor:
    """Squared body-frame angular velocity around X/Y/Z (rad/s)^2."""
    omega = env.scene[f"{ROBOT_NAME}/imu_ang_vel"].data
    # Same gyro as the existing actor observation. Do not differentiate Euler
    # angles. Reject nonfinite rows; termination handles invalid robot states.
    finite = torch.isfinite(omega).all(dim=1)
    safe = torch.where(finite[:, None], omega, 0.0)
    return safe.square().sum(dim=1)


# ==========================================================
# 4. ACTION SMOOTHNESS
# ==========================================================

def action_rate_l2(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """
    Penalize changes of all four requested actions
    after tanh and before physical parameter mapping.
    """

    term = env.action_manager.get_term(
        "adaptive_action"
    )

    delta = (
        term.requested_action
        - term.previous_requested_action
    )

    return delta.square().sum(dim=-1)


# ==========================================================
# 5. TERMINATION PENALTY
# ==========================================================

def termination_penalty(
    env: ModelBasedEnv,
) -> torch.Tensor:

    """Penalize failures, excluding ordinary time-limit truncation."""

    return env.termination_manager.terminated.float()
