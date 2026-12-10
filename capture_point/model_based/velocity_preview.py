"""Batched horizontal velocity preview, independent of MJLab and MuJoCo.

All query times are offsets (seconds) relative to the current control tick.
Each known transition is a quintic ramp followed by a constant hold.
"""

import math
import torch


# Shared velocity-ramp policy for CPU runners and batched MJLab.
RAMP_REF_VELOCITY = 0.1
RAMP_REF_CYCLES = 2.0
RAMP_MIN_CYCLES = 0.5


def adaptive_ramp_duration(delta_vx: float, delta_vy: float,
                           period_phase: float) -> float:
    """Scalar duration for a known horizontal velocity change."""
    if not all(math.isfinite(v) for v in (delta_vx, delta_vy, period_phase)):
        raise ValueError("Velocity changes and gait period must be finite")
    if period_phase <= 0.0:
        raise ValueError("period_phase must be positive")
    delta = math.hypot(delta_vx, delta_vy)
    if delta == 0.0:
        return 0.0
    return period_phase * max(
        RAMP_MIN_CYCLES, RAMP_REF_CYCLES * delta / RAMP_REF_VELOCITY,
    )


def adaptive_ramp_duration_batch(delta_velocity, period_phase):
    """Batched (B,2) horizontal changes -> (B,) durations; no host sync."""
    if delta_velocity.ndim != 2 or delta_velocity.shape[1] != 2:
        raise ValueError("delta_velocity must have shape (B,2)")
    if not math.isfinite(period_phase) or period_phase <= 0.0:
        raise ValueError("period_phase must be positive and finite")
    delta = torch.linalg.vector_norm(delta_velocity, dim=-1)
    cycles = (RAMP_REF_CYCLES * delta / RAMP_REF_VELOCITY).clamp_min(RAMP_MIN_CYCLES)
    duration = period_phase * cycles
    return torch.where(delta > 0.0, duration, 0.0)


def ramp_phase(x, duration):
    """Clamped ramp progress, including instantaneous transitions."""
    safe = torch.where(duration > 0, duration, 1.0)
    s = (x / safe).clamp(0.0, 1.0)
    return torch.where(duration > 0, s, (x >= 0).to(x.dtype))


def quintic_smoothstep(s):
    """Quintic ramp for already clamped phase s in [0,1]."""
    return s**3 * (10.0 + s * (-15.0 + 6.0 * s))


class VelocityPreview:

    def __init__(self, base, delta, start, duration):

        # base: (B, 2)
        # delta: (B, R, 2)
        # start, duration: (B, R)
        # R = number of known ramps.

        if base.ndim != 2 or base.shape[1] != 2 or not base.is_floating_point():
            raise ValueError(
                "base must be a floating tensor (B, 2)"
            )

        if delta.ndim != 3 or delta.shape[0] != base.shape[0] or delta.shape[2] != 2:
            raise ValueError(
                "delta must have shape (B, R, 2)"
            )

        if start.shape != delta.shape[:2] or duration.shape != start.shape:
            raise ValueError(
                "start and duration must have shape (B, R)"
            )

        # Snapshot of the command profile.
        self.base = base.clone()
        self.delta = delta.to(base).clone()
        self.start = start.to(base).clone()
        self.duration = duration.to(base).clone()

        self.num_envs = base.shape[0]

    def valid_rows(self):
        """Finite profile and nonnegative durations, one flag per environment."""
        return (torch.isfinite(self.base).all(dim=1)
                & torch.isfinite(self.delta).all(dim=(1, 2))
                & torch.isfinite(self.start).all(dim=1)
                & torch.isfinite(self.duration).all(dim=1)
                & (self.duration >= 0).all(dim=1))

    # ==========================================================
    # 1. CONSTANT VELOCITY PROFILE
    # ==========================================================

    @classmethod
    def constant(cls, velocity):

        b = velocity.shape[0]

        return cls(
            velocity,
            velocity.new_zeros(b, 1, 2),
            velocity.new_zeros(b, 1),
            velocity.new_zeros(b, 1),
        )

    # ==========================================================
    # 2. ACTIVE VELOCITY RAMP
    # ==========================================================

    @classmethod
    def from_ramp(
        cls,
        start_velocity,
        target_velocity,
        ramp_elapsed,
        ramp_duration,
    ):
        """Snapshot of an active ramp.

        Hold its target after completion.

        Inputs:
            velocities: (B, 2)
            elapsed:    (B,)
            duration:   (B,)

        Duration must be nonnegative.
        No future random targets are assumed.
        """

        return cls(
            start_velocity,
            (target_velocity - start_velocity)[:, None, :],
            -ramp_elapsed[:, None],
            ramp_duration[:, None],
        )

    # ==========================================================
    # 3. KNOWN STANDALONE MOTION PROFILE
    # ==========================================================

    @classmethod
    def from_motion(
        cls,
        target_velocity,
        elapsed,
        duration,
        ramp_up,
        ramp_down,
    ):
        """Known standalone motion.

        Zero -> target -> optional zero.

        elapsed: (B,) current motion time.
        Other times: scalar seconds.

        A zero ramp_down means hold target indefinitely.
        """

        if not all(
            math.isfinite(x)
            for x in (duration, ramp_up, ramp_down)
        ):
            raise ValueError("Motion times must be finite")

        if duration <= 0 or min(ramp_up, ramp_down) < 0:
            raise ValueError("Invalid motion times")

        if ramp_up + ramp_down > duration + 1e-12:
            raise ValueError(
                "Ramp-up and ramp-down must not overlap"
            )

        elapsed = elapsed.to(target_velocity)

        # Ramp-up and hold.
        if ramp_down == 0:

            return cls.from_ramp(
                torch.zeros_like(target_velocity),
                target_velocity,
                elapsed,
                torch.full_like(elapsed, ramp_up),
            )

        # Ramp-up, hold and ramp-down.
        return cls(
            torch.zeros_like(target_velocity),
            torch.stack(
                (target_velocity, -target_velocity),
                dim=1,
            ),
            torch.stack(
                (
                    -elapsed,
                    duration - ramp_down - elapsed,
                ),
                dim=1,
            ),
            torch.stack(
                (
                    torch.full_like(elapsed, ramp_up),
                    torch.full_like(elapsed, ramp_down),
                ),
                dim=1,
            ),
        )

    # ==========================================================
    # 4. BATCHED QUERY HANDLING
    # ==========================================================

    def _query(self, offset):

        t = torch.as_tensor(
            offset,
            device=self.base.device,
            dtype=self.base.dtype,
        )

        if t.ndim == 0:
            t = t.expand(self.num_envs)

        if t.shape[0] != self.num_envs:
            raise ValueError(
                "Query must have environment axis first"
            )

        return t

    def _parameters(self, t):

        # Broadcast ramp parameters over arbitrary
        # query dimensions.
        shape = (
            (self.num_envs,)
            + (1,) * (t.ndim - 1)
        )

        base = self.base.reshape(*shape, 2)

        delta = self.delta.reshape(*shape, -1, 2)

        start = self.start.reshape(*shape, -1)

        duration = self.duration.reshape(*shape, -1)

        return base, delta, start, duration

    # ==========================================================
    # 5. QUINTIC INTERPOLATION
    # ==========================================================

    @staticmethod
    def _primitive(s):

        # Integral of:
        # 10*s^3 - 15*s^4 + 6*s^5

        return s**4 * (
            2.5 + s * (-3.0 + s)
        )

    # ==========================================================
    # 6. VELOCITY AT QUERY TIME
    # ==========================================================

    def velocity_at(self, offset):
        """Return (B, ..., 2).

        Offset is scalar or (B, ...).
        """

        t = self._query(offset)

        base, delta, start, duration = (
            self._parameters(t)
        )

        s = ramp_phase(
            t.unsqueeze(-1) - start,
            duration,
        )

        sigma = quintic_smoothstep(s)

        return base + (
            sigma.unsqueeze(-1) * delta
        ).sum(dim=-2)

    # ==========================================================
    # 7. EXACT VELOCITY INTEGRAL
    # ==========================================================

    def integrate(
        self,
        start_offset,
        end_offset,
    ):
        """Exact integral of velocity in metres.

        Output shape: (B, ..., 2).

        Endpoints must have identical shapes after
        scalar expansion.

        Reversed endpoints produce a signed integral.
        """

        a = self._query(start_offset)

        b = self._query(end_offset)

        if a.shape != b.shape:
            raise ValueError(
                "Integration endpoints must have the same shape"
            )

        base, delta, start, duration = (
            self._parameters(a)
        )

        x0 = a.unsqueeze(-1) - start

        x1 = b.unsqueeze(-1) - start

        s0 = ramp_phase(x0, duration)

        s1 = ramp_phase(x1, duration)

        # Integral inside the quintic ramp.
        ramp = duration * (
            self._primitive(s1)
            - self._primitive(s0)
        )

        # Integral after the ramp has completed.
        hold = (
            (x1 - duration).clamp_min(0)
            - (x0 - duration).clamp_min(0)
        )

        # Avoid subtracting large elapsed times
        # when both endpoints are after the ramp.
        hold = torch.where(
            (x0 >= duration) & (x1 >= duration),
            (b - a).unsqueeze(-1),
            hold,
        )

        return (
            base * (b - a).unsqueeze(-1)
            + (
                (ramp + hold).unsqueeze(-1) * delta
            ).sum(dim=-2)
        )

    # ==========================================================
    # 8. MPC VELOCITY REFERENCE
    # ==========================================================

    def mpc_reference(self, dt, horizon):
        """Return velocities at:

        t_k + i*dt, i = 1, ..., horizon.
        """

        if dt <= 0 or horizon < 1:
            raise ValueError(
                "Invalid MPC timestep or horizon"
            )

        offsets = dt * torch.arange(
            1,
            horizon + 1,
            device=self.base.device,
            dtype=self.base.dtype,
        )

        return self.velocity_at(
            offsets[None, :].expand(
                self.num_envs,
                -1,
            )
        )
