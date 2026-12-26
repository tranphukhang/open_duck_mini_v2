import math

import torch

from .config import BaselineConfig


class AttitudePD:
    """Roll/pitch reference generator with optional RL corrections.

    Angles and residuals are in radians.
    Angular velocity is expressed in the robot body frame [rad/s].
    """

    def __init__(self, cfg: BaselineConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.dt = cfg.control_dt

        self.kp = self._tensor(cfg.attitude_kp)
        self.kd = self._tensor(cfg.attitude_kd)

        # First-order low-pass filter for Euler angle rates.
        self.alpha = math.exp(
            -2.0 * math.pi * cfg.attitude_gyro_cutoff_hz * self.dt
        )

        # Persistent state for each environment.
        self.filtered_rate = torch.zeros(
            (num_envs, 2), device=self.device, dtype=self.dtype
        )
        self.reference = torch.zeros_like(self.filtered_rate)

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.device, dtype=self.dtype
        )

    def _batch(self, value, width, name):
        x = self._tensor(value)

        if x.shape == (width,):
            x = x.unsqueeze(0).expand(self.num_envs, -1)

        if x.shape != (self.num_envs, width):
            raise ValueError(f"Invalid {name} shape")

        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite {name}")

        return x

    @torch.no_grad()
    def reset(self, env_ids=None):
        """Reset all or selected environments."""
        if env_ids is None:
            self.filtered_rate.zero_()
            self.reference.zero_()
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            )
            self.filtered_rate[ids] = 0.0
            self.reference[ids] = 0.0

    @staticmethod
    def euler_rates(roll_pitch, angular_velocity):
        """Convert body angular velocity to ZYX roll/pitch rates."""
        roll, pitch = roll_pitch.unbind(dim=-1)
        wx, wy, wz = angular_velocity.unbind(dim=-1)

        sr = torch.sin(roll)
        cr = torch.cos(roll)

        # ZYX pitch is in [-pi/2, pi/2].
        # Guard the denominator near the Euler singularity.
        cp = torch.cos(pitch).clamp_min(1e-6)
        tp = torch.sin(pitch) / cp

        roll_dot = wx + sr * tp * wy + cr * tp * wz
        pitch_dot = cr * wy - sr * wz

        return torch.stack((roll_dot, pitch_dot), dim=-1)

    @staticmethod
    def _limit_norm(value, limit):
        """Limit the Euclidean norm independently for each environment."""
        norm = torch.linalg.vector_norm(
            value, dim=-1, keepdim=True
        )
        eps = torch.finfo(value.dtype).eps

        scale = torch.clamp(
            limit / norm.clamp_min(eps),
            max=1.0
        )
        return value * scale

    @torch.no_grad()
    def step(self, roll_pitch, angular_velocity,
             kp=None, kd=None, residual=None):
        """Compute roll/pitch reference for the next control tick.

        roll_pitch:       [N, 2], measured roll and pitch [rad].
        angular_velocity: [N, 3], body-frame gyro [rad/s].
        kp, kd:           [N, 2] or [2], optional absolute gains.
        residual:         [N, 2] or [2], optional RL offset [rad].

        Returns:
            reference:    [N, 2], limited roll/pitch reference [rad].
        """
        angles = self._batch(roll_pitch, 2, "roll_pitch")
        omega = self._batch(angular_velocity, 3, "angular_velocity")

        kp_value = self._batch(
            self.kp if kp is None else kp, 2, "kp"
        )
        kd_value = self._batch(
            self.kd if kd is None else kd, 2, "kd"
        )

        if torch.any(kp_value < 0.0) or torch.any(kd_value < 0.0):
            raise ValueError("PD gains must be non-negative")

        action = (
            torch.zeros_like(angles)
            if residual is None
            else self._batch(residual, 2, "residual")
        )

        # 1. Convert the measured gyro to roll/pitch rates.
        rates = self.euler_rates(angles, omega)

        # 2. Filter only the derivative feedback signal.
        self.filtered_rate.mul_(self.alpha).add_(
            rates, alpha=1.0 - self.alpha
        )

        # 3. Zero-angle PD feedback.
        #    error = 0 - measured angle
        pd_ref = -kp_value * angles - kd_value * self.filtered_rate

        # 4. Optional residual reference from RL.
        target = pd_ref + action

        # 5. Limit the total reference amplitude.
        target = self._limit_norm(
            target, self.cfg.attitude_max_ref
        )

        # 6. Limit the change between successive control ticks.
        delta = target - self.reference
        delta = self._limit_norm(
            delta,
            self.cfg.attitude_max_ref_rate * self.dt
        )

        self.reference.add_(delta)

        return self.reference.clone()
