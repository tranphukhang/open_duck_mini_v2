"""Model-based load compensation for Open Duck Mini V2 (10 leg joints).

Reference: anhoang-21/open_duck_isaac, branch walker-fk-com.
All vectors are expressed in planning frame {P}; +z points upward.
Foot order: [left, right]. Quasi-static feedforward approximation.

Modes:
    baseline                     : tau = 0
    gravity_compensation         : tau = tau_gravity
    gravity_wrench_compensation  : tau = tau_gravity - tau_contact

The default mode preserves the original full compensation algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from .robot_kinematics import KinState, RobotKinematics


CompensationMode = Literal[
    "baseline", "gravity_compensation", "gravity_wrench_compensation"
]

COMPENSATION_MODES = (
    "baseline",
    "gravity_compensation",
    "gravity_wrench_compensation",
)


@dataclass
class LoadCompensationParams:
    gravity: float = 9.81
    load: float = 1.0
    servo_kp: float = 13.37

    cop_moment: bool = True
    zmp_box_back: float = 0.022
    zmp_box_front: float = 0.045
    zmp_offset_out: float = 0.007
    zmp_box_half_width: float = 0.003
    cop_based_distribution: bool = True


@dataclass
class LoadCompensationResult:
    """Outputs for one control tick, before downstream joint clipping.

    q_cmd, delta_q, joint_torques: (B,10)
    contact_forces: (B,2,3); contact_moments: (B,2,3) or None
    total_force: (B,3)
    tau_gravity, tau_contact: (B,10) or None for legacy callers.

    In inactive modes, unused components are zero (contact_moments=None).
    These zeros are compensation diagnostics, not measured physical loads.
    """

    q_cmd: torch.Tensor
    delta_q: torch.Tensor
    joint_torques: torch.Tensor
    contact_forces: torch.Tensor
    contact_moments: torch.Tensor | None
    total_force: torch.Tensor
    tau_gravity: torch.Tensor | None = None
    tau_contact: torch.Tensor | None = None
    mode: CompensationMode = "gravity_wrench_compensation"


class LoadCompensation:
    def __init__(
        self,
        kin: RobotKinematics,
        params: LoadCompensationParams | None = None,
    ) -> None:
        self.kin = kin
        self.params = params if params is not None else LoadCompensationParams()
        p = self.params

        if p.gravity <= 0:
            raise ValueError("gravity must be positive")
        if p.servo_kp <= 0:
            raise ValueError("servo_kp must be positive")
        if not 0.0 <= p.load <= 1.0:
            raise ValueError("load must be in [0, 1]")
        if min(p.zmp_box_back, p.zmp_box_front, p.zmp_box_half_width) < 0:
            raise ValueError("CoP bounds must be nonnegative")
        if kin.desc.shape[0] != 10 or kin.mass.ndim != 1:
            raise ValueError("Expected a 10-joint robot with 1D body masses")
        if kin.desc.shape[1] != kin.mass.numel():
            raise ValueError("kin.desc and kin.mass have incompatible shapes")

        # First five joints belong to the left leg, last five to the right.
        self.joint_to_foot = torch.tensor([0] * 5 + [1] * 5, dtype=torch.long,
                                          device=kin.mass.device)
        # Cache tiny constants on the compute device. Rebuild only if the
        # scalar parameter, dtype or device actually changes.
        self._constant_cache = {}
        self._constant("cop_out", kin.mass, (p.zmp_offset_out, -p.zmp_offset_out))
        self._constant("gravity_up", kin.mass, (0.0, 0.0, p.gravity))

    def _constant(self, name, like, values):
        key = (like.device, like.dtype, values)
        entry = self._constant_cache.get(name)
        if entry is None or entry[0] != key:
            entry = (key, like.new_tensor(values))
            self._constant_cache[name] = entry
        return entry[1]

    def compute_total_force(self, com_acc: torch.Tensor) -> torch.Tensor:
        """Total planned ground reaction force: m*[ax, ay, g], (B,3)."""
        if com_acc.ndim != 2 or com_acc.shape[1] != 2:
            raise ValueError("com_acc must have shape (B, 2)")
        vertical = torch.full_like(com_acc[:, 0], self.params.gravity)
        return float(self.kin.total_mass) * torch.stack(
            (com_acc[:, 0], com_acc[:, 1], vertical), dim=-1
        )

    def distribute_contact_forces(
        self,
        total_force: torch.Tensor,
        contact: torch.Tensor,
        feet: torch.Tensor,
        zmp: torch.Tensor,
    ) -> torch.Tensor:
        """Original CoP-based DSP distribution; SSP assigns all force to stance."""
        if total_force.ndim != 2 or total_force.shape[1] != 3:
            raise ValueError("total_force must have shape (B, 3)")
        b = total_force.shape[0]
        if contact.shape != (b, 2) or feet.shape != (b, 2, 3) or zmp.shape != (b, 2):
            raise ValueError("Expected contact (B,2), feet (B,2,3), zmp (B,2)")

        contact = contact.to(torch.bool)
        both = contact[:, 0] & contact[:, 1]

        # Original foot-site-based distribution (fallback).
        span = feet[:, 0, 1] - feet[:, 1, 1]
        safe_span = torch.where(span.abs() > 1e-6, span, torch.ones_like(span))
        lam = ((zmp[:, 1] - feet[:, 1, 1]) / safe_span).clamp(0.0, 1.0)

        # Keep the updated CoP-based DSP rule exactly as before.
        if self.params.cop_based_distribution and self.params.cop_moment:
            y_cop_L = feet[:, 0, 1] + self.params.zmp_offset_out
            y_cop_R = feet[:, 1, 1] - self.params.zmp_offset_out
            span_cop = y_cop_L - y_cop_R
            safe_span_cop = torch.where(
                span_cop.abs() > 1e-6, span_cop, torch.ones_like(span_cop)
            )
            lam_cop = ((zmp[:, 1] - y_cop_R) / safe_span_cop).clamp(0.0, 1.0)
            lam = torch.where(both & (span_cop.abs() > 1e-6), lam_cop, lam)

        double_share = torch.stack((lam, 1.0 - lam), dim=1)
        share = torch.where(both[:, None], double_share, contact.to(total_force.dtype))
        return share[..., None] * total_force[:, None, :]

    def compute_contact_moments(
        self,
        contact_forces: torch.Tensor,
        contact: torch.Tensor,
        feet: torch.Tensor,
        zmp: torch.Tensor,
    ) -> torch.Tensor | None:
        """CoP-induced moments at foot sites, in frame {P}; original rule."""
        if not self.params.cop_moment:
            return None
        if contact_forces.ndim != 3 or contact_forces.shape[1:] != (2, 3):
            raise ValueError("contact_forces must have shape (B, 2, 3)")
        b = contact_forces.shape[0]
        if contact.shape != (b, 2) or feet.shape != (b, 2, 3) or zmp.shape != (b, 2):
            raise ValueError("Expected contact (B,2), feet (B,2,3), zmp (B,2)")

        contact = contact.to(torch.bool)
        both = contact[:, 0] & contact[:, 1]
        d = zmp[:, None, :] - feet[:, :, :2]
        out = self._constant("cop_out", d, (self.params.zmp_offset_out, -self.params.zmp_offset_out))
        dx = d[..., 0].clamp(-self.params.zmp_box_back, self.params.zmp_box_front)
        dy_pre = torch.where(both[:, None], out[None, :].expand_as(d[..., 1]), d[..., 1])
        dy = (dy_pre - out[None, :]).clamp(
            -self.params.zmp_box_half_width, self.params.zmp_box_half_width
        ) + out[None, :]
        r = torch.stack((dx, dy, torch.zeros_like(dx)), dim=-1)
        return torch.cross(r, contact_forces, dim=-1) * contact[..., None]

    def _validate_joint_state(self, ks: KinState) -> int:
        if ks.axis.ndim != 3 or ks.axis.shape[1:] != (10, 3):
            raise ValueError("ks.axis must have shape (B,10,3)")
        b = ks.axis.shape[0]
        if (
            ks.anchor.shape != (b, 10, 3)
            or ks.com_body.shape != (b, self.kin.mass.numel(), 3)
            or ks.site_pos.shape != (b, 2, 3)
        ):
            raise ValueError("Incompatible KinState shapes")
        return b

    def compute_gravity_torques(self, ks: KinState) -> torch.Tensor:
        """Required gravity-compensation torque tau_g, (B,10), N*m."""
        self._validate_joint_state(ks)
        wd = (
            self.kin.desc.to(device=ks.com_body.device, dtype=ks.com_body.dtype)
            * self.kin.mass.to(device=ks.com_body.device, dtype=ks.com_body.dtype)[None, :]
        )
        msum = wd.sum(dim=1)[None, :, None]
        mc = torch.einsum("jb,nbk->njk", wd, ks.com_body)
        up = self._constant("gravity_up", ks.com_body, (0.0, 0.0, self.params.gravity))
        grav = torch.cross(mc - msum * ks.anchor, up.expand_as(mc), dim=-1)
        return (ks.axis * grav).sum(dim=-1)

    def compute_contact_torques(
        self,
        ks: KinState,
        contact_forces: torch.Tensor,
        contact_moments: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """External contact torque tau_contact = J_j^T*w, (B,10), N*m.

        This is the external torque, not its negative compensation torque.
        """
        b = self._validate_joint_state(ks)
        if contact_forces.shape != (b, 2, 3):
            raise ValueError("contact_forces must have shape (B,2,3)")
        if contact_moments is not None and contact_moments.shape != (b, 2, 3):
            raise ValueError("contact_moments must have shape (B,2,3)")

        idx = self.joint_to_foot.to(device=ks.site_pos.device)
        p_foot = ks.site_pos[:, idx, :]
        f_foot = contact_forces[:, idx, :]
        lever = torch.cross(p_foot - ks.anchor, f_foot, dim=-1)
        if contact_moments is not None:
            lever = lever + contact_moments[:, idx, :]
        return (ks.axis * lever).sum(dim=-1)

    def compute_joint_torques(
        self,
        ks: KinState,
        contact_forces: torch.Tensor,
        contact_moments: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Legacy full compensation interface: tau_g - tau_contact."""
        return self.compute_gravity_torques(ks) - self.compute_contact_torques(
            ks, contact_forces, contact_moments
        )

    def apply_compensation(
        self, q_ik: torch.Tensor, joint_torques: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q_cmd = q_ik + alpha*tau_load/Kp; no clipping here."""
        if q_ik.ndim != 2 or q_ik.shape[1] != 10 or joint_torques.shape != q_ik.shape:
            raise ValueError("q_ik and joint_torques must both have shape (B,10)")
        delta_q = (self.params.load / self.params.servo_kp) * joint_torques
        return q_ik + delta_q, delta_q

    def compute(
        self,
        q_ik: torch.Tensor,
        ks: KinState,
        contact: torch.Tensor,
        feet: torch.Tensor,
        com_acc: torch.Tensor,
        zmp: torch.Tensor,
        *,
        mode: CompensationMode = "gravity_wrench_compensation",
    ) -> LoadCompensationResult:
        """Select compensation mode at t[k+1].

        Planned feet are used for force distribution and CoP; IK FK
        positions are used for joint moment arms. The default mode
        preserves compatibility with the existing WalkController.
        """
        if mode not in COMPENSATION_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {COMPENSATION_MODES}")
        if q_ik.ndim != 2 or q_ik.shape[1] != 10:
            raise ValueError("q_ik must have shape (B,10)")
        b = q_ik.shape[0]

        # Unused terms remain zero; these are not physical measurements.
        tau_gravity = torch.zeros_like(q_ik)
        tau_contact = torch.zeros_like(q_ik)
        total_force = q_ik.new_zeros((b, 3))
        forces = q_ik.new_zeros((b, 2, 3))
        moments = None

        if mode != "baseline":
            tau_gravity = self.compute_gravity_torques(ks)

        if mode == "gravity_wrench_compensation":
            total_force = self.compute_total_force(com_acc)
            forces = self.distribute_contact_forces(total_force, contact, feet, zmp)
            moments = self.compute_contact_moments(forces, contact, feet, zmp)
            tau_contact = self.compute_contact_torques(ks, forces, moments)

        # Baseline: 0; gravity only: tau_g; full: tau_g - tau_contact.
        tau = tau_gravity - tau_contact
        q_cmd, delta_q = self.apply_compensation(q_ik, tau)

        return LoadCompensationResult(
            q_cmd=q_cmd,
            delta_q=delta_q,
            joint_torques=tau,
            contact_forces=forces,
            contact_moments=moments,
            total_force=total_force,
            tau_gravity=tau_gravity,
            tau_contact=tau_contact,
            mode=mode,
        )
