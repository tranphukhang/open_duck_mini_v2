"""Model-based load compensation for Open Duck Mini V2 (10 leg joints).

Reference implementation:
  anhoang-21/open_duck_isaac, branch walker-fk-com
  - walker.py: _load_torques() and q += load * tau / servo_kp
  - kinematics.py: leg_torques()

All forces, moments, joint axes and positions are expressed in planning frame {P};
its +z axis points upward. Foot order is [left, right].

The algorithm is a quasi-static feedforward approximation, not full inverse
robot dynamics nor a Contact Wrench Cone feasibility solver.

Requires: torch. For the real robot use the existing RobotKinematics/KinState
from capture_point/robot_kinematics.py; the module does not need to import
MuJoCo itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from robot_kinematics import KinState, RobotKinematics


@dataclass
class LoadCompensationParams:
    """Parameters aligned with the author's WalkParams defaults (SI units)."""

    gravity: float = 9.81
    load: float = 1.0
    servo_kp: float = 13.37

    cop_moment: bool = True

    zmp_box_back: float = 0.022
    zmp_box_front: float = 0.045
    zmp_offset_out: float = 0.007
    zmp_box_half_width: float = 0.003

    # True: distribute forces based on CoP positions.
    # False: use the original foot-site-based distribution.
    cop_based_distribution: bool = True


@dataclass
class LoadCompensationResult:
    """Outputs and diagnostics for one control tick.

    Shapes (B = batch size):
      q_cmd, delta_q, joint_torques: (B, 10)
      contact_forces: (B, 2, 3)
      contact_moments: (B, 2, 3) or None if disabled
      total_force: (B, 3)
    """

    q_cmd: torch.Tensor
    delta_q: torch.Tensor
    joint_torques: torch.Tensor
    contact_forces: torch.Tensor
    contact_moments: torch.Tensor | None
    total_force: torch.Tensor


class LoadCompensation:
    """Author-matched load-to-position-target feedforward compensation.

    The kinematics object exposes `.total_mass`, `.mass`, `.desc`, while `ks`
    is the final KinState returned by WholeBodyIK.solve(...).
    """

    def __init__(
        self,
        kin: RobotKinematics,
        params: LoadCompensationParams | None = None,
    ) -> None:

        self.kin = kin
        self.params = (
            params if params is not None
            else LoadCompensationParams()
        )

        p = self.params

        if p.gravity <= 0:
            raise ValueError("gravity must be positive")

        if p.servo_kp <= 0:
            raise ValueError("servo_kp must be positive")

        if not 0.0 <= p.load <= 1.0:
            raise ValueError("load must be in [0, 1]")

        if min(
            p.zmp_box_back,
            p.zmp_box_front,
            p.zmp_box_half_width
        ) < 0:
            raise ValueError("CoP bounds must be nonnegative")

        if (
            getattr(kin, "desc").shape[0] != 10
            or getattr(kin, "mass").ndim != 1
        ):
            raise ValueError(
                "Expected a 10-joint robot with 1D body masses"
            )

        if kin.desc.shape[1] != kin.mass.numel():
            raise ValueError(
                "kin.desc and kin.mass have incompatible shapes"
            )

        # 10 joint indices -> 2 feet:
        # First 5 joints: left foot.
        # Last 5 joints: right foot.
        self.joint_to_foot = torch.tensor(
            [0] * 5 + [1] * 5,
            dtype=torch.long
        )


    def compute_total_force(
        self,
        com_acc: torch.Tensor
    ) -> torch.Tensor:
        """Compute total ground reaction force from horizontal CoM acceleration.

        com_acc: (B, 2) [ddot(x), ddot(y)] in frame {P}, m/s^2.
        return: (B, 3) [m*ax, m*ay, m*g] in N.
        """

        if com_acc.ndim != 2 or com_acc.shape[1] != 2:
            raise ValueError("com_acc must have shape (B, 2)")

        vertical = torch.full_like(
            com_acc[:, 0],
            self.params.gravity
        )

        return float(self.kin.total_mass) * torch.stack(
            (
                com_acc[:, 0],
                com_acc[:, 1],
                vertical
            ),
            dim=-1
        )


    def distribute_contact_forces(
        self,
        total_force: torch.Tensor,
        contact: torch.Tensor,
        feet: torch.Tensor,
        zmp: torch.Tensor,
    ) -> torch.Tensor:
        """Distribute total force using lateral ZMP and planned contact flags.

        total_force: (B, 3)
        contact:     (B, 2)
        feet:        (B, 2, 3)
        zmp:         (B, 2)

        Double support:
          Original method:
            lambda = (zmp_y - y_E_R) / (y_E_L - y_E_R)

          CoP-based method:
            lambda = (zmp_y - y_CoP_R) / (y_CoP_L - y_CoP_R)

        Single support:
          Assign all total force to the supporting foot.

        Neither foot in contact:
          Return zero contact forces.
        """

        if total_force.ndim != 2 or total_force.shape[1] != 3:
            raise ValueError("total_force must have shape (B, 3)")

        b = total_force.shape[0]

        if (
            contact.shape != (b, 2)
            or feet.shape != (b, 2, 3)
            or zmp.shape != (b, 2)
        ):
            raise ValueError(
                "Expected contact (B,2), feet (B,2,3), zmp (B,2)"
            )

        contact = contact.to(torch.bool)

        # Double support condition.
        both = contact[:, 0] & contact[:, 1]

        # ---------------------------------------------------------
        # Original force distribution based on foot-site positions.
        # ---------------------------------------------------------

        span = feet[:, 0, 1] - feet[:, 1, 1]

        safe_span = torch.where(
            span.abs() > 1e-6,
            span,
            torch.ones_like(span)
        )

        lam = (
            (zmp[:, 1] - feet[:, 1, 1]) / safe_span
        ).clamp(0.0, 1.0)

        # ---------------------------------------------------------
        # NEW: CoP-based force distribution during double support.
        #
        # Use the same lateral CoP positions as those used in
        # compute_contact_moments().
        # ---------------------------------------------------------

        if (
            self.params.cop_based_distribution
            and self.params.cop_moment
        ):

            # Assumed lateral CoP positions.
            y_cop_L = (
                feet[:, 0, 1] + self.params.zmp_offset_out
            )

            y_cop_R = (
                feet[:, 1, 1] - self.params.zmp_offset_out
            )

            # Distance between the assumed CoP positions.
            span_cop = y_cop_L - y_cop_R

            safe_span_cop = torch.where(
                span_cop.abs() > 1e-6,
                span_cop,
                torch.ones_like(span_cop)
            )

            # Force distribution based on the assumed CoP positions.
            lam_cop = (
                (zmp[:, 1] - y_cop_R) / safe_span_cop
            ).clamp(0.0, 1.0)

            # Replace the original distribution only during DSP
            # and when the distance between CoPs is valid.
            lam = torch.where(
                both & (span_cop.abs() > 1e-6),
                lam_cop,
                lam
            )

        # Left and right force distribution coefficients.
        double_share = torch.stack(
            (lam, 1.0 - lam),
            dim=1
        )

        # DSP: distribute using lambda.
        # SSP: assign all forces to the supporting foot.
        share = torch.where(
            both[:, None],
            double_share,
            contact.to(total_force.dtype)
        )

        return share[..., None] * total_force[:, None, :]


    def compute_contact_moments(
        self,
        contact_forces: torch.Tensor,
        contact: torch.Tensor,
        feet: torch.Tensor,
        zmp: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute CoP-induced moments at each foot site (B,2,3), N*m.

        CoP displacement is clamped to the same outward narrow
        rectangular strip as the reference walker.

        During double support, its y component is forced to the
        outward offset before clamping.
        """

        if not self.params.cop_moment:
            return None

        if (
            contact_forces.ndim != 3
            or contact_forces.shape[1:] != (2, 3)
        ):
            raise ValueError(
                "contact_forces must have shape (B, 2, 3)"
            )

        b = contact_forces.shape[0]

        if (
            contact.shape != (b, 2)
            or feet.shape != (b, 2, 3)
            or zmp.shape != (b, 2)
        ):
            raise ValueError(
                "Expected contact (B,2), feet (B,2,3), zmp (B,2)"
            )

        contact = contact.to(torch.bool)

        # Double support condition.
        both = contact[:, 0] & contact[:, 1]

        # Relative displacement from foot sites to ZMP.
        d = zmp[:, None, :] - feet[:, :, :2]

        # Outward lateral offset:
        # Left foot:  +offset
        # Right foot: -offset
        out = d.new_tensor([
            self.params.zmp_offset_out,
            -self.params.zmp_offset_out
        ])

        # Longitudinal CoP displacement.
        dx = d[..., 0].clamp(
            -self.params.zmp_box_back,
            self.params.zmp_box_front
        )

        # DSP: use the outward lateral offset.
        # SSP: use the relative lateral ZMP displacement.
        dy_pre = torch.where(
            both[:, None],
            out[None, :].expand_as(d[..., 1]),
            d[..., 1]
        )

        # Limit lateral CoP displacement.
        dy = (
            dy_pre - out[None, :]
        ).clamp(
            -self.params.zmp_box_half_width,
            self.params.zmp_box_half_width
        ) + out[None, :]

        # Position vector from foot site to assumed CoP.
        r = torch.stack(
            (dx, dy, torch.zeros_like(dx)),
            dim=-1
        )

        # Contact moment at each foot site.
        return (
            torch.cross(r, contact_forces, dim=-1)
            * contact[..., None]
        )


    def compute_joint_torques(
        self,
        ks: KinState,
        contact_forces: torch.Tensor,
        contact_moments: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute quasi-static torque for 10 joints, matching leg_torques().

        tau_j = a_j dot [
            sum_{body in descendants(j)}
            m_b*(c_b-p_j) x (g*ez)
            - (p_foot-p_j) x f_foot
            - M_foot
        ]

        All terms are expressed in the same planning frame {P}.
        """

        if ks.axis.ndim != 3 or ks.axis.shape[1:] != (10, 3):
            raise ValueError(
                "ks.axis must have shape (B, 10, 3)"
            )

        b = ks.axis.shape[0]

        if (
            ks.anchor.shape != (b, 10, 3)
            or ks.com_body.shape != (
                b, self.kin.mass.numel(), 3
            )
            or ks.site_pos.shape != (b, 2, 3)
            or contact_forces.shape != (b, 2, 3)
        ):
            raise ValueError(
                "Incompatible KinState / contact force shapes"
            )

        if (
            contact_moments is not None
            and contact_moments.shape != (b, 2, 3)
        ):
            raise ValueError(
                "contact_moments must have shape (B, 2, 3)"
            )

        # Aggregate mass and mass-weighted CoM
        # for descendants of each joint.
        wd = (
            self.kin.desc.to(
                device=ks.com_body.device,
                dtype=ks.com_body.dtype
            )
            * self.kin.mass.to(
                device=ks.com_body.device,
                dtype=ks.com_body.dtype
            )[None, :]
        )

        msum = wd.sum(dim=1)[None, :, None]

        mc = torch.einsum(
            "jb,nbk->njk",
            wd,
            ks.com_body
        )

        up = ks.com_body.new_tensor([
            0.0,
            0.0,
            self.params.gravity
        ])

        # Gravity compensation torque.
        grav = torch.cross(
            mc - msum * ks.anchor,
            up.expand_as(mc),
            dim=-1
        )

        tau_gravity = (
            ks.axis * grav
        ).sum(dim=-1)

        # Identify the foot associated with each joint.
        idx = self.joint_to_foot.to(
            device=ks.site_pos.device
        )

        p_foot = ks.site_pos[:, idx, :]

        f_foot = contact_forces[:, idx, :]

        # Contact force moment about each joint.
        lever = torch.cross(
            p_foot - ks.anchor,
            f_foot,
            dim=-1
        )

        # Add the contact moment at the foot site.
        if contact_moments is not None:

            lever = (
                lever + contact_moments[:, idx, :]
            )

        # Total load compensation torque.
        return tau_gravity - (
            ks.axis * lever
        ).sum(dim=-1)


    def apply_compensation(
        self,
        q_ik: torch.Tensor,
        joint_torques: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (q_cmd, delta_q) in radians.

        q_cmd = q_ik + load * tau_load / servo_kp.

        Joint target clipping belongs to the downstream
        actuator/controller.
        """

        if (
            q_ik.ndim != 2
            or q_ik.shape[1] != 10
            or joint_torques.shape != q_ik.shape
        ):
            raise ValueError(
                "q_ik and joint_torques must both have shape (B, 10)"
            )

        delta_q = (
            self.params.load / self.params.servo_kp
        ) * joint_torques

        return q_ik + delta_q, delta_q


    def compute(
        self,
        q_ik: torch.Tensor,
        ks: KinState,
        contact: torch.Tensor,
        feet: torch.Tensor,
        com_acc: torch.Tensor,
        zmp: torch.Tensor,
    ) -> LoadCompensationResult:
        """Run the entire compensation pipeline for one 50 Hz control tick.

        Inputs:
          q_ik:    (B,10) IK joint targets, rad.
          ks:      final KinState returned by WholeBodyIK.solve(...).
          contact: (B,2) [left,right] support flags at t+dt.
          feet:    (B,2,3) planned foot positions at t+dt in {P}.
          com_acc: (B,2) CoM acceleration from LIPM-MPC in {P}.
          zmp:     (B,2) computed as com_xy - com_acc/(g/h).

        Note:
          Use planned feet for force distribution and CoP.
          Use ks.site_pos from IK FK for joint moment arms.
        """

        # Step 1: Compute total ground reaction force.
        total_force = self.compute_total_force(
            com_acc
        )

        # Step 2: Distribute forces between the supporting feet.
        forces = self.distribute_contact_forces(
            total_force,
            contact,
            feet,
            zmp
        )

        # Step 3: Compute contact moments.
        moments = self.compute_contact_moments(
            forces,
            contact,
            feet,
            zmp
        )

        # Step 4: Compute joint load compensation torques.
        tau = self.compute_joint_torques(
            ks,
            forces,
            moments
        )

        # Step 5: Convert compensation torques to joint offsets.
        q_cmd, delta_q = self.apply_compensation(
            q_ik,
            tau
        )

        return LoadCompensationResult(
            q_cmd=q_cmd,
            delta_q=delta_q,
            joint_torques=tau,
            contact_forces=forces,
            contact_moments=moments,
            total_force=total_force,
        )