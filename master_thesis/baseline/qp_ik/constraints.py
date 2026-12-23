import torch

from ..config import BaselineConfig
from ..kinematics import RobotKinematics


class ConstraintBuilder:
    def __init__(self, cfg: BaselineConfig, kinematics: RobotKinematics):
        self.cfg = cfg
        self.kin = kinematics
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.dt = cfg.control_dt

        if cfg.ik_max_joint_speed <= 0:
            raise ValueError('Invalid joint speed limit')

        # Offset from L6_new/R6_new to the center of the contact line.
        # Positive local Y for the left foot, negative for the right foot.
        self.line_offset = self._tensor([
            cfg.contact_line_lateral_offset,
            -cfg.contact_line_lateral_offset
        ])

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.device, dtype=self.dtype
        )

    def line_contact(self, fk, contact):
        """Construct hard line-contact equalities C @ v = 0.

        Each stance foot contributes 5 rows:
        - 3 translational velocity constraints at the line center.
        - 2 angular velocity constraints around local Y and Z.

        Rotation around local X is unconstrained.
        """
        N = fk['body_pos'].shape[0]
        contact = torch.as_tensor(
            contact, device=self.device, dtype=torch.bool
        )
        if contact.shape != (N, 2):
            raise ValueError('Expected contact shape [N, 2]')

        # 1. Center of each contact line in the planning frame.
        R = fk['feet_rot']
        y_axis = R[..., :, 1]
        line_center = fk['feet_pos'] + (
            self.line_offset[None, :, None] * y_axis
        )

        # 2. Geometric Jacobian at the line center.
        J_line = self.kin.point_jacobians(
            fk, line_center, self.kin.foot_ancestors
        )
        Jp = J_line[:, :, :3, :]
        Jr = J_line[:, :, 3:, :]

        # 3. Express angular velocity in the local foot frame.
        Jr_local = R.transpose(-1, -2) @ Jr

        # 4. Select three translational and two angular rows.
        # Local X angular row is intentionally omitted.
        C = torch.cat([Jp, Jr_local[:, :, 1:, :]], dim=2)

        # 5. Remove swing-foot constraints by setting their rows to zero.
        # Final shape remains [N, 10, 16] for the batched QP solver.
        C = (C * contact[:, :, None, None]).reshape(N, 10, 16)

        return C, line_center

    def joint_bounds(self, q):
        """Combine joint velocity bounds and next-tick position limits."""
        q = self._tensor(q)
        if q.ndim != 2 or q.shape[1] != 17:
            raise ValueError('Expected q shape [N, 17]')

        q_joint = q[:, 7:]
        vmax = self.cfg.ik_max_joint_speed

        # q_min <= q(k) + dt * joint_velocity <= q_max
        position_lower = (self.kin.joint_lower - q_joint) / self.dt
        position_upper = (self.kin.joint_upper - q_joint) / self.dt

        # Intersect the position-derived bounds with [-vmax, +vmax].
        lower = torch.maximum(
            torch.full_like(q_joint, -vmax), position_lower
        )
        upper = torch.minimum(
            torch.full_like(q_joint, vmax), position_upper
        )
        return lower, upper

    def build(self, fk, q, contact):
        """Return all current hard constraints for the QP solver."""
        C, line_center = self.line_contact(fk, contact)
        lower, upper = self.joint_bounds(q)

        return {
            'C': C,
            'lower': lower,
            'upper': upper,
            'line_center': line_center,
        }