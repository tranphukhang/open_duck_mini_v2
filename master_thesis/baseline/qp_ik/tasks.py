from dataclasses import dataclass
import torch

from ..config import BaselineConfig
from ..rotation_utils import rotation_vector


@dataclass(frozen=True)
class IKTask:
    name: str
    jacobian: torch.Tensor       # [N, task_dim, 16]
    velocity_ref: torch.Tensor   # [N, task_dim]
    weight: torch.Tensor         # [N, task_dim]


class TaskBuilder:
    def __init__(self, cfg: BaselineConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.dt = cfg.control_dt

        self.body_position_weights = self._tensor(cfg.ik_body_position_weights)
        self.body_orientation_weights = self._tensor(cfg.ik_body_orientation_weights)
        self.swing_position_weights = self._tensor(cfg.ik_swing_position_weights)
        self.swing_orientation_weights = self._tensor(cfg.ik_swing_orientation_weights)

        for w in (
            self.body_position_weights, self.body_orientation_weights,
            self.swing_position_weights, self.swing_orientation_weights
        ):
            if w.shape != (3,) or bool((w < 0).any()):
                raise ValueError('Expected three nonnegative task weights')

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.device, dtype=self.dtype
        )

    def body_position_task(self, fk, jac, pose_ref):
        """Body position tracking in the planning frame."""
        N = fk['body_pos'].shape[0]
        error = pose_ref['body_pos_ref'] - fk['body_pos']

        return IKTask(
            name='body_position',
            jacobian=jac['J_body'][:, :3, :],
            velocity_ref=error / self.dt,
            weight=self.body_position_weights[None].expand(N, -1)
        )

    def body_orientation_task(self, fk, jac, pose_ref):
        """Body orientation tracking in the planning frame."""
        N = fk['body_pos'].shape[0]
        R = fk['body_rot']
        R_ref = pose_ref['body_rot_ref']

        # Orientation error expressed as a rotation vector.
        error = rotation_vector(R_ref @ R.transpose(-1, -2))

        return IKTask(
            name='body_orientation',
            jacobian=jac['J_body'][:, 3:, :],
            velocity_ref=error / self.dt,
            weight=self.body_orientation_weights[None].expand(N, -1)
        )

    def swing_position_task(self, fk, jac, pose_ref, contact):
        """Swing-foot position tracking in the planning frame."""
        N = fk['body_pos'].shape[0]
        error = pose_ref['feet_pos_ref'] - fk['feet_pos']
        Jp = jac['J_feet'][:, :, :3, :]

        # A stance foot has zero tracking weight.
        swing = (~contact).to(self.dtype)
        w = self.swing_position_weights[None, None, :] * swing[:, :, None]

        return IKTask(
            name='swing_position',
            jacobian=Jp.reshape(N, 6, 16),
            velocity_ref=(error / self.dt).reshape(N, 6),
            weight=w.reshape(N, 6)
        )

    def swing_orientation_task(self, fk, jac, pose_ref, contact):
        """Swing-foot orientation tracking in each local foot frame."""
        N = fk['body_pos'].shape[0]
        R = fk['feet_rot']
        R_ref = pose_ref['feet_rot_ref']
        RT = R.transpose(-1, -2)

        # Calculate the orientation error in the planning frame.
        error_world = rotation_vector(R_ref @ RT)

        # Convert both error and angular Jacobian into local foot frames.
        error_local = (RT @ error_world[..., None]).squeeze(-1)
        Jr_local = RT @ jac['J_feet'][:, :, 3:, :]

        swing = (~contact).to(self.dtype)
        w = self.swing_orientation_weights[None, None, :] * swing[:, :, None]

        return IKTask(
            name='swing_orientation',
            jacobian=Jr_local.reshape(N, 6, 16),
            velocity_ref=(error_local / self.dt).reshape(N, 6),
            weight=w.reshape(N, 6)
        )

    def build(self, fk, jac, pose_ref, contact):
        """Return all task terms for the weighted objective."""
        N = fk['body_pos'].shape[0]
        contact = torch.as_tensor(
            contact, device=self.device, dtype=torch.bool
        )
        if contact.shape != (N, 2):
            raise ValueError('Expected contact shape [N, 2]')

        pose = {
            name: self._tensor(pose_ref[name])
            for name in (
                'body_pos_ref', 'body_rot_ref',
                'feet_pos_ref', 'feet_rot_ref'
            )
        }
        if pose['body_pos_ref'].shape != (N, 3):
            raise ValueError('Invalid body position reference')
        if pose['body_rot_ref'].shape != (N, 3, 3):
            raise ValueError('Invalid body orientation reference')
        if pose['feet_pos_ref'].shape != (N, 2, 3):
            raise ValueError('Invalid foot position reference')
        if pose['feet_rot_ref'].shape != (N, 2, 3, 3):
            raise ValueError('Invalid foot orientation reference')

        # Add new tasks here without changing the QP solver.
        return [
            self.body_position_task(fk, jac, pose),
            self.body_orientation_task(fk, jac, pose),
            self.swing_position_task(fk, jac, pose, contact),
            self.swing_orientation_task(fk, jac, pose, contact),
        ]