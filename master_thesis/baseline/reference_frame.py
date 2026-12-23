import torch

from .config import BaselineConfig
from .rotation_utils import quat_multiply, quat_normalize, rotation_z


class FrameTransform:
    """SE(2) change of coordinates: old frame -> new frame.

    origin_xy: new origin expressed in the old frame [N, 2].
    yaw: new frame heading relative to the old frame [N].
    A batch may contain one point or many points per environment.
    Z is unchanged throughout.
    """

    def __init__(self, origin_xy, yaw):
        if origin_xy.ndim != 2 or origin_xy.shape[-1] != 2:
            raise ValueError('Expected origin_xy shape [N, 2]')
        if yaw.shape != (origin_xy.shape[0],):
            raise ValueError('Expected yaw shape [N]')
        if origin_xy.device != yaw.device or origin_xy.dtype != yaw.dtype:
            raise ValueError('Origin and yaw must use the same device/dtype')

        self.origin_xy = origin_xy.clone()
        self.yaw = yaw.clone()
        self.num_envs = yaw.numel()

    def _check_batch(self, x):
        if x.ndim == 0 or x.shape[0] != self.num_envs:
            raise ValueError('Invalid frame-transform batch size')

    def _yaw_like(self, x, trailing_dims):
        self._check_batch(x)
        shape = (self.num_envs,) + (1,) * (x.ndim - 1 - trailing_dims)
        return self.yaw.reshape(shape)

    def _origin_like(self, x):
        self._check_batch(x)
        shape = (self.num_envs,) + (1,) * (x.ndim - 2) + (2,)
        return self.origin_xy.reshape(shape)

    @staticmethod
    def _rotate(x, yaw):
        """Rotate XY; preserve every vertical component."""
        if x.shape[-1] not in (2, 3):
            raise ValueError('Expected XY or XYZ vectors')
        c, s = torch.cos(yaw), torch.sin(yaw)
        px, py = x[..., 0], x[..., 1]
        xy = torch.stack([
            c * px - s * py,
            s * px + c * py,
        ], dim=-1)
        if x.shape[-1] == 3:
            return torch.cat([xy, x[..., 2:3]], dim=-1)
        return xy

    @staticmethod
    def _yaw_quaternion(yaw):
        zero = torch.zeros_like(yaw)
        return torch.stack([
            torch.cos(yaw / 2.0), zero, zero,
            torch.sin(yaw / 2.0)
        ], dim=-1)

    # --------------------------------------------------------
    # Vectors (no translation)
    # --------------------------------------------------------
    def vectors_to_new(self, v):
        return self._rotate(v, -self._yaw_like(v, 1))

    def vectors_to_old(self, v):
        return self._rotate(v, self._yaw_like(v, 1))

    # --------------------------------------------------------
    # Positions (translation and rotation)
    # --------------------------------------------------------
    def points_to_new(self, p):
        shifted = torch.cat([
            p[..., :2] - self._origin_like(p),
            p[..., 2:]
        ], dim=-1)
        return self.vectors_to_new(shifted)

    def points_to_old(self, p):
        rotated = self.vectors_to_old(p)
        return torch.cat([
            rotated[..., :2] + self._origin_like(p),
            rotated[..., 2:]
        ], dim=-1)

    # --------------------------------------------------------
    # Scalar headings and 3D orientations
    # --------------------------------------------------------
    def yaw_to_new(self, yaw):
        return yaw - self._yaw_like(yaw, 0)

    def yaw_to_old(self, yaw):
        return yaw + self._yaw_like(yaw, 0)

    def rotations_to_new(self, R):
        return rotation_z(-self._yaw_like(R, 2)) @ R

    def rotations_to_old(self, R):
        return rotation_z(self._yaw_like(R, 2)) @ R

    def quaternions_to_new(self, q):
        rot = self._yaw_quaternion(-self._yaw_like(q, 1))
        return quat_normalize(quat_multiply(rot, q))

    def quaternions_to_old(self, q):
        rot = self._yaw_quaternion(self._yaw_like(q, 1))
        return quat_normalize(quat_multiply(rot, q))

    # --------------------------------------------------------
    # Nominal robot configuration and generalized velocity
    # --------------------------------------------------------
    def configuration_to_new(self, q):
        """MuJoCo q = [base XYZ, quaternion wxyz, 10 joint angles]."""
        if q.shape[-1] != 17:
            raise ValueError('Expected configuration dimension 17')
        return torch.cat([
            self.points_to_new(q[..., :3]),
            self.quaternions_to_new(q[..., 3:7]),
            q[..., 7:]
        ], dim=-1)

    def configuration_to_old(self, q):
        if q.shape[-1] != 17:
            raise ValueError('Expected configuration dimension 17')
        return torch.cat([
            self.points_to_old(q[..., :3]),
            self.quaternions_to_old(q[..., 3:7]),
            q[..., 7:]
        ], dim=-1)

    def generalized_velocity_to_new(self, v):
        """MuJoCo qvel: base linear in world, angular in base, joints."""
        if v.shape[-1] != 16:
            raise ValueError('Expected generalized velocity dimension 16')
        # Only linear base velocity is expressed in the planning frame.
        return torch.cat([
            self.vectors_to_new(v[..., :3]),
            v[..., 3:]
        ], dim=-1)

    def generalized_velocity_to_old(self, v):
        if v.shape[-1] != 16:
            raise ValueError('Expected generalized velocity dimension 16')
        return torch.cat([
            self.vectors_to_old(v[..., :3]),
            v[..., 3:]
        ], dim=-1)

    # --------------------------------------------------------
    # LIPM state: [..., 2 horizontal axes, 3 states (p, v, a)]
    # --------------------------------------------------------
    def lipm_state_to_new(self, x):
        if x.shape[-2:] != (2, 3):
            raise ValueError('Expected LIPM state shape [..., 2, 3]')
        return torch.stack([
            self.points_to_new(x[..., :, 0]),
            self.vectors_to_new(x[..., :, 1]),
            self.vectors_to_new(x[..., :, 2])
        ], dim=-1)

    def lipm_state_to_old(self, x):
        if x.shape[-2:] != (2, 3):
            raise ValueError('Expected LIPM state shape [..., 2, 3]')
        return torch.stack([
            self.points_to_old(x[..., :, 0]),
            self.vectors_to_old(x[..., :, 1]),
            self.vectors_to_old(x[..., :, 2])
        ], dim=-1)


class ReferenceFrame:
    """Keep the cumulative SE(2) transformation for each environment.

    Initially, planning coordinates == original world coordinates.
    Only the nominal frame is updated; MuJoCo data is not modified.
    """

    def __init__(self, cfg: BaselineConfig, num_envs: int = 1):
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        self.origin_world = torch.zeros(
            num_envs, 2, device=self.device, dtype=self.dtype
        )
        self.yaw_world = torch.zeros(
            num_envs, device=self.device, dtype=self.dtype
        )

    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    def reset(self, env_ids=None):
        """Restore the original world frame for selected environments."""
        ids = self._ids(env_ids)
        self.origin_world[ids] = 0.0
        self.yaw_world[ids] = 0.0

    def world_transform(self, env_ids=None):
        """Snapshot of the transform: original world -> current frame."""
        ids = self._ids(env_ids)
        return FrameTransform(
            self.origin_world[ids], self.yaw_world[ids]
        )

    def rebase(self, origin_xy, yaw, env_ids=None):
        """Define a new frame relative to the current planning frame.

        origin_xy and yaw contain only the selected environments.
        Returns the old -> new transform, for the caller to apply to
        its nominal Planner, LIPM and IK states.
        """
        ids = self._ids(env_ids)
        origin_xy = torch.as_tensor(
            origin_xy, device=self.device, dtype=self.dtype
        )
        yaw = torch.as_tensor(
            yaw, device=self.device, dtype=self.dtype
        )

        change = FrameTransform(origin_xy, yaw)
        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # Compose the frame change with the previous world transform.
        old_frame = self.world_transform(ids)
        self.origin_world[ids] = old_frame.points_to_old(origin_xy)
        self.yaw_world[ids] = old_frame.yaw_to_old(yaw)

        return change