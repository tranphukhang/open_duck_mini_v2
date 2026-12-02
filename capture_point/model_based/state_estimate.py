"""Ground Truth state interface and MuJoCo adapter for Open Duck Mini V2.

All positions and velocities used by the walking core must be in a stationary
planning frame with axes parallel to world (the current controller convention).
The original estimator.update() interface is preserved for run_common/plotter.
RobotState can also be constructed directly from batched GPU tensors.
"""
from dataclasses import dataclass

import mujoco
import numpy as np
import torch


def _check_origins(com_pos_w, env_origins_w):
    if (com_pos_w.ndim != 2 or com_pos_w.shape[1] != 3 or
            env_origins_w.shape != com_pos_w.shape or
            env_origins_w.device != com_pos_w.device or
            env_origins_w.dtype != com_pos_w.dtype):
        raise ValueError("env_origins_w must match com_pos_w (B,3), device and dtype")


@dataclass
class GroundTruthState:
    """Ground Truth in {P}; foot order: left, right."""
    com_pos: torch.Tensor                # (B,3), m
    com_vel: torch.Tensor                # (B,3), m/s
    feet_pos: torch.Tensor               # (B,2,3), m
    com_relative_to_feet: torch.Tensor    # (B,2,3), m
    valid: torch.Tensor                  # (B,), bool

    @classmethod
    def from_world_tensors(cls, com_pos_w, com_vel_w, feet_pos_w, env_origins_w, *, valid=None):
        """Convert world positions to per-environment fixed origins.

        All tensors stay on device; axes remain parallel to world. Origins
        must be fixed for the episode (not the moving root position).
        Velocities are unchanged by a constant translation.
        """
        _check_origins(com_pos_w, env_origins_w)
        return cls.from_tensors(com_pos_w - env_origins_w, com_vel_w,
                                feet_pos_w - env_origins_w[:, None, :], valid=valid)

    @classmethod
    def from_tensors(cls, com_pos, com_vel, feet_pos, *, valid=None):
        """Build the runtime input without CPU transfers; all inputs same device.

        Inputs are floating-point batched tensors (float32 for WalkController).
        An optional external validity mask is combined with finite checks.
        """
        b = com_pos.shape[0]
        if com_pos.shape != (b, 3) or com_vel.shape != (b, 3) or feet_pos.shape != (b, 2, 3):
            raise ValueError("Expected com_pos/com_vel (B,3), feet_pos (B,2,3)")
        if any(x.device != com_pos.device or x.dtype != com_pos.dtype for x in (com_vel, feet_pos)):
            raise ValueError("Ground truth tensors must share device and dtype")
        rel = com_pos[:, None, :] - feet_pos
        finite = (torch.isfinite(com_pos).all(1) & torch.isfinite(com_vel).all(1)
                  & torch.isfinite(feet_pos).all((1, 2)) & torch.isfinite(rel).all((1, 2)))
        if valid is not None:
            if valid.shape != (b,) or valid.device != com_pos.device or valid.dtype != torch.bool:
                raise ValueError("valid must be a boolean (B,) tensor on the same device")
            finite = finite & valid
        return cls(com_pos, com_vel, feet_pos, rel, finite)


@dataclass
class RobotState(GroundTruthState):
    """Full reset input; all poses expressed in the same frame as CoM/feet."""
    base_pos: torch.Tensor                # (B,3), root link origin, not root CoM
    base_rot: torch.Tensor                # (B,3,3), R_PB
    joint_pos: torch.Tensor               # (B,10), rad; JOINT_NAMES order

    @classmethod
    def from_world_tensors(cls, com_pos_w, com_vel_w, feet_pos_w, base_pos_w,
                           base_rot_w, joint_pos, env_origins_w, *, valid=None):
        """Full reset state in the environment-local, world-aligned frame."""
        _check_origins(com_pos_w, env_origins_w)
        return cls.from_tensors(com_pos_w - env_origins_w, com_vel_w,
                                feet_pos_w - env_origins_w[:, None, :],
                                base_pos_w - env_origins_w, base_rot_w,
                                joint_pos, valid=valid)

    @classmethod
    def from_tensors(cls, com_pos, com_vel, feet_pos, base_pos, base_rot, joint_pos, *, valid=None):
        ground = GroundTruthState.from_tensors(com_pos, com_vel, feet_pos, valid=valid)
        b = com_pos.shape[0]
        for name, x, shape in (("base_pos", base_pos, (b, 3)),
                               ("base_rot", base_rot, (b, 3, 3)),
                               ("joint_pos", joint_pos, (b, 10))):
            if x.shape != shape or x.device != com_pos.device or x.dtype != com_pos.dtype:
                raise ValueError(f"{name} must have shape {shape}, same device and dtype as CoM")
        finite = (ground.valid & torch.isfinite(base_pos).all(1)
                  & torch.isfinite(base_rot).all((1, 2)) & torch.isfinite(joint_pos).all(1))
        return cls(ground.com_pos, ground.com_vel, ground.feet_pos,
                   ground.com_relative_to_feet, finite, base_pos, base_rot, joint_pos)


class GroundTruthStateEstimator:
    """CPU MuJoCo adapter. The tensor core never calls it during step_from_state."""

    def __init__(self, model: mujoco.MjModel, device="cpu", base_body="base_link",
                 foot_sites=("L6_IK", "R6_IK")):
        self.model = model
        self.device = torch.device(device)
        try:
            self.base_id = int(model.body(base_body).id)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Body {base_body!r} was not found in MuJoCo model") from exc
        if len(foot_sites) != 2 or foot_sites[0] == foot_sites[1]:
            raise ValueError("foot_sites must be (left_site_name, right_site_name)")
        try:
            self.foot_site_ids = tuple(int(model.site(name).id) for name in foot_sites)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Required foot sites not found: {foot_sites}") from exc

    @staticmethod
    def _as_data_list(data):
        if isinstance(data, (list, tuple)):
            if not data:
                raise ValueError("data list cannot be empty")
            return data
        return [data]

    def _to_tensor(self, values):
        return torch.as_tensor(np.stack(values, axis=0), dtype=torch.float32,
                               device=self.device).clone()

    def get_com_position(self, data):
        return self._to_tensor([d.subtree_com[self.base_id].copy() for d in self._as_data_list(data)])

    def get_com_velocity(self, data):
        values = []
        for d in self._as_data_list(data):
            mujoco.mj_subtreeVel(self.model, d)
            values.append(d.subtree_linvel[self.base_id].copy())
        return self._to_tensor(values)

    def get_foot_position(self, data):
        return self._to_tensor([d.site_xpos[list(self.foot_site_ids)].copy()
                                for d in self._as_data_list(data)])

    def update(self, data, origin_world=None, rotation_world_from_plan=None):
        """Original API: transform world CoM and feet into a stationary frame."""
        com_world = self.get_com_position(data)
        vel_world = self.get_com_velocity(data)
        feet_world = self.get_foot_position(data)
        B = com_world.shape[0]
        dtype, device = com_world.dtype, com_world.device
        if origin_world is None:
            origin = torch.zeros((B, 3), dtype=dtype, device=device)
        else:
            origin = torch.as_tensor(origin_world, dtype=dtype, device=device)
            if origin.shape == (3,):
                origin = origin.unsqueeze(0).expand(B, -1)
            if origin.shape != (B, 3):
                raise ValueError(f"origin_world must have shape (3,) or ({B},3)")
        if rotation_world_from_plan is None:
            R_wp = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(B, -1, -1)
        else:
            R_wp = torch.as_tensor(rotation_world_from_plan, dtype=dtype, device=device)
            if R_wp.shape == (3, 3):
                R_wp = R_wp.unsqueeze(0).expand(B, -1, -1)
            if R_wp.shape != (B, 3, 3):
                raise ValueError(f"rotation_world_from_plan must have shape (3,3) or ({B},3,3)")
        R_pw = R_wp.transpose(-1, -2)
        com_pos = (R_pw @ (com_world - origin).unsqueeze(-1)).squeeze(-1)
        com_vel = (R_pw @ vel_world.unsqueeze(-1)).squeeze(-1)
        feet_pos = (R_pw[:, None] @ (feet_world - origin[:, None, :]).unsqueeze(-1)).squeeze(-1)
        return GroundTruthState.from_tensors(com_pos, com_vel, feet_pos)

    def read_robot_state(self, data, joint_qpos_addresses, *, q_home=None):
        """Read reset state in {W}. q_home override retains legacy reset semantics."""
        ds = self._as_data_list(data)
        gt = self.update(ds)
        base_pos = self._to_tensor([d.xpos[self.base_id].copy() for d in ds])
        base_rot = self._to_tensor([d.xmat[self.base_id].copy().reshape(3, 3) for d in ds])
        if q_home is None:
            joint_pos = self._to_tensor([d.qpos[joint_qpos_addresses].copy() for d in ds])
        else:
            joint_pos = torch.as_tensor(q_home, dtype=torch.float32, device=self.device)
            if joint_pos.shape == (10,) and len(ds) == 1:
                joint_pos = joint_pos.unsqueeze(0)
        # Avoid changing the original GT position/velocity computation.
        return RobotState.from_tensors(gt.com_pos, gt.com_vel, gt.feet_pos,
                                       base_pos, base_rot, joint_pos, valid=gt.valid)
