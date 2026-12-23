import torch

from ..config import BaselineConfig
from ..reference_frame import FrameTransform
from ..kinematics import RobotKinematics
from ..rotation_utils import (
    quat_from_rotvec,
    quat_multiply,
    quat_normalize,
)
from .tasks import TaskBuilder
from .constraints import ConstraintBuilder
from .qp_solver import BatchedQPSolver


class WeightedQPIK:
    def __init__(self, cfg: BaselineConfig, kinematics: RobotKinematics,
                 num_envs: int = 1):
        self.cfg = cfg
        self.kin = kinematics
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.dt = cfg.control_dt

        if cfg.ik_velocity_smooth_weight <= 0:
            raise ValueError('Invalid velocity smoothing weight')

        self.tasks = TaskBuilder(cfg)
        self.constraints = ConstraintBuilder(cfg, kinematics)
        self.solver = BatchedQPSolver(cfg)
        self.I16 = torch.eye(16, device=self.device, dtype=self.dtype)

        # Current nominal configuration and previous generalized velocity.
        self.q = self.kin.q_home[None, :].expand(num_envs, -1).clone()
        self.prev_velocity = torch.zeros(
            (num_envs, 16), device=self.device, dtype=self.dtype
        )

        self.q_next = self.q.clone()
        self.next_velocity = self.prev_velocity.clone()
        self._ready = False

    def reset(self, env_ids=None):
        if self._ready:
            raise RuntimeError('Call advance() before reset()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.q[ids] = self.kin.q_home
        self.prev_velocity[ids] = 0.0
        self.q_next[ids] = self.q[ids]
        self.next_velocity[ids] = 0.0

    def rebase(self, change: FrameTransform, env_ids=None):
        """Express nominal configuration and velocity in the new frame."""
        if self._ready:
            raise RuntimeError('Call advance() before rebase()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # Only the floating-base position and orientation change.
        self.q[ids] = change.configuration_to_new(self.q[ids])
        self.q_next[ids] = change.configuration_to_new(self.q_next[ids])

        # Only the base linear velocity is in the planning frame.
        # Base-local angular velocity and joint velocities stay unchanged.
        self.prev_velocity[ids] = change.generalized_velocity_to_new(
            self.prev_velocity[ids]
        )
        self.next_velocity[ids] = change.generalized_velocity_to_new(
            self.next_velocity[ids]
        )

    def current(self):
        """Current nominal configuration q(k)."""
        return self.q.clone()

    def build_objective(self, tasks):
        """Convert the weighted task objective into QP form.

        J = 0.5 * sum(||J_i v - v_i_ref||^2_Wi)
            + 0.5 * smooth * ||v - v_previous||^2

        QP form: min 0.5 * v.T @ H @ v + g.T @ v
        """
        if not tasks:
            raise ValueError('Expected at least one task')

        # Concatenate all tasks for a batched matrix calculation.
        J = torch.cat([task.jacobian for task in tasks], dim=1)
        v_ref = torch.cat([task.velocity_ref for task in tasks], dim=1)
        weights = torch.cat([task.weight for task in tasks], dim=1)

        JT = J.transpose(-1, -2)
        smooth = self.cfg.ik_velocity_smooth_weight

        H = JT @ (weights[..., None] * J) + smooth * self.I16
        H = 0.5 * (H + H.transpose(-1, -2))
        g = -(JT @ (weights * v_ref)[..., None])[..., 0]
        g = g - smooth * self.prev_velocity
        return H, g

    def build_problem(self, pose_ref, contact):
        """Build the full QP at the current nominal configuration."""
        # 1. Forward kinematics and Jacobians.
        fk = self.kin.forward(self.q)
        jac = self.kin.jacobians(fk)

        # 2. Weighted objective from all tracking tasks.
        tasks = self.tasks.build(fk, jac, pose_ref, contact)
        H, g = self.build_objective(tasks)

        # 3. Hard contact equalities and joint bounds.
        constraints = self.constraints.build(fk, self.q, contact)

        return {
            'H': H,
            'g': g,
            'C': constraints['C'],
            'lower': constraints['lower'],
            'upper': constraints['upper'],
            'line_center': constraints['line_center'],
        }

    def integrate(self, q, velocity):
        """Integrate generalized velocity over one control interval."""
        q_next = q.clone()

        # Base linear velocity is in the planning frame.
        q_next[:, :3] = q[:, :3] + self.dt * velocity[:, :3]

        # Base angular velocity is in the local base frame.
        delta_q = quat_from_rotvec(self.dt * velocity[:, 3:6])
        q_next[:, 3:7] = quat_normalize(
            quat_multiply(q[:, 3:7], delta_q)
        )

        # Integrate the ten joint velocities.
        q_next[:, 7:] = q[:, 7:] + self.dt * velocity[:, 6:]

        # Remove only tiny numerical drift at the joint angle limits.
        q_next[:, 7:] = torch.clamp(
            q_next[:, 7:],
            min=self.kin.joint_lower,
            max=self.kin.joint_upper
        )
        return q_next

    @torch.no_grad()
    def update(self, pose_ref, contact):
        """Solve Weighted QP-IK and compute nominal q(k+1)."""
        if self._ready:
            raise RuntimeError('Call advance() before updating again')

        problem = self.build_problem(pose_ref, contact)

        # 4. Solve the constrained optimization problem.
        result = self.solver.solve(
            problem['H'], problem['g'], problem['C'],
            problem['lower'], problem['upper']
        )
        good = result['success']

        # 5. Apply only valid solutions; failed environments hold their pose.
        velocity = torch.where(good[:, None], result['velocity'], 0.0)
        q_next = self.integrate(self.q, velocity)
        self.q_next = torch.where(good[:, None], q_next, self.q)
        self.next_velocity = velocity
        self._ready = True

        return {
            'q_next': self.q_next.clone(),
            'joint_pos_ref': self.q_next[:, 7:].clone(),
            'generalized_velocity': velocity.clone(),
            'success': good,
            'equality_residual': result['equality_residual'],
            'bound_residual': result['bound_residual'],
            'iterations': result['iterations'],
        }

    def advance(self):
        """Store q(k+1) and v(k) for the next QP-IK cycle."""
        if not self._ready:
            raise RuntimeError('Call update() before advance()')

        self.q = self.q_next.clone()
        self.prev_velocity = self.next_velocity.clone()
        self._ready = False