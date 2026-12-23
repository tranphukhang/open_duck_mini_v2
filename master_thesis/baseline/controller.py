import torch

from .config import BaselineConfig
from .kinematics import RobotKinematics
from .velocity_command import VelocityCommand
from .planner.motion_planner import MotionPlanner
from .lipm_mpc import LIPMMPC
from .pose_reference import PoseReference
from .qp_ik.weighted_qp_ik import WeightedQPIK


class BaselineController:
    """Model-based walking controller, independent of physics stepping."""

    def __init__(self, cfg: BaselineConfig, model, num_envs: int = 1):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        # Read the robot model and its actual home configuration.
        self.kinematics = RobotKinematics(cfg, model)
        self.home = self.kinematics.home()

        # Initialize independent control modules.
        self.command = VelocityCommand(cfg, num_envs)
        self.planner = MotionPlanner(
            cfg,
            home_feet=self.home['feet_pos'][0],
            num_envs=num_envs,
            home_yaw=self.home['feet_yaw'][0]
        )
        self.mpc = LIPMMPC(
            cfg,
            initial_com_xy=self.home['com_pos'][0, :2],
            num_envs=num_envs
        )
        self.pose_reference = PoseReference(cfg, self.kinematics)
        self.ik = WeightedQPIK(cfg, self.kinematics, num_envs)

        self.tick = torch.zeros(
            num_envs, device=self.device, dtype=torch.long
        )

    def reset(self, env_ids=None):
        """Reset selected nominal environments, without resetting MuJoCo."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.command.reset(ids)
        self.planner.reset(ids)
        self.mpc.reset(ids)
        self.ik.reset(ids)
        self.tick[ids] = 0

    def home_joint_positions(self):
        """Home joint commands for the initial physical standing phase."""
        return self.kinematics.q_home[None, 7:].expand(
            self.num_envs, -1
        ).clone()

    @torch.no_grad()
    def step(self, target_velocity, proposed_step_ticks=None,
             landing_correction=None, height_correction=None,
             body_position_correction=None, return_prediction=False):
        """Calculate one control tick (50 Hz).

        target_velocity: [N, 3] = [vx, vy, wz] in nominal body frame.
        Optional corrections are reserved for future RL experiments.
        The method does not advance MuJoCo physics.
        """
        current_tick = self.tick.clone()

        # 1. Velocity command and ramp.
        self.command.set_target(target_velocity)
        velocity_command = self.command.current()

        # 2. Contact schedule, foot trajectory and ZMP prediction.
        plan = self.planner.update(
            self.command,
            prediction_ticks=self.cfg.lipm_prediction_steps,
            proposed_step_ticks=proposed_step_ticks,
            landing_correction=landing_correction,
            height_correction=height_correction
        )

        # 3. LIPM-MPC updates the nominal CoM trajectory.
        motion = self.mpc.update(
            plan['zmp_preview'],
            plan['velocity_xy_preview'],
            return_prediction=return_prediction
        )

        # 4. Build body and foot pose references at k+1.
        pose = self.pose_reference.compute(
            motion['com_xy_ref'],
            plan['center_xy_ref'],
            plan['yaw_ref'],
            plan['feet_pos_ref'],
            plan['feet_yaw_ref'],
            body_position_correction=body_position_correction
        )

        # 5. Solve Weighted QP-IK using the contact phase at tick k.
        ik_out = self.ik.update(pose, plan['phase']['contact'])

        # 6. Commit nominal states for the next control tick.
        self.command.advance()
        self.planner.advance()
        self.mpc.advance()
        self.ik.advance()
        self.tick += 1

        # The event is true only when a step has just been completed.
        step_finished = self.planner.scheduler.current()['step_finished']

        return {
            'tick': current_tick,
            'velocity_command': velocity_command,
            'joint_pos_ref': ik_out['joint_pos_ref'],
            'q_nom': ik_out['q_next'],
            'success': ik_out['success'],
            'step_finished': step_finished,

            # Intermediate results for logging and future RL integration.
            'planner': plan,
            'mpc': motion,
            'pose': pose,
            'ik': ik_out,
        }