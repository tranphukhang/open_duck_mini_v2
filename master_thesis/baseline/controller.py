import torch

from .config import BaselineConfig
from .reference_frame import ReferenceFrame
from .kinematics import RobotKinematics
from .velocity_command import VelocityCommand
from .planner.motion_planner import MotionPlanner
from .lipm_mpc import LIPMMPC
from .pose_reference import PoseReference
from .attitude_pd import AttitudePD
from .qp_ik.weighted_qp_ik import WeightedQPIK


class BaselineController:
    """Model-based walking controller, independent of physics stepping."""

    def __init__(self, cfg: BaselineConfig, model, num_envs: int = 1):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.frame = ReferenceFrame(cfg, num_envs)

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
        self.attitude_pd = AttitudePD(cfg, num_envs)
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

        self.frame.reset(ids)
        self.command.reset(ids)
        self.planner.reset(ids)
        self.mpc.reset(ids)
        self.attitude_pd.reset(ids)
        self.ik.reset(ids)
        self.tick[ids] = 0

    def home_joint_positions(self):
        """Home joint commands for the initial physical standing phase."""
        return self.kinematics.q_home[None, 7:].expand(
            self.num_envs, -1
        ).clone()

    def world_yaw(self):
        """Nominal body heading in the original world frame."""
        return self.frame.yaw_world + self.planner.yaw

    def _rebase_completed_steps(self, step_finished):
        """Change the nominal frame for environments finishing a step."""
        ids = torch.nonzero(step_finished, as_tuple=True)[0]
        if ids.numel() == 0:
            return

        # Define the new origin and heading from the committed planner.
        change = self.frame.rebase(
            self.planner.center_xy[ids],
            self.planner.yaw[ids],
            env_ids=ids
        )

        # Express each nominal module's state in that same new frame.
        self.planner.rebase(change, ids)
        self.mpc.rebase(change, ids)
        self.ik.rebase(change, ids)

    @torch.no_grad()
    def step(self, target_velocity, proposed_step_ticks=None,
             landing_correction=None, height_correction=None,
             body_position_correction=None, return_prediction=False,
             *, roll_pitch, angular_velocity,
             attitude_kp=None, attitude_kd=None,
             attitude_residual=None):
        """Calculate one control tick (50 Hz).

        target_velocity: [N, 3] = [vx, vy, wz] in nominal body frame.
        roll_pitch: [N, 2], measured roll and pitch [rad].
        angular_velocity: [N, 3], measured body-frame gyro [rad/s].
        attitude_kp, attitude_kd: optional absolute gain overrides.
        attitude_residual: optional roll/pitch residual [rad].
        Optional corrections are reserved for future RL experiments.
        The method does not advance MuJoCo physics.
        All returned references use the frame at the beginning of this tick.
        After a rebase, internal nominal states use the new frame.
        """
        current_tick = self.tick.clone()

        # Snapshot the frame used to calculate this tick's references.
        # All returned intermediate results use this same frame.
        frame_origin_world = self.frame.origin_world.clone()
        frame_yaw_world = self.frame.yaw_world.clone()

        # Attitude reference from the measured body attitude and gyro.
        # ZYX roll/pitch are unchanged by a yaw-only frame rebase.
        roll_pitch_ref = self.attitude_pd.step(
            roll_pitch,
            angular_velocity,
            kp=attitude_kp,
            kd=attitude_kd,
            residual=attitude_residual
        )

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
            body_position_correction=body_position_correction,
            frame_yaw_world=frame_yaw_world,
            roll_pitch_ref=roll_pitch_ref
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

        # 7. Change the nominal frame automatically at step boundaries.
        # The physical servo commands and MuJoCo data remain unchanged.
        self._rebase_completed_steps(step_finished)

        return {
            'tick': current_tick,
            'velocity_command': velocity_command,
            'joint_pos_ref': ik_out['joint_pos_ref'],
            'q_nom': ik_out['q_next'],
            'success': ik_out['success'],
            'step_finished': step_finished,

            # Frame of the returned references and nominal q(k+1).
            'frame_origin_world': frame_origin_world,
            'frame_yaw_world': frame_yaw_world,

            # Intermediate results for logging and future RL integration.
            'planner': plan,
            'mpc': motion,
            'roll_pitch_ref': roll_pitch_ref,
            'pose': pose,
            'ik': ik_out,
        }