from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..model_based.state_estimate import (
    GroundTruthState,
    RobotState,
)

from .robot_cfg import (
    ROBOT_NAME,
    BASE_BODY_NAME,
    JOINT_NAMES,
    FOOT_SITE_NAMES,
    COM_POS_SENSOR_NAME,
    COM_VEL_SENSOR_NAME,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class StateAdapter:
    """Convert MJLab GPU states into Model-Based controller inputs."""

    def __init__(self, env: ManagerBasedRlEnv):

        self.env = env
        self.robot = env.scene[ROBOT_NAME]

        self.num_envs = env.num_envs
        self.device = torch.device(env.device)

        # ----------------------------------------------------
        # 1. COM SENSORS
        # ----------------------------------------------------

        self.com_pos_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_POS_SENSOR_NAME}"
        ]

        self.com_vel_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
        ]

        # ----------------------------------------------------
        # 2. BODY AND FOOT SITE INDICES
        # ----------------------------------------------------

        model = env.sim.mj_model

        self.base_id = int(
            model.body(
                f"{ROBOT_NAME}/{BASE_BODY_NAME}"
            ).id
        )

        self.foot_site_ids = torch.tensor(
            [
                model.site(f"{ROBOT_NAME}/{name}").id
                for name in FOOT_SITE_NAMES
            ],
            dtype=torch.long,
            device=self.device,
        )

        # ----------------------------------------------------
        # 3. JOINT INDICES
        # ----------------------------------------------------

        # Entity-local indices, ordered exactly as Model-Based.
        robot_joint_names = tuple(self.robot.joint_names)

        if len(robot_joint_names) != len(JOINT_NAMES):
            raise ValueError(
                f"Expected {len(JOINT_NAMES)} joints, "
                f"got {len(robot_joint_names)}"
            )

        self.joint_ids = torch.tensor(
            [
                robot_joint_names.index(name)
                for name in JOINT_NAMES
            ],
            dtype=torch.long,
            device=self.device,
        )

    # ========================================================
    # 4. GROUND TRUTH COMPONENTS
    # ========================================================

    def _read_ground_truth_components(self):

        # Whole-robot CoM position in world frame.
        com_pos_w = self.com_pos_sensor.data.to(
            dtype=torch.float32
        )

        # Whole-robot CoM velocity in world frame.
        com_vel_w = self.com_vel_sensor.data.to(
            dtype=torch.float32
        ).clone()

        # Foot site positions in world frame.
        # Foot order: left, right.
        feet_pos_w = self.env.sim.data.site_xpos[
            :, self.foot_site_ids, :
        ].to(dtype=torch.float32)

        # Fixed origin of each environment.
        env_origins_w = self.env.scene.env_origins.to(
            dtype=torch.float32
        )

        return (
            com_pos_w,
            com_vel_w,
            feet_pos_w,
            env_origins_w,
        )

    # ========================================================
    # 5. RUNTIME GROUND TRUTH STATE
    # ========================================================

    @torch.no_grad()
    def read_ground_truth(self) -> GroundTruthState:
        """Read the state required by step_from_state()."""

        (
            com_pos_w,
            com_vel_w,
            feet_pos_w,
            env_origins_w,
        ) = self._read_ground_truth_components()

        return GroundTruthState.from_world_tensors(
            com_pos_w=com_pos_w,
            com_vel_w=com_vel_w,
            feet_pos_w=feet_pos_w,
            env_origins_w=env_origins_w,
        )

    # ========================================================
    # 6. FULL ROBOT STATE FOR RESET
    # ========================================================

    @torch.no_grad()
    def read_robot_state(self) -> RobotState:
        """Read the full state required by reset_from_state()."""

        (
            com_pos_w,
            com_vel_w,
            feet_pos_w,
            env_origins_w,
        ) = self._read_ground_truth_components()

        # Root link origin, not root link CoM.
        base_pos_w = self.env.sim.data.xpos[
            :, self.base_id, :
        ].to(dtype=torch.float32)

        # Rotation from body frame to world frame.
        base_rot_w = self.env.sim.data.xmat[
            :, self.base_id
        ].reshape(
            self.num_envs, 3, 3
        ).to(dtype=torch.float32).clone()

        # Joint positions in Model-Based controller order.
        joint_pos = self.robot.data.joint_pos[
            :, self.joint_ids
        ].to(dtype=torch.float32)

        return RobotState.from_world_tensors(
            com_pos_w=com_pos_w,
            com_vel_w=com_vel_w,
            feet_pos_w=feet_pos_w,
            base_pos_w=base_pos_w,
            base_rot_w=base_rot_w,
            joint_pos=joint_pos,
            env_origins_w=env_origins_w,
        )