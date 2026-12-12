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
    """Convert GPU world states to the environment-local planning frame."""

    def __init__(self, env: ManagerBasedRlEnv):

        self.env = env
        self.robot = env.scene[ROBOT_NAME]
        self.num_envs = env.num_envs
        self.device = torch.device(env.device)

        self.com_pos_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_POS_SENSOR_NAME}"
        ]

        self.com_vel_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
        ]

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

        names = tuple(self.robot.joint_names)

        if len(names) != len(JOINT_NAMES):
            raise ValueError(
                f"Expected {len(JOINT_NAMES)} joints, "
                f"got {len(names)}"
            )

        self.joint_ids = torch.tensor(
            [names.index(name) for name in JOINT_NAMES],
            dtype=torch.long,
            device=self.device,
        )

    def _read_ground_truth_components(self):

        return (
            self.com_pos_sensor.data.to(dtype=torch.float32),

            self.com_vel_sensor.data.to(
                dtype=torch.float32
            ).clone(),

            self.env.sim.data.site_xpos[
                :, self.foot_site_ids, :
            ].to(dtype=torch.float32),

            self.env.scene.env_origins.to(
                dtype=torch.float32
            ),
        )

    @torch.no_grad()
    def read_base_pose(self):
        """Return actual base position and rotation in {P}."""

        data = self.env.sim.data

        origins = self.env.scene.env_origins.to(
            dtype=torch.float32
        )

        base_pos = data.xpos[
            :, self.base_id, :
        ].to(dtype=torch.float32) - origins

        base_rot = data.xmat[
            :, self.base_id
        ].reshape(
            self.num_envs, 3, 3
        ).to(dtype=torch.float32).clone()

        return base_pos, base_rot

    @torch.no_grad()
    def read_ground_truth(self):

        com, vel, feet, origins = (
            self._read_ground_truth_components()
        )

        return GroundTruthState.from_world_tensors(
            com_pos_w=com,
            com_vel_w=vel,
            feet_pos_w=feet,
            env_origins_w=origins,
        )

    @torch.no_grad()
    def read_robot_state(self):

        com, vel, feet, origins = (
            self._read_ground_truth_components()
        )

        base_pos, base_rot = self.read_base_pose()

        q = self.robot.data.joint_pos[
            :, self.joint_ids
        ].to(dtype=torch.float32)

        return RobotState.from_tensors(
            com_pos=com - origins,
            com_vel=vel,
            feet_pos=feet - origins[:, None, :],
            base_pos=base_pos,
            base_rot=base_rot,
            joint_pos=q,
        )