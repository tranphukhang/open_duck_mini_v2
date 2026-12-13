from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from ..model_based.walk_controller import WalkConfig, WalkController, WalkOutput
from .robot_cfg import ROBOT_XML, JOINT_NAMES
from .state_adapter import StateAdapter
from ..cp_support_observation import support_relative_com_xy

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class ModelBasedManager:
    """Own a two-stage, batched Model-Based controller for MJLab."""

    def __init__(self, env: ManagerBasedRlEnv, config: WalkConfig | None = None):
        self.env = env
        self.num_envs = env.num_envs
        self.device = torch.device(env.device)
        self.config = config if config is not None else WalkConfig()

        if not math.isclose(self.config.dt, env.step_dt, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Controller dt {self.config.dt} != environment dt {env.step_dt}")

        self.adapter = StateAdapter(env)
        self.nominal_model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        self.controller = WalkController(
            model=self.nominal_model, num_envs=self.num_envs,
            config=self.config, device=self.device,
        )
        self.q_mb = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)), dtype=torch.float32, device=self.device,
        )

        # Allocate before MJLab probes observation dimensions.
        self.dcm_error = self.q_mb.new_zeros((self.num_envs, 2))
        self.com_lin_vel_xy = self.q_mb.new_zeros((self.num_envs, 2))
        self.com_support_pos_xy = self.q_mb.new_zeros((self.num_envs, 2))
        self.gait_phase = self.q_mb.new_zeros((self.num_envs, 2))
        self.gait_phase[:, 1] = 1.0
        self.actual_foot_positions_b = self.q_mb.new_zeros((self.num_envs, 6))
        self.output: WalkOutput | None = None
        self.initialized = False
        self.prepared = False

    @staticmethod
    def points_to_body(points_p, base_pos_p, base_rot_p):
        """Row-vector convention: p_B = (p_P - base_pos_P) @ R_PB."""
        return torch.bmm(points_p - base_pos_p[:, None, :], base_rot_p)

    @torch.no_grad()
    def _update_observation_buffers(self, state):
        controller = self.controller
        scheduler = controller.scheduler
        # DCM errors are prepared at t_k before the policy action.
        omega = controller.capture_point.omega
        self.dcm_error.copy_(
            controller.com_position_error + controller.com_velocity_error / omega
        )
        self.com_lin_vel_xy.copy_(state.com_vel[:, :2])
        self.com_support_pos_xy.copy_(support_relative_com_xy(
            state.com_relative_to_feet, controller.contact,
        ))
        # Scheduler phase at t_k, before policy inference.
        self.gait_phase.copy_(scheduler.gait_phase())
        base_pos_p, base_rot_p = self.adapter.read_base_pose()
        feet_b = self.points_to_body(state.feet_pos, base_pos_p, base_rot_p)
        self.actual_foot_positions_b.copy_(feet_b.reshape(self.num_envs, 6))

    @torch.no_grad()
    def reset(self, env_ids=None):
        state = self.adapter.read_robot_state()
        if env_ids is None:
            self.controller.reset_from_state(state)
            self.initialized = True
            self.output = None
        else:
            if not self.initialized or self.prepared:
                raise RuntimeError("Partial reset requires an initialized, finished tick")
            self.controller.reset_from_state(state, env_ids=env_ids)
            # Keep output of the executed tick for transition diagnostics.
        ids = slice(None) if env_ids is None else env_ids
        feet_b = self.points_to_body(state.feet_pos[ids], state.base_pos[ids], state.base_rot[ids])
        self.dcm_error[ids] = 0.0
        self.com_lin_vel_xy[ids] = state.com_vel[ids, :2]
        self.com_support_pos_xy[ids] = support_relative_com_xy(
            state.com_relative_to_feet[ids], self.controller.contact[ids],
        )
        self.gait_phase[ids] = 0.0
        self.gait_phase[ids, 1] = 1.0
        self.actual_foot_positions_b[ids] = feet_b.flatten(start_dim=1)
        self.q_mb.copy_(self.controller.last_q_cmd)
        self.prepared = False

    @torch.no_grad()
    def prepare(self, velocity_command):
        if not self.initialized or self.prepared:
            raise RuntimeError("Invalid Model-Based preparation state")
        state = self.adapter.read_ground_truth()
        self.controller.prepare_from_state(state, velocity_command)
        self._update_observation_buffers(state)
        self.prepared = True

    @torch.no_grad()
    def step_prepared(self, *, cp_gain=None, swing_height=None, step_ticks=None):
        if not self.prepared:
            raise RuntimeError("Call prepare() before step_prepared()")
        self.output = self.controller.step_prepared(
            cp_gain=cp_gain, swing_height=swing_height, step_ticks=step_ticks,
        )
        self.q_mb.copy_(self.output.q_cmd)
        self.prepared = False
        return self.output
