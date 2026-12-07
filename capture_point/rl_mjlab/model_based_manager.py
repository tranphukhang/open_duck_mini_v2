from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from ..model_based.walk_controller import (
    WalkConfig,
    WalkController,
    WalkOutput,
)

from .robot_cfg import ROBOT_XML, JOINT_NAMES
from .state_adapter import StateAdapter

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class ModelBasedManager:
    """Own a two-stage, batched Model-Based controller for MJLab."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        config: WalkConfig | None = None,
    ):

        self.env = env
        self.num_envs = env.num_envs
        self.device = torch.device(env.device)

        self.config = (
            config if config is not None else WalkConfig()
        )

        if not math.isclose(
            self.config.dt,
            env.step_dt,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Controller dt {self.config.dt} "
                f"!= environment dt {env.step_dt}"
            )

        self.adapter = StateAdapter(env)

        self.nominal_model = mujoco.MjModel.from_xml_path(
            str(ROBOT_XML)
        )

        self.controller = WalkController(
            model=self.nominal_model,
            num_envs=self.num_envs,
            config=self.config,
            device=self.device,
        )

        self.q_mb = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)),
            dtype=torch.float32,
            device=self.device,
        )

        # Observation buffers.
        # These must exist before MJLab builds its managers.

        self.swing_phase = self.q_mb.new_zeros(
            (self.num_envs, 2)
        )

        self.planned_footholds_b = self.q_mb.new_zeros(
            (self.num_envs, 4)
        )

        self.actual_foot_positions_b = self.q_mb.new_zeros(
            (self.num_envs, 6)
        )

        self.reference_foot_positions_b = self.q_mb.new_zeros(
            (self.num_envs, 6)
        )

        # Reference produced by the previous controller tick,
        # corresponding to the current control time.
        self.reference_foot_positions_p = self.q_mb.new_zeros(
            (self.num_envs, 2, 3)
        )

        self.batch_ids = torch.arange(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self.output: WalkOutput | None = None

        self.initialized = False
        self.prepared = False

    @staticmethod
    def points_to_body(points_p, base_pos_p, base_rot_p):
        """Transform batched points from {P} to {B}.

        points_p:   (B, N, 3)
        base_pos_p: (B, 3)
        base_rot_p: (B, 3, 3), R_PB
        """

        relative_pos = (
            points_p - base_pos_p[:, None, :]
        )

        # Row-vector convention:
        # p_B = (p_P - base_pos_P) @ R_PB
        return torch.bmm(
            relative_pos,
            base_rot_p,
        )

    @torch.no_grad()
    def _update_observation_buffers(self, state):

        controller = self.controller
        scheduler = controller.scheduler
        planner = controller.planner

        b = self.batch_ids

        # --------------------------------------------------
        # 1. Actual base pose
        # --------------------------------------------------

        base_pos_p, base_rot_p = (
            self.adapter.read_base_pose()
        )

        # --------------------------------------------------
        # 2. Swing phase, left and right
        # --------------------------------------------------

        t = scheduler.t

        j_now = scheduler.step_index(t)

        local_time = scheduler.local_time_phase(
            t, j_now
        )

        stance = scheduler.stance_feet(j_now)
        swing = 1 - stance

        _, ss_condition = scheduler.phase_state(
            j_now, local_time
        )

        ds_duration = (
            self.config.double_support
            * self.config.period_phase
        )

        swing_duration = (
            self.config.period_phase / 2.0
            - ds_duration
        )

        phase = (
            (local_time - ds_duration)
            / swing_duration
        ).clamp(0.0, 1.0)

        phase = torch.where(
            ss_condition,
            phase,
            torch.zeros_like(phase),
        )

        self.swing_phase.zero_()

        self.swing_phase[b, swing] = phase

        # --------------------------------------------------
        # 3. Planned footholds
        # --------------------------------------------------

        # Stance foot: current planned support position.
        # Swing foot: current available landing target,
        # before the new RL action is applied.

        footholds_p = planner.feet_start.clone()

        footholds_p[b, swing, :] = (
            planner.updated_landing
        )

        footholds_b = self.points_to_body(
            footholds_p,
            base_pos_p,
            base_rot_p,
        )

        self.planned_footholds_b.copy_(
            footholds_b[:, :, :2].reshape(
                self.num_envs, 4
            )
        )

        # --------------------------------------------------
        # 4. Actual foot positions
        # --------------------------------------------------

        actual_feet_b = self.points_to_body(
            state.feet_pos,
            base_pos_p,
            base_rot_p,
        )

        self.actual_foot_positions_b.copy_(
            actual_feet_b.reshape(
                self.num_envs, 6
            )
        )

        # --------------------------------------------------
        # 5. Reference foot positions
        # --------------------------------------------------

        reference_feet_b = self.points_to_body(
            self.reference_foot_positions_p,
            base_pos_p,
            base_rot_p,
        )

        self.reference_foot_positions_b.copy_(
            reference_feet_b.reshape(
                self.num_envs, 6
            )
        )

    @torch.no_grad()
    def reset(self, env_ids=None):

        state = self.adapter.read_robot_state()

        if env_ids is None:

            self.controller.reset_from_state(state)

            self.initialized = True
            self.output = None

        else:

            if not self.initialized or self.prepared:
                raise RuntimeError(
                    "Partial reset requires an initialized, "
                    "finished tick"
                )

            self.controller.reset_from_state(
                state,
                env_ids=env_ids,
            )

            # Keep self.output for transition diagnostics.

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        # Reset only the selected environments.

        feet_p = state.feet_pos[ids]

        feet_b = self.points_to_body(
            feet_p,
            state.base_pos[ids],
            state.base_rot[ids],
        )

        self.reference_foot_positions_p[ids] = feet_p

        self.swing_phase[ids] = 0.0

        self.planned_footholds_b[ids] = (
            feet_b[:, :, :2].flatten(start_dim=1)
        )

        self.actual_foot_positions_b[ids] = (
            feet_b.flatten(start_dim=1)
        )

        self.reference_foot_positions_b[ids] = (
            feet_b.flatten(start_dim=1)
        )

        self.q_mb.copy_(
            self.controller.last_q_cmd
        )

        self.prepared = False

    @torch.no_grad()
    def prepare(self, velocity_command):

        if not self.initialized or self.prepared:
            raise RuntimeError(
                "Invalid Model-Based preparation state"
            )

        state = self.adapter.read_ground_truth()

        self.controller.prepare_from_state(
            state,
            velocity_command,
        )

        # Build observation from the prepared state at t_k.
        # No current RL action has been applied yet.
        self._update_observation_buffers(state)

        self.prepared = True

    @torch.no_grad()
    def step_prepared(
        self,
        *,
        cp_gain=None,
        swing_height=None,
    ):

        if not self.prepared:
            raise RuntimeError(
                "Call prepare() before step_prepared()"
            )

        self.output = self.controller.step_prepared(
            cp_gain=cp_gain,
            swing_height=swing_height,
        )

        self.q_mb.copy_(
            self.output.q_cmd
        )

        # feet_des is the reference at t_(k+1).
        # It will be used for the next policy observation.

        feet_des = self.output.feet_des

        finite = torch.isfinite(
            feet_des
        ).all(dim=(1, 2))

        self.reference_foot_positions_p.copy_(
            torch.where(
                finite[:, None, None],
                feet_des,
                self.reference_foot_positions_p,
            )
        )

        self.prepared = False

        return self.output