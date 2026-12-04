from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from ..model_based.walk_controller import WalkConfig, WalkController, WalkOutput
from .robot_cfg import ROBOT_XML, JOINT_NAMES
from .state_adapter import StateAdapter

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
        self.output: WalkOutput | None = None
        self.initialized = False
        self.prepared = False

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
            # Keep the last executed output for transition diagnostics.
            # Observations read the controller's live per-env reset state.
        self.q_mb.copy_(self.controller.last_q_cmd)
        self.prepared = False

    @torch.no_grad()
    def prepare(self, velocity_command):
        if not self.initialized or self.prepared:
            raise RuntimeError("Invalid Model-Based preparation state")
        self.controller.prepare_from_state(self.adapter.read_ground_truth(), velocity_command)
        self.prepared = True

    @torch.no_grad()
    def step_prepared(self, *, cp_gain=None, swing_height=None):
        if not self.prepared:
            raise RuntimeError("Call prepare() before step_prepared()")
        self.output = self.controller.step_prepared(cp_gain=cp_gain, swing_height=swing_height)
        self.q_mb.copy_(self.output.q_cmd)
        self.prepared = False
        return self.output
