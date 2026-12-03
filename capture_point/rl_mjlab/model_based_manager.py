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
    """Own the nominal controller and its cached output for MJLab."""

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
            model=self.nominal_model, num_envs=self.num_envs, config=self.config, device=self.device,
        )
        self.q_mb = torch.zeros((self.num_envs, len(JOINT_NAMES)), dtype=torch.float32, device=self.device)
        self.output: WalkOutput | None = None
        self.initialized = False

    @torch.no_grad()
    def reset(self, env_ids=None):
        state = self.adapter.read_robot_state()
        if env_ids is None:
            self.controller.reset_from_state(state)
            self.initialized = True
        else:
            if not self.initialized:
                raise RuntimeError("Full reset required before partial reset.")
            self.controller.reset_from_state(state, env_ids=env_ids)
        self.q_mb.copy_(self.controller.last_q_cmd)
        self.output = None

    @torch.no_grad()
    def step(self, velocity_command):
        if not self.initialized:
            raise RuntimeError("Call reset() before step().")
        self.output = self.controller.step_from_state(self.adapter.read_ground_truth(), velocity_command)
        self.q_mb.copy_(self.output.q_cmd)
        return self.output
