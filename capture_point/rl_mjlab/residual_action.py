from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from .robot_cfg import ROBOT_NAME, JOINT_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ResidualActionCfg(ActionTermCfg):
    entity_name: str = ROBOT_NAME
    scale: float = 0.1

    def build(self, env: ManagerBasedRlEnv) -> ResidualAction:
        return ResidualAction(self, env)


class ResidualAction(ActionTerm):
    """q_cmd = q_MB + scale * a_RL; no action clipping."""
    cfg: ResidualActionCfg

    def __init__(self, cfg: ResidualActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._scale = float(cfg.scale)
        self._action_dim = len(JOINT_NAMES)
        names = tuple(self._entity.joint_names)
        self._joint_ids = torch.tensor(
            [names.index(name) for name in JOINT_NAMES],
            dtype=torch.long, device=self.device,
        )
        self._raw_action = torch.zeros(
            (self.num_envs, self._action_dim), dtype=torch.float32, device=self.device,
        )
        self._delta_q = torch.zeros_like(self._raw_action)
        self._q_cmd = torch.zeros_like(self._raw_action)

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def raw_action(self):
        return self._raw_action

    @property
    def scale(self):
        return self._scale

    @property
    def delta_q(self):
        return self._delta_q

    @property
    def q_cmd(self):
        return self._q_cmd

    @property
    def joint_ids(self):
        return self._joint_ids

    @torch.no_grad()
    def process_actions(self, actions):
        if actions.shape != self._raw_action.shape:
            raise ValueError(f"Expected {self._raw_action.shape}, got {actions.shape}")
        manager = self._env.model_based_manager
        if not manager.initialized:
            raise RuntimeError("Model-Based Manager is not initialized.")
        self._raw_action.copy_(actions)
        torch.mul(self._raw_action, self._scale, out=self._delta_q)
        torch.add(manager.q_mb, self._delta_q, out=self._q_cmd)

    @torch.no_grad()
    def apply_actions(self):
        self._entity.set_joint_position_target(self._q_cmd, joint_ids=self._joint_ids)

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0.0
        self._delta_q[ids] = 0.0
        self._q_cmd[ids] = 0.0
