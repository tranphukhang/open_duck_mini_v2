from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import (
    ActionTerm,
    ActionTermCfg,
)

from ..robot_cfg import ROBOT_NAME, JOINT_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ============================================================
# 1. ACTION CONFIGURATION
# ============================================================

@dataclass(kw_only=True)
class ResidualActionCfg(ActionTermCfg):

    entity_name: str = ROBOT_NAME

    scale: float = 0.1

    def build(
        self,
        env: ManagerBasedRlEnv,
    ) -> ResidualAction:

        return ResidualAction(self, env)


# ============================================================
# 2. RESIDUAL ACTION
# ============================================================

class ResidualAction(ActionTerm):
    """Joint-position residual control.

    q_cmd = q_MB + alpha * a_RL
    """

    cfg: ResidualActionCfg

    def __init__(
        self,
        cfg: ResidualActionCfg,
        env: ManagerBasedRlEnv,
    ) -> None:

        super().__init__(cfg, env)

        self._scale = float(cfg.scale)
        self._action_dim = len(JOINT_NAMES)

        # ----------------------------------------------------
        # 2.1. JOINT MAPPING
        # ----------------------------------------------------

        robot_joint_names = tuple(
            self._entity.joint_names
        )

        self._joint_ids = torch.tensor(
            [
                robot_joint_names.index(name)
                for name in JOINT_NAMES
            ],
            dtype=torch.long,
            device=self.device,
        )

        # ----------------------------------------------------
        # 2.2. ACTION BUFFERS
        # ----------------------------------------------------

        shape = (
            self.num_envs,
            self._action_dim,
        )

        self._raw_action = torch.zeros(
            shape,
            dtype=torch.float32,
            device=self.device,
        )

        self._delta_q = torch.zeros_like(
            self._raw_action
        )

        self._q_cmd = torch.zeros_like(
            self._raw_action
        )

    # ========================================================
    # 3. PROPERTIES
    # ========================================================

    @property
    def action_dim(self) -> int:

        return self._action_dim

    @property
    def raw_action(self) -> torch.Tensor:

        return self._raw_action

    @property
    def scale(self) -> float:

        return self._scale

    @property
    def delta_q(self) -> torch.Tensor:

        return self._delta_q

    @property
    def q_cmd(self) -> torch.Tensor:

        return self._q_cmd

    @property
    def joint_ids(self) -> torch.Tensor:

        return self._joint_ids

    # ========================================================
    # 4. PROCESS ACTION
    # ========================================================

    @torch.no_grad()
    def process_actions(
        self,
        actions: torch.Tensor,
    ) -> None:
        """Compute the final joint targets once per control step."""

        if actions.shape != self._raw_action.shape:
            raise ValueError(
                f"Expected action shape "
                f"{self._raw_action.shape}, "
                f"got {actions.shape}"
            )

        manager = self._env.model_based_manager

        if not manager.initialized:
            raise RuntimeError(
                "Model-Based Manager has not been initialized."
            )

        # Store the raw RL action.

        self._raw_action.copy_(actions)

        # Residual joint-position correction.

        self._delta_q.copy_(
            self._scale * self._raw_action
        )

        # Add the residual to the nominal Model-Based command.

        self._q_cmd.copy_(
            manager.q_mb + self._delta_q
        )

    # ========================================================
    # 5. APPLY ACTION
    # ========================================================

    @torch.no_grad()
    def apply_actions(self) -> None:
        """Apply cached targets at every physics substep."""

        self._entity.set_joint_position_target(
            self._q_cmd,
            joint_ids=self._joint_ids,
        )

    # ========================================================
    # 6. RESET
    # ========================================================

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:

        if env_ids is None:
            env_ids = slice(None)

        self._raw_action[env_ids] = 0.0
        self._delta_q[env_ids] = 0.0
        self._q_cmd[env_ids] = 0.0