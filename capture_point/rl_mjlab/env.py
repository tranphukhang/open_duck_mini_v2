from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from mjlab.envs import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
)

from ..model_based.walk_controller import WalkConfig

from .robot_cfg import ROBOT_NAME, JOINT_NAMES
from .model_based_manager import ModelBasedManager
from .actions import ResidualActionCfg


class ModelBasedEnv(ManagerBasedRlEnv):
    """Model-Based walking environment with residual actions."""

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
    ) -> None:

        cfg = deepcopy(cfg)

        # ----------------------------------------------------
        # 1. RESIDUAL ACTION CONFIGURATION
        # ----------------------------------------------------

        cfg.actions = {
            "residual_action": ResidualActionCfg(
                entity_name=ROBOT_NAME,
                scale=0.1,
            ),
        }

        # Automatic reset will be integrated later.

        if cfg.auto_reset:
            raise ValueError(
                "Use auto_reset=False for current validation."
            )

        if cfg.observations or cfg.terminations:
            raise ValueError(
                "Observation and termination integration "
                "has not been implemented yet."
            )

        # ----------------------------------------------------
        # 2. INITIALIZE MJLAB
        # ----------------------------------------------------

        super().__init__(
            cfg=cfg,
            device=device,
            render_mode=render_mode,
        )

        # ----------------------------------------------------
        # 3. INITIALIZE MODEL-BASED MANAGER
        # ----------------------------------------------------

        self.model_based_manager = ModelBasedManager(
            env=self,
            config=walk_config,
        )

        # ----------------------------------------------------
        # 4. ZERO RESIDUAL ACTION
        # ----------------------------------------------------

        self._zero_action = torch.zeros(
            (
                self.num_envs,
                len(JOINT_NAMES),
            ),
            dtype=torch.float32,
            device=self.device,
        )

    # ========================================================
    # 5. RESET ENVIRONMENT
    # ========================================================

    @torch.no_grad()
    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids: torch.Tensor | None = None,
        options: dict[str, Any] | None = None,
    ):

        manager = self.model_based_manager

        if env_ids is not None and not manager.initialized:
            raise RuntimeError(
                "Full reset is required before partial reset."
            )

        # Reset physics and update sensor data.

        result = super().reset(
            seed=seed,
            env_ids=env_ids,
            options=options,
        )

        # Reset Model-Based Controller.

        manager.reset(
            env_ids=env_ids,
        )

        return result

    # ========================================================
    # 6. MODEL-BASED + RESIDUAL STEP
    # ========================================================

    @torch.no_grad()
    def step_with_residual(
        self,
        velocity_command: torch.Tensor,
        residual_action: torch.Tensor,
    ):
        """Execute one control interval with residual correction."""

        # Compute the nominal Model-Based command.

        self.model_based_manager.step(
            velocity_command
        )

        # ActionManager computes:
        # q_cmd = q_MB + alpha * a_RL
        #
        # Then MJLab advances the physics simulation.

        return super().step(
            residual_action
        )

    # ========================================================
    # 7. MODEL-BASED ONLY STEP
    # ========================================================

    @torch.no_grad()
    def step_model_based(
        self,
        velocity_command: torch.Tensor,
    ):
        """Execute Model-Based control without RL correction."""

        return self.step_with_residual(
            velocity_command=velocity_command,
            residual_action=self._zero_action,
        )