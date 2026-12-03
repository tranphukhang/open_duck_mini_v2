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


class ModelBasedEnv(ManagerBasedRlEnv):
    """Model-Based walking environment in MJLab.

    Current stage:
        Model-Based validation without residual RL.
    """

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
    ) -> None:

        cfg = deepcopy(cfg)

        # ----------------------------------------------------
        # 1. TEMPORARY ABSOLUTE POSITION ACTION
        # ----------------------------------------------------

        # During Model-Based validation, the action represents
        # absolute joint position targets in radians.

        cfg.actions["hold_home"].scale = 1.0
        cfg.actions["hold_home"].use_default_offset = False

        # Automatic reset will be integrated later.
        if cfg.auto_reset:
            raise ValueError(
                "Use auto_reset=False for Model-Based validation."
            )

        if cfg.observations or cfg.terminations:
            raise ValueError(
                "This environment is currently intended "
                "for Model-Based validation only."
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
        # 4. ACTION ORDER MAPPING
        # ----------------------------------------------------

        robot = self.scene[ROBOT_NAME]

        _, action_names = robot.find_joints_by_actuator_names(
            JOINT_NAMES
        )

        if (
            len(action_names) != len(JOINT_NAMES)
            or set(action_names) != set(JOINT_NAMES)
        ):
            raise ValueError(
                "Invalid actuator mapping."
            )

        self.action_order = torch.tensor(
            [
                JOINT_NAMES.index(name)
                for name in action_names
            ],
            dtype=torch.long,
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

        # Reset physics first. MJLab also updates the sensors.

        result = super().reset(
            seed=seed,
            env_ids=env_ids,
            options=options,
        )

        # Reset Model-Based using the updated robot state.

        manager.reset(env_ids=env_ids)

        return result

    # ========================================================
    # 6. MODEL-BASED CONTROL STEP
    # ========================================================

    @torch.no_grad()
    def step_model_based(
        self,
        velocity_command: torch.Tensor,
    ):
        """Execute one Model-Based control interval.

        Input:
            velocity_command: (B, 2) or (2,)

        Control interval:
            0.02 s

        Physics:
            40 substeps of 0.0005 s
        """

        # Compute one Model-Based control command.

        self.model_based_manager.step(
            velocity_command
        )

        # Read the compensated nominal joint positions.

        q_mb = self.model_based_manager.q_mb

        # Map controller order to MJLab action order.

        action = q_mb.index_select(
            dim=1,
            index=self.action_order,
        )

        # Apply joint targets and advance physics.

        return super().step(action)