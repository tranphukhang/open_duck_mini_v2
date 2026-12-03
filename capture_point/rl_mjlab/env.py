from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from mjlab.envs import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
)

from ..model_based.walk_controller import WalkConfig

from .robot_cfg import JOINT_NAMES
from .model_based_manager import ModelBasedManager


class ModelBasedEnv(ManagerBasedRlEnv):
    """Model-Based walking environment with residual RL."""

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
    ) -> None:

        cfg = deepcopy(cfg)

        self._walk_config = walk_config

        self.manual_commands = "twist" not in cfg.commands

        self._prepared = False

        if not self.manual_commands and not cfg.auto_reset:
            raise ValueError(
                "Training mode requires auto_reset=True."
            )

        super().__init__(
            cfg=cfg,
            device=device,
            render_mode=render_mode,
        )

        self._zero_action = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)),
            dtype=torch.float32,
            device=self.device,
        )

    # ========================================================
    # 1. INITIALIZE MANAGERS
    # ========================================================

    def load_managers(self) -> None:

        # Model-Based must exist before ObservationManager
        # initializes its observation terms.

        self.model_based_manager = ModelBasedManager(
            env=self,
            config=self._walk_config,
        )

        self.velocity_command = torch.zeros(
            (self.num_envs, 2),
            dtype=torch.float32,
            device=self.device,
        )

        self.gait_time = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

        super().load_managers()

    # ========================================================
    # 2. READ VELOCITY COMMAND
    # ========================================================

    def _get_velocity_command(self) -> torch.Tensor:

        if self.manual_commands:
            return self.velocity_command

        command_term = self.command_manager.get_term(
            "twist"
        )

        # Model-Based uses world-aligned velocity references.

        return command_term.vel_command_w[:, :2]

    # ========================================================
    # 3. PREPARE MODEL-BASED REFERENCE
    # ========================================================

    @torch.no_grad()
    def _prepare_model_based(
        self,
        velocity_command: torch.Tensor,
    ) -> None:

        if self._prepared:
            raise RuntimeError(
                "Model-Based control is already prepared."
            )

        if not self.model_based_manager.initialized:
            raise RuntimeError(
                "Model-Based Manager is not initialized."
            )

        cmd = torch.as_tensor(
            velocity_command,
            dtype=torch.float32,
            device=self.device,
        )

        if cmd.shape == (2,):

            cmd = cmd.unsqueeze(0).expand(
                self.num_envs, -1
            )

        if cmd.shape != (self.num_envs, 2):

            raise ValueError(
                f"Invalid velocity command shape: {cmd.shape}"
            )

        # Store the exact command used by Model-Based.

        self.velocity_command.copy_(cmd)

        # Compute the nominal compensated joint positions.

        output = self.model_based_manager.step(
            self.velocity_command
        )

        # Save the scheduler time corresponding to q_MB.

        self.gait_time.copy_(
            output.cp_time
        )

        self._prepared = True

    # ========================================================
    # 4. COMPUTE POLICY OBSERVATIONS
    # ========================================================

    @torch.no_grad()
    def _compute_policy_observations(self) -> dict:

        self.obs_buf = self.observation_manager.compute(
            update_history=True,
        )

        return self.obs_buf

    # ========================================================
    # 5. SYNCHRONIZE RESET STATE
    # ========================================================

    @torch.no_grad()
    def _reset_model_based(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> None:

        manager = self.model_based_manager

        manager.reset(
            env_ids=env_ids,
        )

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        self.velocity_command[ids] = 0.0

        self.gait_time[ids] = 0.0

        # Restore the nominal joint targets for reset rows.

        term = self.action_manager.get_term(
            "residual_action"
        )

        term.q_cmd[ids] = manager.q_mb[ids]

    # ========================================================
    # 6. RESET ENVIRONMENT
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

        if env_ids is not None:

            if not manager.initialized:

                raise RuntimeError(
                    "Full reset is required before partial reset."
                )

            if self._prepared:

                raise RuntimeError(
                    "Cannot manually reset selected environments "
                    "while a control step is prepared."
                )

        self._prepared = False

        # MJLab:
        # - Reset physical states.
        # - Resample commands.
        # - Update kinematics and sensors.

        _, extras = super().reset(
            seed=seed,
            env_ids=env_ids,
            options=options,
        )

        # Reset the Model-Based controller using fresh states.

        self._reset_model_based(
            env_ids=env_ids,
        )

        # Training mode:
        # Prepare the first nominal command before the
        # actor receives its initial observation.

        if not self.manual_commands:

            self._prepare_model_based(
                self._get_velocity_command()
            )

            obs = self._compute_policy_observations()

            return obs, extras

        # Manual mode:
        # The command is provided by the validation script.

        self.obs_buf = {}

        return self.obs_buf, extras

    # ========================================================
    # 7. STANDARD RL STEP
    # ========================================================

    @torch.no_grad()
    def step(
        self,
        action: torch.Tensor,
    ):

        if self.manual_commands:

            raise RuntimeError(
                "Manual mode requires step_with_residual() "
                "or step_model_based()."
            )

        if not self._prepared:

            raise RuntimeError(
                "Call reset() before step()."
            )

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device,
        )

        expected_shape = (
            self.num_envs,
            len(JOINT_NAMES),
        )

        if action.shape != expected_shape:

            raise ValueError(
                f"Expected action shape {expected_shape}, "
                f"got {action.shape}"
            )

        # ----------------------------------------------------
        # 7.1. APPLY CURRENT RESIDUAL ACTION
        # ----------------------------------------------------

        self._prepared = False

        # ResidualAction computes:
        #
        # q_cmd = q_MB + alpha * action
        #
        # MJLab executes 40 physics substeps.

        _, rewards, terminated, time_outs, extras = (
            super().step(action)
        )

        # ----------------------------------------------------
        # 7.2. RESET TERMINATED MODEL-BASED ENVIRONMENTS
        # ----------------------------------------------------

        reset_ids = torch.nonzero(
            terminated | time_outs,
            as_tuple=False,
        ).flatten()

        if reset_ids.numel() > 0:

            # MJLab has already reset the physical states
            # and updated sensors for these environments.

            self._reset_model_based(
                env_ids=reset_ids,
            )

        # ----------------------------------------------------
        # 7.3. PREPARE NEXT MODEL-BASED COMMAND
        # ----------------------------------------------------

        self._prepare_model_based(
            self._get_velocity_command()
        )

        # ----------------------------------------------------
        # 7.4. BUILD NEXT OBSERVATION
        # ----------------------------------------------------

        obs = self._compute_policy_observations()

        return (
            obs,
            rewards,
            terminated,
            time_outs,
            extras,
        )

    # ========================================================
    # 8. READ POLICY OBSERVATIONS
    # ========================================================

    def get_observations(self) -> dict:

        if not self._prepared:

            raise RuntimeError(
                "No prepared policy observation is available."
            )

        return self.obs_buf

    # ========================================================
    # 9. MANUAL RESIDUAL VALIDATION
    # ========================================================

    @torch.no_grad()
    def step_with_residual(
        self,
        velocity_command: torch.Tensor,
        residual_action: torch.Tensor,
    ):

        if not self.manual_commands:

            raise RuntimeError(
                "Use manual_commands=True for manual validation."
            )

        action = torch.as_tensor(
            residual_action,
            dtype=torch.float32,
            device=self.device,
        )

        expected_shape = (
            self.num_envs,
            len(JOINT_NAMES),
        )

        if action.shape != expected_shape:

            raise ValueError(
                f"Expected action shape {expected_shape}, "
                f"got {action.shape}"
            )

        self._prepare_model_based(
            velocity_command
        )

        self._prepared = False

        _, rewards, terminated, time_outs, extras = (
            super().step(action)
        )

        # No next policy observation is prepared in manual mode.

        self.obs_buf = {}

        return (
            self.obs_buf,
            rewards,
            terminated,
            time_outs,
            extras,
        )

    # ========================================================
    # 10. MODEL-BASED ONLY VALIDATION
    # ========================================================

    @torch.no_grad()
    def step_model_based(
        self,
        velocity_command: torch.Tensor,
    ):

        return self.step_with_residual(
            velocity_command=velocity_command,
            residual_action=self._zero_action,
        )