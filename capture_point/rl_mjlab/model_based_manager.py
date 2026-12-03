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
    """Manage the batched Model-Based controller inside MJLab."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        config: WalkConfig | None = None,
    ) -> None:

        self.env = env
        self.num_envs = env.num_envs
        self.device = torch.device(env.device)

        # ----------------------------------------------------
        # 1. CONTROLLER CONFIGURATION
        # ----------------------------------------------------

        self.config = (
            config
            if config is not None
            else WalkConfig()
        )

        if not math.isclose(
            self.config.dt,
            env.step_dt,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Model-Based control timestep must match "
                "the MJLab environment timestep. "
                f"Controller: {self.config.dt}, "
                f"MJLab: {env.step_dt}"
            )

        # ----------------------------------------------------
        # 2. STATE ADAPTER
        # ----------------------------------------------------

        self.adapter = StateAdapter(env)

        # ----------------------------------------------------
        # 3. NOMINAL ROBOT MODEL
        # ----------------------------------------------------

        # Used only for kinematics, masses, joint limits
        # and other nominal robot parameters.
        #
        # This model does not advance physics.

        self.nominal_model = mujoco.MjModel.from_xml_path(
            str(ROBOT_XML)
        )

        # ----------------------------------------------------
        # 4. BATCHED MODEL-BASED CONTROLLER
        # ----------------------------------------------------

        self.controller = WalkController(
            model=self.nominal_model,
            num_envs=self.num_envs,
            config=self.config,
            device=self.device,
        )

        # ----------------------------------------------------
        # 5. CACHED CONTROLLER OUTPUT
        # ----------------------------------------------------

        self.q_mb = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)),
            dtype=torch.float32,
            device=self.device,
        )

        self.output: WalkOutput | None = None

        self.initialized = False

    # ========================================================
    # 6. RESET
    # ========================================================

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Reset all or selected Model-Based environments.

        Must be called after MJLab has completed its reset
        and updated the corresponding physics/sensor states.
        """

        state = self.adapter.read_robot_state()

        if env_ids is None:

            # Full initialization or full reset.
            self.controller.reset_from_state(state)

            self.initialized = True

        else:

            # Independent reset of selected environments.
            if not self.initialized:
                raise RuntimeError(
                    "ModelBasedManager requires a full "
                    "reset before partial reset."
                )

            self.controller.reset_from_state(
                state,
                env_ids=env_ids,
            )

        # Synchronize cached nominal joint commands.
        # Reset rows hold their initial joint configuration.
        # Non-reset rows retain their previous commands.

        self.q_mb.copy_(
            self.controller.last_q_cmd
        )

        # Previous WalkOutput is no longer a coherent
        # full-batch snapshot after reset.

        self.output = None

    # ========================================================
    # 7. MODEL-BASED CONTROL STEP
    # ========================================================

    @torch.no_grad()
    def step(
        self,
        velocity_command: torch.Tensor,
    ) -> WalkOutput:
        """Compute one Model-Based control tick.

        velocity_command:
            (B, 2) or (2,), expressed in the
            environment-local world-aligned frame.

        This function does not advance simulation physics.
        """

        if not self.initialized:
            raise RuntimeError(
                "Call ModelBasedManager.reset() "
                "before step()."
            )

        # Read current robot state.
        state = self.adapter.read_ground_truth()

        # Run the existing Model-Based pipeline.
        output = self.controller.step_from_state(
            state,
            velocity_command,
        )

        # Cache the final compensated joint command.
        self.q_mb.copy_(output.q_cmd)

        # Cache full output for observations,
        # diagnostics and later termination checks.
        self.output = output

        return output