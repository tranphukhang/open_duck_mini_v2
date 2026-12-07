from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from mjlab.envs import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
)

from ..model_based.walk_controller import WalkConfig

from .adaptive_action import (
    ACTION_DIM,
    CP_GAIN_NOMINAL,
    SWING_HEIGHT_NOMINAL,
)

from .robot_cfg import FOOT_GEOM_NAMES
from .model_based_manager import ModelBasedManager
from .observations import FOOT_CONTACT_SENSOR_NAME


class ModelBasedEnv(ManagerBasedRlEnv):
    """Prepare t_k -> policy -> Model-Based -> physics -> prepare t_(k+1)."""

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
    ):

        cfg = deepcopy(cfg)

        self._walk_config = (
            walk_config
            if walk_config is not None
            else WalkConfig()
        )

        self.manual_commands = (
            "twist" not in cfg.commands
        )

        self._prepared = False

        if not self.manual_commands:

            if not cfg.auto_reset:
                raise ValueError(
                    "Training mode requires auto_reset=True."
                )

            if (
                tuple(self._walk_config.step_gain)
                != CP_GAIN_NOMINAL

                or self._walk_config.swing_height
                != SWING_HEIGHT_NOMINAL
            ):
                raise ValueError(
                    "WalkConfig nominal parameters must "
                    "match the adaptive action mapping"
                )

        super().__init__(
            cfg=cfg,
            device=device,
            render_mode=render_mode,
        )

        self._zero_action = torch.zeros(
            (self.num_envs, ACTION_DIM),
            dtype=torch.float32,
            device=self.device,
        )

    def load_managers(self):

        self.model_based_manager = ModelBasedManager(
            env=self,
            config=self._walk_config,
        )

        self.velocity_command = torch.zeros(
            (self.num_envs, 2),
            dtype=torch.float32,
            device=self.device,
        )

        if not self.manual_commands:

            sensor = self.scene[
                FOOT_CONTACT_SENSOR_NAME
            ]

            names = [
                name.rsplit("/", 1)[-1]
                for name in sensor.primary_names
            ]

            if (
                len(names) != 2
                or set(names) != set(FOOT_GEOM_NAMES)
            ):
                raise RuntimeError(
                    f"Invalid foot contact sensor names: {names}"
                )

            self.foot_contact_ids = torch.tensor(
                [
                    names.index(name)
                    for name in FOOT_GEOM_NAMES
                ],
                dtype=torch.long,
                device=self.device,
            )

        super().load_managers()

    def _get_velocity_command(self):

        if self.manual_commands:
            return self.velocity_command

        return self.command_manager.get_term(
            "twist"
        ).vel_command_w[:, :2]

    def _check_action(self, action):

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device,
        )

        shape = (
            self.num_envs,
            ACTION_DIM,
        )

        if action.shape != shape:
            raise ValueError(
                f"Expected action shape {shape}, "
                f"got {action.shape}"
            )

        return action

    @torch.no_grad()
    def _prepare_model_based(
        self,
        velocity_command,
    ):

        if (
            self._prepared
            or not self.model_based_manager.initialized
        ):
            raise RuntimeError(
                "Invalid Model-Based preparation state."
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
                f"Invalid velocity command shape: "
                f"{cmd.shape}"
            )

        self.velocity_command.copy_(cmd)

        # Prepare the current Model-Based state and
        # update the Model-Based observation buffers.

        self.model_based_manager.prepare(
            self.velocity_command
        )

        self._prepared = True

    def _compute_policy_observations(self):

        # MJLab computes an observation before the new
        # Model-Based state has been prepared.
        #
        # Recompute after preparation so that the Actor
        # receives the correct observation at t_k.
        #
        # Configured terms have no history/delay buffers.

        self.obs_buf = (
            self.observation_manager.compute(
                update_history=True
            )
        )

        return self.obs_buf

    @torch.no_grad()
    def _reset_model_based(
        self,
        env_ids=None,
    ):

        manager = self.model_based_manager

        manager.reset(env_ids=env_ids)

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        self.velocity_command[ids] = 0.0

        term = self.action_manager.get_term(
            "adaptive_action"
        )

        # The parent reset already resets the action term.
        # Restore the safe joint position target.

        term.q_cmd[ids] = manager.q_mb[ids]

    @torch.no_grad()
    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids=None,
        options: dict[str, Any] | None = None,
    ):

        if env_ids is not None:

            if not self.model_based_manager.initialized:
                raise RuntimeError(
                    "Full reset is required before partial reset."
                )

            if self._prepared:
                raise RuntimeError(
                    "Cannot explicitly partially reset "
                    "while a tick is prepared."
                )

        self._prepared = False

        _, extras = super().reset(
            seed=seed,
            env_ids=env_ids,
            options=options,
        )

        self._reset_model_based(env_ids)

        if not self.manual_commands:

            self._prepare_model_based(
                self._get_velocity_command()
            )

            return (
                self._compute_policy_observations(),
                extras,
            )

        self.obs_buf = {}

        return self.obs_buf, extras

    @torch.no_grad()
    def step(self, action):

        if (
            self.manual_commands
            or not self._prepared
        ):
            raise RuntimeError(
                "Automatic mode requires reset() before step()."
            )

        action = self._check_action(action)

        self._prepared = False

        # Parent invokes AdaptiveAction.process_actions()
        # exactly once per control tick.
        #
        # The resulting q_cmd is applied during physics
        # substeps by AdaptiveAction.apply_actions().

        (
            _,
            rewards,
            terminated,
            time_outs,
            extras,
        ) = super().step(action)

        if self.model_based_manager.prepared:
            raise RuntimeError(
                "Model-Based tick was not consumed "
                "by the action term"
            )

        # Reset Model-Based state only for environments
        # that have terminated or timed out.

        reset_ids = torch.nonzero(
            terminated | time_outs,
            as_tuple=False,
        ).flatten()

        if reset_ids.numel():

            self._reset_model_based(
                reset_ids
            )

        # Prepare next observation at t_(k+1).

        self._prepare_model_based(
            self._get_velocity_command()
        )

        return (
            self._compute_policy_observations(),
            rewards,
            terminated,
            time_outs,
            extras,
        )

    def get_observations(self):

        if not self._prepared:
            raise RuntimeError(
                "No prepared policy observation is available."
            )

        return self.obs_buf

    @torch.no_grad()
    def step_model_based(
        self,
        velocity_command,
    ):
        """Legacy manual baseline with fixed Model-Based parameters."""

        if not self.manual_commands:
            raise RuntimeError(
                "Use manual_commands=True "
                "for manual validation."
            )

        self._prepare_model_based(
            velocity_command
        )

        self._prepared = False

        (
            _,
            rewards,
            terminated,
            time_outs,
            extras,
        ) = super().step(self._zero_action)

        self.obs_buf = {}

        return (
            self.obs_buf,
            rewards,
            terminated,
            time_outs,
            extras,
        )


def validate_policy_env(env):

    from .env_cfg import (
        OBS_DIM,
        CRITIC_OBS_DIM,
        ACTION_DIM,
    )

    dims = (
        env.observation_manager.group_obs_dim
    )

    policy_dim = dims.get("policy")

    action_dim = (
        env.action_manager.total_action_dim
    )

    if (
        policy_dim != (OBS_DIM,)

        or CRITIC_OBS_DIM != OBS_DIM

        or "privileged" in dims

        or action_dim != ACTION_DIM
    ):
        raise RuntimeError(
            "Invalid symmetric Actor-Critic dimensions: "
            f"policy={policy_dim}, "
            f"critic={CRITIC_OBS_DIM}, "
            f"action={action_dim}, "
            f"groups={tuple(dims.keys())}"
        )

    if (
        env.manual_commands
        or not env.cfg.auto_reset
    ):
        raise RuntimeError(
            "Policy mode requires automatic commands and reset."
        )