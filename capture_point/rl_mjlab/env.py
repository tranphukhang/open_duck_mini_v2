from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

from ..model_based.walk_controller import WalkConfig
from .robot_cfg import JOINT_NAMES, FOOT_GEOM_NAMES
from .model_based_manager import ModelBasedManager
from .observations import FOOT_CONTACT_SENSOR_NAME


class ModelBasedEnv(ManagerBasedRlEnv):

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
    ):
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

        self.gait_time = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

        # Map contact sensor data to canonical left-right order.
        if not self.manual_commands:
            sensor = self.scene[FOOT_CONTACT_SENSOR_NAME]

            names = [
                name.rsplit("/", 1)[-1]
                for name in sensor.primary_names
            ]

            if len(names) != 2 or set(names) != set(FOOT_GEOM_NAMES):
                raise RuntimeError(
                    f"Invalid foot contact sensor names: {names}"
                )

            self.foot_contact_ids = torch.tensor(
                [names.index(name) for name in FOOT_GEOM_NAMES],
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

        shape = (self.num_envs, len(JOINT_NAMES))

        if action.shape != shape:
            raise ValueError(
                f"Expected action shape {shape}, got {action.shape}"
            )

        return action

    @torch.no_grad()
    def _prepare_model_based(self, velocity_command):

        if self._prepared or not self.model_based_manager.initialized:
            raise RuntimeError(
                "Invalid Model-Based preparation state."
            )

        cmd = torch.as_tensor(
            velocity_command,
            dtype=torch.float32,
            device=self.device,
        )

        if cmd.shape == (2,):
            cmd = cmd.unsqueeze(0).expand(self.num_envs, -1)

        if cmd.shape != (self.num_envs, 2):
            raise ValueError(
                f"Invalid velocity command shape: {cmd.shape}"
            )

        self.velocity_command.copy_(cmd)

        output = self.model_based_manager.step(
            self.velocity_command
        )

        self.gait_time.copy_(output.cp_time)
        self._prepared = True

    def _compute_policy_observations(self):

        # Refresh observations after the next Model-Based reference
        # has been prepared.
        self.obs_buf = self.observation_manager.compute(
            update_history=True
        )

        return self.obs_buf

    @torch.no_grad()
    def _reset_model_based(self, env_ids=None):

        manager = self.model_based_manager
        manager.reset(env_ids=env_ids)

        ids = slice(None) if env_ids is None else env_ids

        self.velocity_command[ids] = 0.0
        self.gait_time[ids] = 0.0

        self.action_manager.get_term(
            "residual_action"
        ).q_cmd[ids] = manager.q_mb[ids]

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
                    "Cannot partially reset while a control step is prepared."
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

            return self._compute_policy_observations(), extras

        self.obs_buf = {}

        return self.obs_buf, extras

    @torch.no_grad()
    def step(self, action):

        if self.manual_commands or not self._prepared:
            raise RuntimeError(
                "Automatic mode requires reset() before step()."
            )

        action = self._check_action(action)
        self._prepared = False

        _, rewards, terminated, time_outs, extras = super().step(action)

        reset_ids = torch.nonzero(
            terminated | time_outs,
            as_tuple=False,
        ).flatten()

        if reset_ids.numel():
            self._reset_model_based(reset_ids)

        self._prepare_model_based(
            self._get_velocity_command()
        )

        obs = self._compute_policy_observations()

        return obs, rewards, terminated, time_outs, extras

    def get_observations(self):

        if not self._prepared:
            raise RuntimeError(
                "No prepared policy observation is available."
            )

        return self.obs_buf

    @torch.no_grad()
    def step_with_residual(
        self,
        velocity_command,
        residual_action,
    ):
        if not self.manual_commands:
            raise RuntimeError(
                "Use manual_commands=True for manual validation."
            )

        action = self._check_action(residual_action)

        self._prepare_model_based(velocity_command)
        self._prepared = False

        _, rewards, terminated, time_outs, extras = super().step(action)

        self.obs_buf = {}

        return self.obs_buf, rewards, terminated, time_outs, extras

    @torch.no_grad()
    def step_model_based(self, velocity_command):

        return self.step_with_residual(
            velocity_command,
            self._zero_action,
        )


def validate_policy_env(env):

    from .env_cfg import (
        OBS_DIM,
        PRIVILEGED_OBS_DIM,
        ACTION_DIM,
    )

    dims = env.observation_manager.group_obs_dim

    policy_dim = dims.get("policy")
    privileged_dim = dims.get("privileged")
    action_dim = env.action_manager.total_action_dim

    if (
        policy_dim != (OBS_DIM,)
        or privileged_dim != (PRIVILEGED_OBS_DIM,)
        or action_dim != ACTION_DIM
    ):
        raise RuntimeError(
            f"Invalid dimensions: "
            f"policy={policy_dim}, "
            f"privileged={privileged_dim}, "
            f"action={action_dim}"
        )

    if env.manual_commands or not env.cfg.auto_reset:
        raise RuntimeError(
            "Policy mode requires automatic commands and reset."
        )