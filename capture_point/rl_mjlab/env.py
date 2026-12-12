from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import torch

from mjlab.envs import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
)

from ..model_based.walk_controller import WalkConfig
from ..model_based.velocity_preview import VelocityPreview

from .adaptive_action import (
    ACTION_DIM,
    CP_GAIN_NOMINAL,
    SWING_HEIGHT_NOMINAL,
    STEP_CONTROL_DT,
    STEP_TICKS_NOMINAL,
    STEP_TICKS_MIN,
)

from .robot_cfg import FOOT_GEOM_NAMES
from .model_based_manager import ModelBasedManager
from .observations import FOOT_CONTACT_SENSOR_NAME
from .push_disturbance import RandomPushCfg, RandomPushDisturbance


class ModelBasedEnv(ManagerBasedRlEnv):
    """Prepare t_k -> policy -> Model-Based -> physics -> prepare t_(k+1)."""

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        walk_config: WalkConfig | None = None,
        render_mode: str | None = None,
        push_cfg: RandomPushCfg | None = None,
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
        if self.manual_commands and push_cfg is not None:
            raise ValueError("Random push is only enabled in policy mode")
        self._push_cfg = push_cfg
        self.push_disturbance = None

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

        if not self.manual_commands:
            if (not math.isclose(self._walk_config.dt, STEP_CONTROL_DT, abs_tol=1e-9, rel_tol=0)
                    or not math.isclose(self._walk_config.period_phase / 2.0,
                                        STEP_TICKS_NOMINAL * STEP_CONTROL_DT,
                                        abs_tol=1e-9, rel_tol=0)):
                raise ValueError("Adaptive timing requires dt=0.02 s and nominal step=0.20 s")
            min_ticks = max(2, math.ceil(self._walk_config.horizon /
                                        (self._walk_config.num_footsteps - 3)))
            if STEP_TICKS_MIN < min_ticks:
                raise ValueError("Adaptive timing range exceeds the MPC footstep preview")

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

        # Reference at the END of the currently prepared transition.
        # It is frozen until the parent has evaluated its reward.
        self.velocity_ref_next = torch.zeros_like(self.velocity_command)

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

        if self._push_cfg is not None:
            self.push_disturbance = RandomPushDisturbance(self, self._push_cfg)

        super().load_managers()

    def _get_velocity_command(self):

        return self.command_manager.get_term(
            "twist"
        ).get_velocity_preview()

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

        # Keep the complete known ramp for planning. Observations use
        # its instantaneous value; reward uses its next control sample.
        if isinstance(velocity_command, VelocityPreview):
            preview = velocity_command
            if (
                preview.num_envs != self.num_envs
                or preview.base.device != self.velocity_command.device
                or preview.base.dtype != torch.float32
                or preview.delta.shape[1] < 1
            ):
                raise ValueError(
                    "Preview must match environment batch, device and float32 dtype"
                )

            cmd = preview.velocity_at(0.0)
            # Match the controller's per-row invalid-preview fallback.
            # The original preview still reaches the controller so its
            # validity flag and CPU error behavior are preserved.
            valid = preview.valid_rows()
            cmd = torch.where(valid[:, None], cmd, 0.0)
        else:
            # Legacy manual command interface: (2,) or (B,2).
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
            preview = VelocityPreview.constant(cmd)
            valid = torch.isfinite(cmd).all(dim=1)
            cmd = torch.where(valid[:, None], cmd, 0.0)

        # Same preview and first future sample as the MPC velocity reference.
        # Invalid rows use the same zero-command fallback as the observation.
        ref_next = preview.velocity_at(self.step_dt)
        ref_next = torch.where(valid[:, None], ref_next, 0.0)

        # Prepare first; a rejected CPU input leaves both buffers unchanged.
        # The controller owns the preview snapshot.
        self.model_based_manager.prepare(preview)
        self.velocity_command.copy_(cmd)
        self.velocity_ref_next.copy_(ref_next)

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
        if self.push_disturbance is not None:
            self.push_disturbance.reset(env_ids)

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        self.velocity_command[ids] = 0.0
        self.velocity_ref_next[ids] = 0.0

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
        if self.push_disturbance is not None:
            self.push_disturbance.begin_control_tick()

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

        if self.push_disturbance is not None:
            self.push_disturbance.end_control_tick()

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
        """Manual baseline: velocity tensor or preview, fixed gait parameters."""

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
    from .env_cfg import OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM

    if env.manual_commands or not env.cfg.auto_reset:
        raise RuntimeError("Policy mode requires automatic commands and reset.")
    dims = env.observation_manager.group_obs_dim
    policy_dim = dims.get("policy")
    critic_dim = dims.get("critic")
    action_dim = env.action_manager.total_action_dim
    if (policy_dim != (OBS_DIM,) or critic_dim != (CRITIC_OBS_DIM,)
            or action_dim != ACTION_DIM or set(dims) != {"policy", "critic"}):
        raise RuntimeError(
            "Invalid asymmetric Actor-Critic dimensions: "
            f"policy={policy_dim}, critic={critic_dim}, action={action_dim}, "
            f"groups={tuple(dims.keys())}"
        )
