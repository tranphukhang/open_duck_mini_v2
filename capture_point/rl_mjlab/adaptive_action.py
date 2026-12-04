from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .robot_cfg import ROBOT_NAME, JOINT_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


ACTION_DIM = 3
CP_GAIN_NOMINAL = (0.3, 0.3)
CP_GAIN_MIN = (0.0, 0.0)
CP_GAIN_MAX = (5.0, 5.0)
SWING_HEIGHT_NOMINAL = 0.010
SWING_HEIGHT_MIN = 0.005
SWING_HEIGHT_MAX = 0.020


def bound_action(raw_action: torch.Tensor) -> torch.Tensor:
    """Environment-side squash; PPO still samples and scores raw Gaussian u."""
    return torch.tanh(raw_action)


def map_parameters(action: torch.Tensor):
    """Affine mapping from already bounded action (B,3); no second tanh."""
    if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        raise ValueError("Expected action shape (B,3)")
    lower = action.new_tensor(CP_GAIN_MIN)
    upper = action.new_tensor(CP_GAIN_MAX)
    gain = lower + 0.5 * (action[:, :2] + 1.0) * (upper - lower)
    height = SWING_HEIGHT_MIN + 0.5 * (action[:, 2] + 1.0) * (
        SWING_HEIGHT_MAX - SWING_HEIGHT_MIN
    )
    return gain, height


def normalize_parameters(gain: torch.Tensor, height: torch.Tensor):
    """Inverse affine mapping: actual parameters -> bounded action."""
    lower = gain.new_tensor(CP_GAIN_MIN)
    upper = gain.new_tensor(CP_GAIN_MAX)
    ak = 2.0 * (gain - lower) / (upper - lower) - 1.0
    ah = 2.0 * (height - SWING_HEIGHT_MIN) / (
        SWING_HEIGHT_MAX - SWING_HEIGHT_MIN
    ) - 1.0
    return torch.cat((ak, ah[:, None]), dim=1).clamp(-1.0, 1.0)


def nominal_raw_action(reference: torch.Tensor) -> torch.Tensor:
    """Raw constant for the automatic Model-Based evaluation baseline."""
    batch = reference.shape[0]
    gain = reference.new_tensor(CP_GAIN_NOMINAL).expand(batch, 2)
    height = reference.new_full((batch,), SWING_HEIGHT_NOMINAL)
    return torch.atanh(normalize_parameters(gain, height))


@dataclass(kw_only=True)
class AdaptiveActionCfg(ActionTermCfg):
    entity_name: str = ROBOT_NAME

    def build(self, env: ManagerBasedRlEnv) -> AdaptiveAction:
        return AdaptiveAction(self, env)


class AdaptiveAction(ActionTerm):
    """Three parameter actions, NOT a joint-position residual.

    process_actions is called once per policy step. apply_actions is called
    for every physics substep; it must not run Model-Based again.
    """

    cfg: AdaptiveActionCfg

    def __init__(self, cfg: AdaptiveActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        names = tuple(self._entity.joint_names)
        self._joint_ids = torch.tensor(
            [names.index(name) for name in JOINT_NAMES],
            dtype=torch.long, device=self.device,
        )
        self._raw_action = torch.zeros(
            (self.num_envs, ACTION_DIM), dtype=torch.float32, device=self.device,
        )
        self._requested_action = torch.zeros_like(self._raw_action)
        self._applied_action = torch.zeros_like(self._raw_action)
        self._previous_applied_action = torch.zeros_like(self._raw_action)
        self._current_gain = self._raw_action.new_zeros((self.num_envs, 2))
        self._previous_gain = torch.zeros_like(self._current_gain)
        self._q_cmd = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)), dtype=torch.float32, device=self.device,
        )
        self.reset()

    @property
    def action_dim(self):
        return ACTION_DIM

    @property
    def raw_action(self):
        return self._raw_action

    @property
    def requested_action(self):
        return self._requested_action

    @property
    def applied_action(self):
        return self._applied_action

    @property
    def previous_applied_action(self):
        return self._previous_applied_action

    @property
    def current_gain(self):
        return self._current_gain

    @property
    def previous_gain(self):
        return self._previous_gain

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
        if not bool(torch.isfinite(actions).all()):
            raise FloatingPointError("PPO action contains NaN/Inf")
        manager = self._env.model_based_manager
        self._raw_action.copy_(actions)
        self._requested_action.copy_(bound_action(actions))
        self._previous_applied_action.copy_(self._applied_action)

        self._previous_gain.copy_(self._current_gain)

        if self._env.manual_commands:
            # Legacy Model-Based tests use their own WalkConfig, including
            # custom fixed gains. The manual API always sends zero actions.
            output = manager.step_prepared()
        else:
            gain, height = map_parameters(self._requested_action)
            output = manager.step_prepared(cp_gain=gain, swing_height=height)
        # Store actual parameters, including the height held by the scheduler.
        self._current_gain.copy_(output.cp_gain)
        self._applied_action.copy_(normalize_parameters(output.cp_gain, output.swing_height))

        # Pass the compensated and clipped MB command directly to actuators.
        self._q_cmd.copy_(output.q_cmd)

    @torch.no_grad()
    def apply_actions(self):
        self._entity.set_joint_position_target(self._q_cmd, joint_ids=self._joint_ids)

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0.0
        # Reset history to the physical parameters held by WalkController.
        # This avoids cross-episode differences and false zero/midpoint history.
        cfg = self._env.model_based_manager.config
        gain = self._current_gain.new_tensor(cfg.step_gain)
        self._current_gain[ids] = gain
        self._previous_gain[ids] = gain
        selected_gain = self._current_gain[ids]
        height = selected_gain.new_full((selected_gain.shape[0],), cfg.swing_height)
        normalized = normalize_parameters(selected_gain, height)
        self._requested_action[ids] = normalized
        self._applied_action[ids] = normalized
        self._previous_applied_action[ids] = normalized
        self._q_cmd[ids] = 0.0
