from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .robot_cfg import ROBOT_NAME, JOINT_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ==========================================================
# 1. ACTION PARAMETERS
# ==========================================================

ACTION_DIM = 3

CP_GAIN_NOMINAL = (0.3, 0.3)
CP_GAIN_MIN = (0.05, 0.05)
CP_GAIN_MAX = (0.5, 0.5)

SWING_HEIGHT_NOMINAL = 0.010
SWING_HEIGHT_MIN = 0.005
SWING_HEIGHT_MAX = 0.02


# ==========================================================
# 2. ACTION MAPPING
# ==========================================================

def bound_action(raw_action: torch.Tensor) -> torch.Tensor:

    return torch.tanh(raw_action)


def map_parameters(action: torch.Tensor):

    if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        raise ValueError("Expected action shape (B,3)")

    lower = action.new_tensor(CP_GAIN_MIN)
    upper = action.new_tensor(CP_GAIN_MAX)

    gain = lower + 0.5 * (
        action[:, :2] + 1.0
    ) * (upper - lower)

    height = SWING_HEIGHT_MIN + 0.5 * (
        action[:, 2] + 1.0
    ) * (
        SWING_HEIGHT_MAX - SWING_HEIGHT_MIN
    )

    return gain, height


def normalize_parameters(
    gain: torch.Tensor,
    height: torch.Tensor,
):

    lower = gain.new_tensor(CP_GAIN_MIN)
    upper = gain.new_tensor(CP_GAIN_MAX)

    ak = 2.0 * (gain - lower) / (upper - lower) - 1.0

    ah = 2.0 * (
        height - SWING_HEIGHT_MIN
    ) / (
        SWING_HEIGHT_MAX - SWING_HEIGHT_MIN
    ) - 1.0

    return torch.cat(
        (ak, ah[:, None]),
        dim=1,
    ).clamp(-1.0, 1.0)


def nominal_raw_action(reference: torch.Tensor):

    batch = reference.shape[0]

    gain = reference.new_tensor(
        CP_GAIN_NOMINAL
    ).expand(batch, 2)

    height = reference.new_full(
        (batch,),
        SWING_HEIGHT_NOMINAL,
    )

    return torch.atanh(
        normalize_parameters(gain, height)
    )


# ==========================================================
# 3. ACTION CONFIGURATION
# ==========================================================

@dataclass(kw_only=True)
class AdaptiveActionCfg(ActionTermCfg):

    entity_name: str = ROBOT_NAME

    def build(
        self,
        env: ManagerBasedRlEnv,
    ) -> AdaptiveAction:

        return AdaptiveAction(self, env)


# ==========================================================
# 4. ADAPTIVE ACTION
# ==========================================================

class AdaptiveAction(ActionTerm):

    cfg: AdaptiveActionCfg

    def __init__(
        self,
        cfg: AdaptiveActionCfg,
        env: ManagerBasedRlEnv,
    ):

        super().__init__(cfg, env)

        names = tuple(self._entity.joint_names)

        self._joint_ids = torch.tensor(
            [names.index(name) for name in JOINT_NAMES],
            dtype=torch.long,
            device=self.device,
        )

        # Raw Gaussian action from PPO.
        self._raw_action = torch.zeros(
            (self.num_envs, ACTION_DIM),
            dtype=torch.float32,
            device=self.device,
        )

        # Action after tanh, before parameter mapping.
        self._requested_action = torch.zeros_like(
            self._raw_action
        )

        # Previous action after tanh.
        self._previous_requested_action = torch.zeros_like(
            self._raw_action
        )

        # Whether a previous policy action exists.
        self._has_action_history = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # Normalized parameters actually applied.
        self._applied_action = torch.zeros_like(
            self._raw_action
        )

        self._previous_applied_action = torch.zeros_like(
            self._raw_action
        )

        # Physical CP gains.
        self._current_gain = self._raw_action.new_zeros(
            (self.num_envs, 2)
        )

        self._previous_gain = torch.zeros_like(
            self._current_gain
        )

        # Model-based joint position targets.
        self._q_cmd = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)),
            dtype=torch.float32,
            device=self.device,
        )

        self.reset()

    # ======================================================
    # PROPERTIES
    # ======================================================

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
    def previous_requested_action(self):
        return self._previous_requested_action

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

    # ======================================================
    # PROCESS ACTION
    # ======================================================

    @torch.no_grad()
    def process_actions(self, actions):

        if actions.shape != self._raw_action.shape:
            raise ValueError(
                f"Expected {self._raw_action.shape}, "
                f"got {actions.shape}"
            )

        if not bool(torch.isfinite(actions).all()):
            raise FloatingPointError(
                "PPO action contains NaN/Inf"
            )

        manager = self._env.model_based_manager

        # 1. Store raw Gaussian action.
        self._raw_action.copy_(actions)

        # 2. Compute bounded action.
        requested = bound_action(actions)

        # 3. Store previous bounded action.
        #
        # For the first policy step after reset:
        # previous_requested_action = requested_action.
        #
        # Therefore action-rate penalty is zero.
        self._previous_requested_action.copy_(
            torch.where(
                self._has_action_history[:, None],
                self._requested_action,
                requested,
            )
        )

        self._requested_action.copy_(requested)

        self._has_action_history.fill_(True)

        # 4. Store previous applied parameters.
        self._previous_applied_action.copy_(
            self._applied_action
        )

        self._previous_gain.copy_(
            self._current_gain
        )

        # 5. Run model-based controller.
        if self._env.manual_commands:

            output = manager.step_prepared()

        else:

            gain, height = map_parameters(
                self._requested_action
            )

            output = manager.step_prepared(
                cp_gain=gain,
                swing_height=height,
            )

        # 6. Store actually applied parameters.
        self._current_gain.copy_(
            output.cp_gain
        )

        self._applied_action.copy_(
            normalize_parameters(
                output.cp_gain,
                output.swing_height,
            )
        )

        # 7. Store joint position command.
        self._q_cmd.copy_(
            output.q_cmd
        )

    # ======================================================
    # APPLY ACTION
    # ======================================================

    @torch.no_grad()
    def apply_actions(self):

        self._entity.set_joint_position_target(
            self._q_cmd,
            joint_ids=self._joint_ids,
        )

    # ======================================================
    # RESET
    # ======================================================

    @torch.no_grad()
    def reset(self, env_ids=None):

        ids = (
            slice(None)
            if env_ids is None
            else env_ids
        )

        self._raw_action[ids] = 0.0

        # Clear policy action history.
        self._has_action_history[ids] = False

        cfg = self._env.model_based_manager.config

        gain = self._current_gain.new_tensor(
            cfg.step_gain
        )

        self._current_gain[ids] = gain
        self._previous_gain[ids] = gain

        selected_gain = self._current_gain[ids]

        height = selected_gain.new_full(
            (selected_gain.shape[0],),
            cfg.swing_height,
        )

        normalized = normalize_parameters(
            selected_gain,
            height,
        )

        self._requested_action[ids] = normalized

        self._previous_requested_action[ids] = normalized

        self._applied_action[ids] = normalized

        self._previous_applied_action[ids] = normalized

        self._q_cmd[ids] = 0.0