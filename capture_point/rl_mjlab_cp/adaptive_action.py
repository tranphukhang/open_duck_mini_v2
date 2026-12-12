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

ACTION_DIM = 2

CP_GAIN_NOMINAL = (0.3, 0.3)
CP_GAIN_MIN = (0, 0)
CP_GAIN_MAX = (1, 1)

SWING_HEIGHT_NOMINAL = 0.010
# Bounds retained only for the manual fixed-height benchmark.
SWING_HEIGHT_MIN = 0.007
SWING_HEIGHT_MAX = 0.025

# Fixed nominal timing, in control ticks (dt = 0.02 s).
STEP_TICKS_NOMINAL = 10
STEP_CONTROL_DT = 0.02


# ==========================================================
# 2. ACTION MAPPING
# ==========================================================

def bound_action(raw_action: torch.Tensor) -> torch.Tensor:

    return torch.tanh(raw_action)


def map_parameters(action: torch.Tensor) -> torch.Tensor:
    """Map the two bounded requested actions to CP gains only."""
    if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        raise ValueError("Expected action shape (B,2)")
    lower = action.new_tensor(CP_GAIN_MIN)
    upper = action.new_tensor(CP_GAIN_MAX)
    return lower + 0.5 * (action + 1.0) * (upper - lower)


def normalize_parameters(gain: torch.Tensor) -> torch.Tensor:
    """Inverse linear mapping for bounded action history at reset."""
    lower = gain.new_tensor(CP_GAIN_MIN)
    upper = gain.new_tensor(CP_GAIN_MAX)
    return (2.0 * (gain - lower) / (upper - lower) - 1.0).clamp(-1.0, 1.0)


def nominal_raw_action(reference: torch.Tensor) -> torch.Tensor:
    gain = reference.new_tensor(CP_GAIN_NOMINAL).expand(reference.shape[0], 2)
    return torch.atanh(normalize_parameters(gain))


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

        # Physical CP gains.
        self._current_gain = self._raw_action.new_zeros(
            (self.num_envs, 2)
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
    def current_gain(self):
        return self._current_gain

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

        # 4. Run model-based controller.
        if self._env.manual_commands:

            output = manager.step_prepared()

        else:

            gain = map_parameters(self._requested_action)
            # No height or timing request: the shared controller uses its
            # nominal swing height and retains its nominal step schedule.
            output = manager.step_prepared(cp_gain=gain)

        # 5. Store applied CP gains for transition diagnostics.
        self._current_gain.copy_(
            output.cp_gain
        )

        # 6. Store joint position command.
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

        # MJLab calls this once per physics substep, before sim.step().
        push = getattr(self._env, "push_disturbance", None)
        if push is not None:
            push.apply_substep()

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

        selected_gain = self._current_gain[ids]

        normalized = normalize_parameters(selected_gain)

        self._requested_action[ids] = normalized

        self._previous_requested_action[ids] = normalized

        self._q_cmd[ids] = 0.0
