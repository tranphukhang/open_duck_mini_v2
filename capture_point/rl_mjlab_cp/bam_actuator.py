
from __future__ import annotations

from dataclasses import dataclass

import torch

from bam.mjlab import BamActuator, BamActuatorCfg
from mjlab.envs import mdp


# ============================================================
# 1. BAM ACTUATOR WITH RESET-SAFE COMMAND DELAY
# ============================================================

class HomeBamActuator(BamActuator):
    """BAM actuator with reset-safe command history for MJLab 1.6.1."""

    def __init__(
        self,
        cfg,
        entity,
        target_ids,
        target_names,
    ):
        super().__init__(
            cfg,
            entity,
            target_ids,
            target_names,
        )

        self._pending_reset_ids = None

    # --------------------------------------------------------
    # Reset selected environments
    # --------------------------------------------------------

    @torch.no_grad()
    def reset(self, env_ids=None):

        super().reset(env_ids)

        all_ids = torch.arange(
            self._num_envs,
            dtype=torch.long,
            device=self._device,
        )

        if env_ids is None:
            ids = all_ids
        else:
            ids = all_ids[env_ids]

        self._pending_reset_ids = ids

    # --------------------------------------------------------
    # Command delay
    # --------------------------------------------------------

    @torch.no_grad()
    def apply_delay(self, cmd):

        ids = self._pending_reset_ids

        if ids is None:

            # Normal physics step.
            return super().apply_delay(cmd)

        # The scene is writing data immediately after reset.
        # This is not a physics step.
        #
        # Initialize the delay history without advancing
        # the command history of non-reset environments.

        buffer = self._delay_buffer

        if buffer is not None:

            stacked = torch.stack(
                (
                    cmd.position_target,
                    cmd.velocity_target,
                    cmd.effort_target,
                ),
                dim=-1,
            )

            if not buffer.is_initialized:

                # First full reset.
                buffer.append(stacked)

            else:

                # Partial or subsequent full reset.
                buffer.backfill(stacked, ids)

            lags = torch.full_like(
                ids,
                self.cfg.delay_max_lag,
            )

            buffer.set_lags(
                lags,
                batch_ids=ids,
            )

        return cmd

    # --------------------------------------------------------
    # Motor torque and friction
    # --------------------------------------------------------

    @torch.no_grad()
    def compute(self, cmd):

        ids = self._pending_reset_ids

        if ids is None:

            # Exactly one BAM update per normal physics step.
            return super().compute(cmd)

        # Reset-only write:
        # do not advance BAM's internal firmware state.
        #
        # Preserve motor controls in environments
        # that have not been reset.

        assert self._data is not None
        assert self._mjwarp_model is not None
        assert self._dof_ids is not None

        global_ctrl_ids = (
            self.entity.indexing.ctrl_ids[self.ctrl_ids]
        )

        motor_torque = self._as_tensor(
            self._data.ctrl
        )[:, global_ctrl_ids].clone()

        # Match the CPU ActuatorInterface.reset().
        motor_torque[ids] = 0.0

        # Clear friction only for reset environments.
        dof_ids = self._dof_ids

        self._mjwarp_model.dof_frictionloss[
            ids[:, None],
            dof_ids[None, :],
        ] = 0.0

        self._mjwarp_model.dof_damping[
            ids[:, None],
            dof_ids[None, :],
        ] = 0.0

        self._pending_reset_ids = None

        return motor_torque


# ============================================================
# 2. ACTUATOR CONFIGURATION
# ============================================================

@dataclass(kw_only=True)
class HomeBamActuatorCfg(BamActuatorCfg):

    def build(
        self,
        entity,
        target_ids,
        target_names,
    ) -> HomeBamActuator:

        return HomeBamActuator(
            self,
            entity,
            target_ids,
            target_names,
        )


# ============================================================
# 3. RESET ROBOT TO HOME
# ============================================================

@torch.no_grad()
def reset_robot_to_home(env, env_ids=None):

    if env_ids is None:

        env_ids = torch.arange(
            env.num_envs,
            dtype=torch.long,
            device=env.device,
        )

    # Reset physical root and joint states.
    mdp.reset_scene_to_default(
        env,
        env_ids,
    )

    robot = env.scene["robot"]

    # Reset commanded joint positions as well.
    q_home = robot.data.default_joint_pos[env_ids]

    robot.set_joint_position_target(
        q_home,
        env_ids=env_ids,
    )
