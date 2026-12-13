# Stage 9 velocity preview integration

"""Single-robot ONNX + WalkController bridge, independent of MJLab.

The caller owns physics and actuators. reset() follows the physical reset;
step() prepares and consumes exactly one model-based tick. It returns the
original WalkOutput, so existing plotting/visualization can be reused.
"""
from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import mujoco
import numpy as np
import torch

from .policy import (
    OnnxPolicy,
    DEFAULT_POLICY_DIR,
    OBS_DIM,
)

from .observations import ObservationBuilder
from .adaptive_action import AdaptiveActionMapper

from ..model_based.velocity_preview import VelocityPreview

from ..model_based.walk_controller import (
    WalkConfig,
    WalkController,
    JOINT_NAMES,
)


class AdaptiveController:

    def __init__(self, model, policy):

        self.model = model
        self.policy = policy

        meta = policy.metadata

        values = dict(
            meta["control"]["walk_config"]
        )

        legacy_reanchor = values.pop("reanchor_x", False)
        if legacy_reanchor:
            warnings.warn(
                "This policy was exported with X reanchor enabled. "
                "The current controller no longer implements it. "
                "Evaluate again or retrain and export for this configuration.",
                RuntimeWarning,
                stacklevel=2,
            )
        # Old metadata uses a correction-space dead-zone. Its meaning
        # cannot be preserved by renaming the key under adaptive CP gains.
        if "step_deadzone" in values or "dcm_deadzone" not in values:
            raise ValueError(
                "Incompatible walk_config dead-zone semantics: expected "
                "dcm_deadzone (before CP gain), not legacy step_deadzone. "
                "Train a new policy with the updated controller and export it."
            )
        for key in (
            "step_gain",
            "dcm_deadzone",
            "step_limit",
        ):

            values[key] = tuple(
                values[key]
            )

        self.config = WalkConfig(
            **values
        )
        limits = tuple(self.config.step_limit)
        if len(limits) != 2 or any(
            not math.isclose(v, 0.02, abs_tol=1e-9, rel_tol=0) for v in limits
        ):
            raise ValueError(
                f"CP-only v7 requires step_limit=(0.02, 0.02), got {limits}. "
                "Train and export a v7 checkpoint; do not edit old metadata."
            )

        self.dt = self.config.dt

        self.physics_dt = float(
            model.opt.timestep
        )

        self.nsub = int(
            meta["control"]["decimation"]
        )

        # --------------------------------------------------
        # Validate control and physics timesteps
        # --------------------------------------------------

        if (
            self.nsub < 1
            or not math.isclose(
                self.dt,
                meta["control"]["dt_s"],
                abs_tol=1e-10,
                rel_tol=0,
            )
        ):

            raise ValueError(
                "Control timestep does not "
                "match policy metadata."
            )

        if (
            not math.isclose(
                self.physics_dt,
                meta["control"]["physics_dt_s"],
                abs_tol=1e-10,
                rel_tol=0,
            )
            or not math.isclose(
                self.nsub * self.physics_dt,
                self.dt,
                abs_tol=1e-10,
                rel_tol=0,
            )
        ):

            raise ValueError(
                "Physics timestep/decimation "
                "does not match training."
            )

        # --------------------------------------------------
        # Model-based controller and RL interfaces
        # --------------------------------------------------

        self.controller = WalkController(
            model,
            num_envs=1,
            config=self.config,
            device="cpu",
        )

        self.builder = ObservationBuilder(
            model,
            meta,
        )

        self.mapper = AdaptiveActionMapper(
            meta
        )
        fixed = meta["control"]["fixed_parameters"]
        if (not math.isclose(self.config.swing_height, float(fixed["swing_height_m"]), abs_tol=1e-9, rel_tol=0)
                or self.controller.scheduler.nominal_step_ticks != int(fixed["step_ticks"])
                or not math.isclose(self.config.min_step_width, float(fixed["min_step_width_m"]), abs_tol=1e-9, rel_tol=0)
                or not math.isclose(self.config.double_support, float(fixed["double_support"]), abs_tol=1e-9, rel_tol=0)):
            raise ValueError("Fixed CP-only settings disagree with metadata")
        if (not math.isclose(self.config.swing_height, 0.010, abs_tol=1e-9, rel_tol=0)
                or not math.isclose(self.config.period_phase, 0.4, abs_tol=1e-9, rel_tol=0)
                or not math.isclose(self.config.dt, 0.02, abs_tol=1e-9, rel_tol=0)
                or not math.isclose(self.config.min_step_width, 0.12, abs_tol=1e-9, rel_tol=0)
                or not math.isclose(self.config.double_support, 0.1, abs_tol=1e-9, rel_tol=0)):
            raise ValueError("Policy does not match the CP-only baseline")
        np.testing.assert_allclose(self.mapper.nominal, self.config.step_gain, atol=1e-7, rtol=0)

        self.previous_action = (
            self.builder.initial_previous_action()
        )

        self.last_observation = None
        self.last_action = None
        self.last_requested_parameters = None
        self.last_output = None

        self.initialized = False
        self.tick_count = 0

    @torch.no_grad()
    def reset(self, data):

        # Physical reset and actuator.reset()
        # are the caller's responsibility.

        mujoco.mj_forward(
            self.model,
            data,
        )

        self.controller.reset(data)

        self.previous_action = (
            self.builder.initial_previous_action()
        )

        self.last_observation = None
        self.last_action = None
        self.last_requested_parameters = None
        self.last_output = None

        self.tick_count = 0
        self.initialized = True

    @torch.no_grad()
    def _resolve_velocity_preview(self, command):
        """Accept a legacy scalar vx or a known single-robot X-only profile."""
        lo, hi = self.policy.metadata["control"]["vx_range_m_s"]
        tol = 1e-7

        if isinstance(command, VelocityPreview):
            preview = command
            if (
                preview.num_envs != 1
                or preview.base.device.type != "cpu"
                or preview.base.dtype != torch.float32
                or preview.delta.shape[1] < 1
            ):
                raise ValueError("Expected a single CPU float32 VelocityPreview")

            if not all(bool(torch.isfinite(x).all()) for x in (
                preview.base, preview.delta, preview.start, preview.duration,
            )) or bool((preview.duration < 0).any()):
                raise ValueError("Velocity preview must be finite with nonnegative durations")

            # The Actor was trained with X-only commands. Do not silently
            # introduce lateral commands into the model-based planner.
            if bool((preview.base[:, 1] != 0).any()) or bool(
                (preview.delta[..., 1] != 0).any()
            ):
                raise ValueError("Deployment only supports X-axis velocity commands")

            # For the supported non-overlapping quintic ramps, the velocity
            # stays between consecutive plateau values (including the base).
            # Check the entire known profile, not merely its current sample.
            order = torch.argsort(preview.start[0], stable=True)
            starts = preview.start[0, order].double()
            durations = preview.duration[0, order].double()
            if bool((starts[1:] < starts[:-1] + durations[:-1] - 1e-6).any()):
                raise ValueError("Deployment requires non-overlapping velocity ramps")
            base = preview.base[0, 0].double().reshape(1)
            levels = torch.cat((base, base + torch.cumsum(
                preview.delta[0, order, 0].double(), dim=0,
            )))
            if bool(((levels < lo - tol) | (levels > hi + tol)).any()):
                raise ValueError(f"Preview velocity must remain in [{lo}, {hi}] m/s")

            vx = float(preview.velocity_at(0.0)[0, 0].item())
        else:
            vx = float(command)
            if not math.isfinite(vx) or not lo - tol <= vx <= hi + tol:
                raise ValueError(f"vx must be in [{lo}, {hi}] m/s.")
            preview = VelocityPreview.constant(torch.tensor(
                [[vx, 0.0]], dtype=torch.float32, device="cpu",
            ))
            vx = float(preview.velocity_at(0.0)[0, 0].item())

        if not math.isfinite(vx) or not lo - tol <= vx <= hi + tol:
            raise ValueError(f"vx must be in [{lo}, {hi}] m/s.")
        return preview, vx

    @torch.no_grad()
    def step(self, data, vx):
        """Consume one tick using a scalar vx or VelocityPreview."""

        if not self.initialized:

            raise RuntimeError(
                "Call reset(data) after "
                "resetting physics/BAM."
            )

        preview, vx = self._resolve_velocity_preview(vx)

        # --------------------------------------------------
        # 1. Refresh current MuJoCo state
        # --------------------------------------------------

        # mj_step can leave derived fields at
        # the preceding integration state.

        mujoco.mj_forward(
            self.model,
            data,
        )

        state = self.controller.estimator.update(
            data
        )

        if not bool(state.valid.all()):

            raise FloatingPointError(
                "Invalid robot state."
            )

        # --------------------------------------------------
        # 2. Prepare model-based control tick
        # --------------------------------------------------

        self.controller.prepare_from_state(
            state,
            preview,
        )

        try:

            # ----------------------------------------------
            # 3. Build raw 22D Actor observation
            # ----------------------------------------------

            obs = self.builder.build(
                data,
                state,
                self.controller,
                vx,
                self.previous_action,
            )

            # ----------------------------------------------
            # 4. Deterministic ONNX inference
            # ----------------------------------------------

            # The ONNX output is already tanh-bounded.

            action = self.mapper.validate(
                self.policy(obs)
            )

            # ----------------------------------------------
            # 5. Map action to physical parameters
            # ----------------------------------------------

            gain = self.mapper.map(action)
            # The Actor changes only CP gain. No timing/height requests.
            out = self.controller.step_prepared(cp_gain=gain)
            if (not bool(torch.allclose(out.swing_height, torch.full_like(out.swing_height, self.config.swing_height), atol=1e-6, rtol=0))
                    or not bool((out.step_ticks == self.controller.scheduler.nominal_step_ticks).all())):
                raise RuntimeError("CP-only controller changed fixed height/timing")

            if (
                not bool(out.valid.all())
                or not bool(
                    torch.isfinite(out.q_cmd).all()
                )
            ):

                raise FloatingPointError(
                    "Invalid model-based output."
                )

        except Exception:

            # A prepared or partly consumed tick
            # cannot be retried safely.

            self.initialized = False

            raise

        # --------------------------------------------------
        # 7. Store executed transition
        # --------------------------------------------------

        self.last_observation = obs.copy()

        self.last_action = action.copy()

        self.last_requested_parameters = (
            self.mapper.parameters(action).copy()
        )

        self.previous_action = action.copy()

        self.last_output = out

        self.tick_count += 1

        return out



def main():
    from .run import run
    import sys
    run(["--no-gui", "--no-plot", *sys.argv[1:]])


if __name__ == "__main__":
    main()
