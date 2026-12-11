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
        if not math.isclose(self.mapper.dt, self.dt, abs_tol=1e-10, rel_tol=0):
            raise ValueError("Step timing dt differs from WalkConfig")
        min_ticks = max(2, math.ceil(self.config.horizon / (self.config.num_footsteps - 3)))
        if int(self.mapper.lower[3]) < min_ticks:
            raise ValueError("Step timing range exceeds the MPC footstep preview")

        np.testing.assert_allclose(
            self.mapper.nominal,
            [
                *self.config.step_gain,
                self.config.swing_height,
                self.controller.scheduler.nominal_step_ticks,
            ],
            atol=1e-7,
            rtol=0,
        )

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
            # 3. Build raw 24D Actor observation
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

            gain, height, step_ticks = self.mapper.map(
                action
            )

            # ----------------------------------------------
            # 6. Execute CP / MPC / Swing / WBIK
            # ----------------------------------------------

            # WalkController latches step timing only at the new step,
            # before planning the nominal foothold, and gates swing height.

            out = self.controller.step_prepared(
                cp_gain=gain,
                swing_height=height,
                step_ticks=step_ticks,
            )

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
    """Short headless closed-loop smoke test with the original BAM M5 interface."""

    from ..model_based.actuator_interface import (
        ActuatorInterface,
    )

    from ..model_based.run import (
        initialize_simulation,
        adaptive_ramp_duration,
        runner_command_time,
        build_velocity_preview,
    )

    root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description=main.__doc__
    )

    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
    )

    parser.add_argument(
        "--xml",
        type=Path,
        default=(
            root
            / "xmls"
            / "scene_flat_terrian_v6.xml"
        ),
    )

    parser.add_argument(
        "--vx",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=2.0,
    )

    args = parser.parse_args()

    if (
        not math.isfinite(args.duration)
        or args.duration <= 0
    ):

        parser.error(
            "duration must be positive and finite"
        )

    # --------------------------------------------------
    # Load ONNX policy
    # --------------------------------------------------

    policy = OnnxPolicy(
        args.policy_dir
    )

    lo, hi = policy.metadata[
        "control"
    ]["vx_range_m_s"]

    if (
        not math.isfinite(args.vx)
        or not lo <= args.vx <= hi
    ):

        parser.error(
            f"vx must be in [{lo}, {hi}]"
        )

    # --------------------------------------------------
    # Initialize MuJoCo and BAM
    # --------------------------------------------------

    model = mujoco.MjModel.from_xml_path(
        str(args.xml.resolve())
    )

    data = mujoco.MjData(model)

    actuator = ActuatorInterface(
        model,
        data,
        JOINT_NAMES,
    )

    initialize_simulation(
        model,
        data,
    )

    actuator.reset()

    adaptive = AdaptiveController(
        model,
        policy,
    )

    adaptive.reset(data)

    # --------------------------------------------------
    # Simulation configuration
    # --------------------------------------------------

    ramp = adaptive_ramp_duration(
        args.vx,
        0.0,
        adaptive.config.period_phase,
    )

    n = math.ceil(
        args.duration / adaptive.dt
    )

    t0 = float(data.time)

    requested = []
    applied = []

    swing_start_count = 0
    height_update_count = 0
    timing_update_count = 0
    committed_ticks = []

    base_id = adaptive.builder.base_id

    min_base_z = math.inf
    max_tilt = 0.0

    # --------------------------------------------------
    # Initial timing (for display only). Each tick is checked against
    # the actual integer schedule, not these initial durations.
    # --------------------------------------------------

    scheduler = adaptive.controller.scheduler
    step_duration = float(scheduler.step_duration(scheduler.step_id)[0].item())
    ds_duration = float(scheduler.dsp_duration(scheduler.step_id)[0].item())
    swing_duration = float(scheduler.ssp_duration(scheduler.step_id)[0].item())
    apex_time = ds_duration + 0.5 * swing_duration

    print(
        f"Control dt={adaptive.dt:g} s, "
        f"physics dt={adaptive.physics_dt:g} s, "
        f"substeps={adaptive.nsub}"
    )

    print(
        f"BAM delay={actuator.delay_steps} "
        f"physics steps; "
        f"target vx={args.vx:g} m/s; "
        f"ramp={ramp:g} s"
    )

    print(
        f"Actor observation dimension: {OBS_DIM}"
    )

    print(
        f"Step duration: "
        f"{step_duration * 1000.0:.1f} ms"
    )

    print(
        f"DSP duration: "
        f"{ds_duration * 1000.0:.1f} ms"
    )

    print(
        f"SSP duration: "
        f"{swing_duration * 1000.0:.1f} ms"
    )

    print(
        f"Height update window: "
        f"[{ds_duration * 1000.0:.1f}, "
        f"{apex_time * 1000.0:.1f}) ms"
    )

    # --------------------------------------------------
    # Closed-loop simulation
    # --------------------------------------------------

    for k in range(n):

        t = runner_command_time(
            adaptive.controller.scheduler, float(data.time) - t0,
        )
        # No ramp-down: the command holds even beyond this short test.
        preview = build_velocity_preview(
            t, args.vx, 0.0, max(args.duration, ramp), ramp, 0.0,
        )

        # Independent scalar phase check from the pre-action integer state.
        # Capture before adaptive.step(), which advances the scheduler.
        step_id = int(scheduler.step_id[0].item())
        local_tick = int((scheduler.tick[0] - scheduler.step_start_tick[0]).item())
        step_ticks = int(scheduler.step_ticks[0].item())
        phi = math.pi * (step_id % 2 + local_tick / step_ticks)
        expected_gait = np.array([[math.sin(phi), math.cos(phi)]], dtype=np.float32)

        # Store previous action and applied height
        # before executing the current tick.

        previous = (
            adaptive.previous_action.copy()
        )

        h_before = (
            adaptive.controller
            .applied_swing_height
            .detach()
            .cpu()
            .numpy()
            .copy()
        )

        # --------------------------------------------------
        # Execute one adaptive model-based tick
        # --------------------------------------------------

        out = adaptive.step(
            data,
            preview,
        )

        # --------------------------------------------------
        # Validate 24D observation
        # --------------------------------------------------

        if adaptive.last_observation.shape != (
            1,
            OBS_DIM,
        ):

            raise RuntimeError(
                "Unexpected Actor observation shape: "
                f"{adaptive.last_observation.shape}"
            )

        np.testing.assert_allclose(
            adaptive.last_observation[:, 2:3],
            preview.velocity_at(0.0)[:, :1].numpy(),
            atol=1e-7, rtol=0,
        )
        # Observation belongs to t_k, not the already advanced t_(k+1).
        np.testing.assert_allclose(
            adaptive.last_observation[:, 18:20],
            expected_gait,
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            adaptive.last_observation[:, 20:24],
            previous,
            atol=1e-7,
            rtol=0,
        )

        np.testing.assert_allclose(
            adaptive.previous_action,
            adaptive.last_action,
            atol=1e-7,
            rtol=0,
        )

        # --------------------------------------------------
        # Read requested and applied parameters
        # --------------------------------------------------

        req = adaptive.last_requested_parameters[0]

        # Independent method-B check: a request at t_k must affect the
        # current step only when t_k is its first tick (including reset).
        expected_timing_update = local_tick == 0
        expected_ticks = int(req[3]) if expected_timing_update else step_ticks
        applied_ticks = int(out.step_ticks[0].item())
        if bool(out.step_timing_update_allowed[0].item()) != expected_timing_update:
            raise AssertionError(f"Unexpected timing update at control tick {k}")
        if applied_ticks != expected_ticks:
            raise AssertionError(f"Step duration mismatch at tick {k}: {applied_ticks} != {expected_ticks}")
        expected_dsp = max(1, min(applied_ticks - 1,
                                  round(2.0 * adaptive.config.double_support * applied_ticks)))
        if int(out.dsp_ticks[0].item()) != expected_dsp:
            raise AssertionError(f"DSP tick count mismatch at tick {k}")
        if expected_timing_update:
            timing_update_count += 1
            committed_ticks.append(applied_ticks)

        h = (
            out.swing_height
            .detach()
            .cpu()
            .numpy()
        )

        started = bool(
            out.swing_started[0]
        )

        height_update_allowed = bool(
            out.swing_height_update_allowed[0]
        )

        # --------------------------------------------------
        # Independently validate height update timing
        # --------------------------------------------------

        # The command refers to t_(k+1). After adaptive.step(), the
        # scheduler has already advanced to exactly that reference tick.
        # Check the first-half SSP rule independently with integer ticks;
        # do not call SwingTrajectory.height_update_allowed() as an oracle.
        j_next = scheduler.step_id
        local_tick_next = int((scheduler.tick[0] - scheduler.step_start_tick[0]).item())
        ds_next = int(scheduler.dsp_tick_count(j_next)[0].item())
        ss_next = int(scheduler.ssp_tick_count(j_next)[0].item())
        local_next = local_tick_next * adaptive.dt
        expected_height_update = (
            local_tick_next >= ds_next
            and 2 * (local_tick_next - ds_next) < ss_next
        )

        if (
            height_update_allowed
            != expected_height_update
        ):

            raise AssertionError(
                "Unexpected swing height update timing "
                f"at control tick {k + 1}: "
                f"local_time={local_next:.6f} s, "
                f"expected={expected_height_update}, "
                f"actual={height_update_allowed}"
            )

        # --------------------------------------------------
        # Validate applied swing height
        # --------------------------------------------------

        if height_update_allowed:

            # First half of SSP:
            # apply the requested height.

            np.testing.assert_allclose(
                h,
                [req[2]],
                atol=1e-7,
                rtol=0,
            )

        else:

            # Second half of SSP and DSP:
            # hold the previously applied height.

            np.testing.assert_allclose(
                h,
                h_before,
                atol=1e-7,
                rtol=0,
            )

        swing_start_count += int(
            started
        )

        height_update_count += int(
            height_update_allowed
        )

        # --------------------------------------------------
        # Validate applied CP gains
        # --------------------------------------------------

        gain = (
            out.cp_gain[0]
            .detach()
            .cpu()
            .numpy()
        )

        np.testing.assert_allclose(
            gain,
            req[:2],
            atol=1e-7,
            rtol=0,
        )

        requested.append(
            req.copy()
        )

        applied.append(
            np.r_[gain, h, applied_ticks]
        )

        # --------------------------------------------------
        # Apply WBIK joint position command through BAM
        # --------------------------------------------------

        actuator.set_position_target(
            out.q_cmd[0]
            .detach()
            .cpu()
            .numpy()
        )

        for _ in range(adaptive.nsub):

            actuator.update()

            mujoco.mj_step(
                model,
                data,
            )

        # --------------------------------------------------
        # Validate physical state
        # --------------------------------------------------

        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
        ):

            raise FloatingPointError(
                "Invalid MuJoCo state."
            )

        mujoco.mj_forward(
            model,
            data,
        )

        min_base_z = min(
            min_base_z,
            float(data.xpos[base_id, 2]),
        )

        tilt = math.degrees(
            math.acos(
                float(
                    np.clip(
                        data.xmat[base_id]
                        .reshape(3, 3)[2, 2],
                        -1,
                        1,
                    )
                )
            )
        )

        max_tilt = max(
            max_tilt,
            tilt,
        )

        if tilt > 60.0:

            raise RuntimeError(
                "Robot tilt exceeded 60 deg "
                f"at t={data.time - t0:.3f} s; "
                "rollout stopped."
            )

    # --------------------------------------------------
    # Validate total simulated time
    # --------------------------------------------------

    np.testing.assert_allclose(
        data.time - t0,
        n * adaptive.dt,
        atol=1e-8,
        rtol=0,
    )

    # --------------------------------------------------
    # Evaluation summary
    # --------------------------------------------------

    print(
        "\n===== ADAPTIVE CONTROLLER SMOKE TEST ====="
    )

    for name, arr in (
        ("Requested", requested),
        ("Applied", applied),
    ):

        a = np.asarray(arr)

        print(
            f"{name} min: {a.min(axis=0)}; "
            f"max: {a.max(axis=0)} "
            "(Kx, Ky, height m, step ticks)"
        )

    print(
        f"Completed control ticks: {n}"
    )

    print(
        f"SSP start events: {swing_start_count}"
    )

    print(
        f"Swing height update events: "
        f"{height_update_count}"
    )

    print(
        f"Height update allowed ratio: "
        f"{height_update_count / n:.4f}"
    )

    if swing_start_count > 0:

        print(
            f"Height updates per SSP: "
            f"{height_update_count / swing_start_count:.4f}"
        )

    print(
        f"Minimum base height: "
        f"{min_base_z:.4f} m"
    )

    print(
        f"Maximum body tilt: "
        f"{max_tilt:.2f} deg"
    )

    print(f"Step timing commits: {timing_update_count}")
    if committed_ticks:
        print(f"Committed step durations (ms): min={1000*adaptive.dt*min(committed_ticks):.1f}, "
              f"mean={1000*adaptive.dt*np.mean(committed_ticks):.1f}, "
              f"max={1000*adaptive.dt*max(committed_ticks):.1f}")
    print("PASS: Method-B step timing latch and DSP/SSP duration.")

    print(
        "PASS: 24D Actor observation."
    )

    print(
        "PASS: Previous requested action history."
    )

    print(
        "PASS: First-half SSP height update schedule."
    )

    print(
        "PASS: Swing height hold outside update window."
    )

    print(
        "PASS: Applied CP gain mapping."
    )

    print(
        "PASS: ONNX + observation + action mapping "
        "+ WalkController + BAM CPU rollout."
    )

    print(
        "Smoke test only; not cross-backend "
        "equivalence or full walking evaluation."
    )


if __name__ == "__main__":
    main()
