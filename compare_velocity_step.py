"""Compare MB then RL under two identical maximum-training-range pushes.

Targets: 0.1 m/s at t=0, 0.2 m/s at t=5, with adaptive quintic ramps.
Pushes: +world X at 2.5 s, +world Y at 7.5 s, each 2.4 N for 0.144 s.
A fall (base tilt >60 deg) ends that run and opens its plots immediately.
Place in repository root; --check validates preview, hooks and force timing.
No repository source files are modified.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import textwrap
import math
from pathlib import Path
import subprocess
import sys

DURATION = 10.0
SWITCH_TIME = 5.0
VX_INITIAL = 0.1
VX_FINAL = 0.2
GAIT_PERIOD = 0.4
PUSH_FORCE = 2.4
PUSH_DURATION = 0.144
PUSH_SCHEDULE = ((2.5, "W", (1.0, 0.0, 0.0)),
                 (7.5, "A", (0.0, 1.0, 0.0)))
FALL_TILT_DEG = 60.0
FALL_EXIT_CODE = 20
ROOT = Path(__file__).resolve().parent
MODULES = {
    "mb": "capture_point.model_based.run",
    "rl": "capture_point.rl_deploy_cp.run",
}


def build_step_preview(t, vx, vy, duration, ramp_up, ramp_down, *, device="cpu"):
    import torch
    from capture_point.model_based.velocity_preview import (
        VelocityPreview, adaptive_ramp_duration,
    )

    if not math.isfinite(t) or t < 0:
        raise ValueError("Invalid command time")
    if (not math.isclose(vx, VX_INITIAL) or vy != 0.0
            or duration != DURATION or ramp_down != 0.0
            or not math.isfinite(ramp_up) or ramp_up <= 0.0):
        raise ValueError("Unexpected runner configuration")

    ramp_second = adaptive_ramp_duration(
        VX_FINAL - VX_INITIAL, 0.0, GAIT_PERIOD
    )
    if ramp_up > SWITCH_TIME or SWITCH_TIME + ramp_second > DURATION:
        raise ValueError("Ramp times overlap or exceed simulation duration")

    base = torch.zeros((1, 2), dtype=torch.float32, device=device)
    delta = base.new_tensor([[[VX_INITIAL, 0.0],
                              [VX_FINAL - VX_INITIAL, 0.0]]])
    start = base.new_tensor([[-t, SWITCH_TIME - t]])
    ramps = base.new_tensor([[ramp_up, ramp_second]])
    return VelocityPreview(base, delta, start, ramps)


def physics_ticks(seconds, dt):
    ticks = int(round(seconds / dt))
    if not math.isclose(ticks * dt, seconds, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{seconds} s is not aligned with physics dt={dt}")
    return ticks


def scheduled_push_class(base_class):
    import mujoco
    import numpy as np

    class ScheduledPush(base_class):
        # Same CoM force application as KeyboardPush, but world-fixed and timed.

        def __init__(self, model, base_id, physics_dt):
            super().__init__(model, base_id, physics_dt)
            self.nsteps = physics_ticks(PUSH_DURATION, self.dt)
            self.schedule = {
                physics_ticks(t, self.dt): (key, PUSH_FORCE * np.array(axis))
                for t, key, axis in PUSH_SCHEDULE
            }
            self.tick = 0
            self.t0 = None

        def key_callback(self, keycode):
            # Disable manual pushes so the comparison is reproducible.
            return None

        def step(self, data):
            if self.t0 is None:
                self.t0 = float(data.time)
            expected = self.t0 + self.tick * self.dt
            if not math.isclose(float(data.time), expected, rel_tol=0, abs_tol=1e-7):
                raise RuntimeError("Scheduled push clock is out of sync")
            if self.enabled and self.tick in self.schedule:
                if self.remaining:
                    raise RuntimeError("Overlapping scheduled pulses")
                key, force = self.schedule[self.tick]
                self.remaining = self.nsteps
                self.force[:] = force
                self.active_key = key
                self.start_time = self.tick * self.dt
                self.events.append((self.start_time, key))
                axis = "+X_W" if key == "W" else "+Y_W"
                print(f"[SCHEDULED PUSH] t={self.start_time:.3f} s | "
                      f"{axis} | F={PUSH_FORCE:g} N | duration={PUSH_DURATION:g} s",
                      flush=True)

            if self.remaining > 0:
                # Apply a world-frame force at the robot subtree CoM.
                # Match the original standalone KeyboardPush force mechanism.
                mujoco.mj_kinematics(self.model, data)
                mujoco.mj_comPos(self.model, data)
                self.generalized.fill(0.0)
                mujoco.mj_applyFT(
                    self.model, data, self.force, self.zero_torque,
                    data.subtree_com[self.base_id].copy(), self.base_id,
                    self.generalized,
                )
                self.saved_qfrc[:] = data.qfrc_applied
                data.qfrc_applied[:] += self.generalized
                try:
                    mujoco.mj_step(self.model, data)
                finally:
                    data.qfrc_applied[:] = self.saved_qfrc
                self.remaining -= 1
                if self.remaining == 0:
                    self.force.fill(0.0)
                    self.active_key = None
            else:
                mujoco.mj_step(self.model, data)
            self.tick += 1

    return ScheduledPush


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Runner changed: expected exactly one {old!r}")
    return source.replace(old, new, 1)


def patched_run_source(source, kind):
    # Only patch the in-memory run function; preserve the original files.
    source = textwrap.dedent(source)
    if kind == "mb":
        source = replace_once(source, "    num_run = 0\n", 
            "    num_run = 0\n    scenario_fell = False\n    scenario_max_tilt = 0.0\n")
        source = replace_once(source, "            num_run += 1\n", '''            num_run += 1

            # Same post-physics base tilt definition and cadence as RL.
            scenario_tilt = math.degrees(math.acos(float(np.clip(
                data.xmat[base_id].reshape(3, 3)[2, 2], -1.0, 1.0))))
            scenario_max_tilt = max(scenario_max_tilt, scenario_tilt)
            if scenario_tilt > 60.0:
                scenario_fell = True
                args.exit_on_finish = True
                print(f"Fall detected at {elapsed:.3f} s (tilt={scenario_tilt:.1f} deg)", flush=True)
                break
''')
        source = replace_once(source, "        if num_run:\n", '''        print(f"Status: {'fall detected' if scenario_fell else 'completed' if num_run * config.dt >= args.duration - 1e-8 else 'ended early'}")
        print(f"Max base tilt: {scenario_max_tilt:.2f} deg")
        if num_run:
''')
        source = source.rstrip() + "\n\n    if scenario_fell:\n        raise SystemExit(20)\n"
    else:
        source = replace_once(source, "                if tilt > 60.0:\n", 
            "                if tilt > 60.0:\n                    args.exit_on_finish = True\n")
        # The original runner raises 1 after plotting on a fall. Give that
        # expected outcome a dedicated exit code, not a generic error code.
        source = replace_once(source, '    if stopped.startswith("fall detected"):\n\n        raise SystemExit(1)',
            '    if stopped.startswith("fall detected"):\n\n        raise SystemExit(20)')
    compile(source, f"<scenario {kind} runner>", "exec")
    return source


def load_runner(kind):
    runner = importlib.import_module(MODULES[kind])
    if not callable(getattr(runner, "build_velocity_preview", None)):
        raise RuntimeError(f"Incompatible runner: {MODULES[kind]}")
    if not callable(getattr(runner, "KeyboardPush", None)):
        raise RuntimeError(f"Incompatible push interface: {MODULES[kind]}")
    source = patched_run_source(inspect.getsource(runner.run), kind)
    return runner, source


def run_worker(kind):
    runner, source = load_runner(kind)
    mb = importlib.import_module(MODULES["mb"])
    # Base KeyboardPush.__init__ resolves these globals in its own module.
    mb.PUSH_FORCE = runner.PUSH_FORCE = PUSH_FORCE
    mb.PUSH_DURATION = runner.PUSH_DURATION = PUSH_DURATION
    runner.KeyboardPush = scheduled_push_class(runner.KeyboardPush)
    runner.build_velocity_preview = build_step_preview
    # Recompile only the runner function in its existing module namespace.
    exec(compile(source, str(runner.__file__), "exec"), vars(runner))

    print("\n" + "=" * 65, flush=True)
    print("SCENARIO:", "Model-based" if kind == "mb" else "Model-based + RL", flush=True)
    print("Target vx: 0.10 m/s [0,5), 0.20 m/s [5,10]", flush=True)
    from capture_point.model_based.velocity_preview import adaptive_ramp_duration

    first = adaptive_ramp_duration(VX_INITIAL, 0.0, GAIT_PERIOD)
    second = adaptive_ramp_duration(VX_FINAL - VX_INITIAL, 0.0, GAIT_PERIOD)
    print(f"Ramp 1: 0-{first:g} s; ramp 2: {SWITCH_TIME:g}-{SWITCH_TIME + second:g} s; no ramp-down.", flush=True)
    print(f"Pushes: t=2.5 s +X_W, t=7.5 s +Y_W; {PUSH_FORCE:g} N / {PUSH_DURATION:g} s each.", flush=True)
    print(f"Impulse per pulse: {PUSH_FORCE * PUSH_DURATION:.4f} N*s; fall tilt > {FALL_TILT_DEG:g} deg.", flush=True)
    print("Manual keyboard pushes disabled. Runner header shows initial vx only.", flush=True)
    print("=" * 65, flush=True)

    runner.run([
        "--vx", str(VX_INITIAL),
        "--duration", str(DURATION),
        "--ramp-down", "0",
    ])


def check_push_timing():
    # Test the exact physics-step timing without advancing the real robot.
    dt = 0.0005
    n = physics_ticks(PUSH_DURATION, dt)
    assert n == 288
    for t, _, _ in PUSH_SCHEDULE:
        start = physics_ticks(t, dt)
        assert math.isclose(start * dt, t)
        assert math.isclose((start + n) * dt, t + PUSH_DURATION)
        assert start + n <= physics_ticks(DURATION, dt)
    assert math.isclose(PUSH_FORCE * n * dt, 0.3456)
    print("PASS: scheduled forces at physics ticks 5000 and 15000; 288 ticks per pulse.")


def check_runner_hooks():
    for kind in MODULES:
        load_runner(kind)
        print(f"PASS: {kind} runner hooks and fall-stop patch compile.")


def check_preview():
    import torch
    from capture_point.model_based.velocity_preview import adaptive_ramp_duration

    ramp = adaptive_ramp_duration(VX_INITIAL, 0.0, GAIT_PERIOD)
    assert math.isclose(ramp, 0.8)

    def preview(t):
        return build_step_preview(t, VX_INITIAL, 0.0, DURATION, ramp, 0.0)

    for t, expected in [
        (0.0, 0.0), (0.4, 0.05), (0.8, 0.1),
        (4.98, 0.1), (5.0, 0.1), (5.4, 0.15),
        (5.8, 0.2), (10.0, 0.2), (12.0, 0.2),
    ]:
        torch.testing.assert_close(
            preview(t).velocity_at(0.0),
            torch.tensor([[expected, 0.0]]), rtol=0, atol=1e-6,
        )

    torch.testing.assert_close(
        preview(4.5).velocity_at(0.9),
        torch.tensor([[0.15, 0.0]]), rtol=0, atol=1e-6,
    )
    torch.testing.assert_close(
        preview(0.0).integrate(0.0, 10.0),
        torch.tensor([[1.42, 0.0]]), rtol=0, atol=1e-6,
    )
    for t in (0.0, 0.8, 5.0, 5.8, 10.0):
        print(f"t={t:4.1f} s | vx_ref={preview(t).velocity_at(0.0)[0, 0].item():.3f} m/s")
    print("PASS: both ramps, future preview and exact velocity integral.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--worker", choices=tuple(MODULES), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not all((ROOT / (name.replace(".", "/") + ".py")).is_file()
               for name in MODULES.values()):
        parser.error("Place this script in the open_duck_mini_v2 repository root.")

    if args.worker:
        run_worker(args.worker)
        return 0

    check_preview()
    check_push_timing()
    check_runner_hooks()
    if args.check:
        return 0

    for kind in ("mb", "rl"):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", kind],
            cwd=ROOT,
        )
        if result.returncode == FALL_EXIT_CODE:
            print(f"{kind}: fall detected; partial results plotted.", flush=True)
        elif result.returncode:
            print(f"{kind} exited with unexpected code {result.returncode}.", file=sys.stderr)
            return result.returncode
        if kind == "mb":
            print("\nModel-based viewer and plots closed. Starting RL...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
