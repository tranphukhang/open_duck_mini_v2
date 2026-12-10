"""30 s model-based velocity transition experiment (MuJoCo GUI + BAM M5).

Run from the repository root:
    python -m capture_point.model_based.test_velocity_transition

No RL, external pushes, controller edits, or mid-rollout resets.
The next target is revealed only at its scheduled time, like an online command.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from contextlib import nullcontext
import math
import time

import numpy as np

DURATION = 30.0
# (command issue time [s], target world X velocity [m/s], label)
COMMANDS = (
    (0.0, 0.00, "Zero command / settle"),
    (3.0, 0.06, "Start forward"),
    (9.0, 0.10, "Accelerate forward"),
    (15.0, 0.04, "Decelerate forward"),
    (20.0, 0.00, "Stop translation"),
    (23.0, -0.06, "Walk backward"),
    (28.0, 0.00, "Final stop"),
)
ISSUE_TIMES = tuple(row[0] for row in COMMANDS)


def phase_index(t):
    return max(0, bisect_right(ISSUE_TIMES, t + 1e-9) - 1)


def ramp_times(period_phase, ramp_duration_fn):
    previous = 0.0
    times = []
    for i, (start, target, _) in enumerate(COMMANDS):
        duration = ramp_duration_fn(target - previous, 0.0, period_phase)
        end = COMMANDS[i + 1][0] if i + 1 < len(COMMANDS) else DURATION
        if duration > end - start + 1e-9:
            raise ValueError("A ramp would overlap the next command")
        times.append(duration)
        previous = target
    return tuple(times)


def reference_at(t, ramps):
    """Independent scalar reference for plotting and sanity checks."""
    i = phase_index(t)
    start, target, _ = COMMANDS[i]
    previous = COMMANDS[i - 1][1] if i else 0.0
    if ramps[i] == 0.0:
        return target
    s = min(1.0, max(0.0, (t - start) / ramps[i]))
    return previous + (target - previous) * s**3 * (10 - 15*s + 6*s*s)


def make_preview(t, ramps, device):
    """Snapshot of the currently known ramp, held at its target thereafter."""
    import torch
    from .velocity_preview import VelocityPreview

    i = phase_index(t)
    start, target, _ = COMMANDS[i]
    previous = COMMANDS[i - 1][1] if i else 0.0
    v0 = torch.tensor([[previous, 0.0]], dtype=torch.float32, device=device)
    v1 = torch.tensor([[target, 0.0]], dtype=torch.float32, device=device)
    elapsed = torch.tensor([max(0.0, t - start)], dtype=torch.float32, device=device)
    duration = torch.tensor([ramps[i]], dtype=torch.float32, device=device)
    return VelocityPreview.from_ramp(v0, v1, elapsed, duration)


def print_summary(samples, ramps, completed, reason):
    print(f"\nStatus: {reason} | simulated {completed:.2f}/{DURATION:.2f} s")
    if not samples:
        return
    a = np.asarray(samples)
    t, vx_ref, vx_meas, x_ref, x_meas, z, tilt, _ = a.T
    print(f"Whole-run vx RMSE: {np.sqrt(np.mean((vx_meas-vx_ref)**2)):.5f} m/s")
    print(f"Net X displacement: actual {x_meas[-1]:+.4f} m | reference {x_ref[-1]:+.4f} m")
    print(f"Minimum base z: {z.min():.4f} m | maximum tilt: {tilt.max():.2f} deg")
    print("\nLast 1 s of each completed command phase (post-ramp, no settling assumption):")
    print(f"{'interval [s]':>15s} {'target':>9s} {'mean vx':>10s} {'RMSE vx':>10s} {'max tilt':>10s}")
    for i, (start, target, _) in enumerate(COMMANDS):
        end = COMMANDS[i+1][0] if i+1 < len(COMMANDS) else DURATION
        if completed < end - 1e-7:
            continue
        lo = max(start + ramps[i], end - 1.0)
        mask = (t > lo + 1e-9) & (t <= end + 1e-9)
        if mask.any():
            error = vx_meas[mask] - vx_ref[mask]
            print(f"{start:5.1f}-{end:<5.1f}    {target:+9.3f} {vx_meas[mask].mean():+10.4f} "
                  f"{np.sqrt(np.mean(error**2)):10.4f} {tilt[mask].max():10.2f}")


def show_results(samples, ramps, dt):
    import matplotlib.pyplot as plt

    a = np.asarray(samples)
    t, vx_ref, vx_meas, x_ref, x_meas, z, tilt, _ = a.T
    # Trailing average over one nominal gait cycle (0.4 s in current config).
    # Use an incomplete window at the beginning instead of zero padding.
    window = max(1, int(round(0.4 / dt)))
    c = np.r_[0.0, np.cumsum(vx_meas)]
    end = np.arange(1, len(t)+1)
    start = np.maximum(0, end-window)
    vx_avg = (c[end] - c[start]) / (end-start)
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    fig.suptitle("Model-based | online velocity transitions | no RL")
    ax[0].step(ISSUE_TIMES + (DURATION,), tuple(x[1] for x in COMMANDS) + (COMMANDS[-1][1],),
               where="post", linestyle=":", label="Target command")
    ax[0].plot(t, vx_ref, label="Quintic reference", linewidth=1.7)
    ax[0].plot(t, vx_meas, alpha=0.40, label="Measured CoM vx")
    ax[0].plot(t, vx_avg, label="CoM vx (0.4 s trailing mean)", linewidth=1.4)
    ax[0].set_ylabel("Velocity [m/s]")
    ax[1].plot(t, x_ref, label="Integrated reference X")
    ax[1].plot(t, x_meas, label="Measured CoM X displacement")
    ax[1].set_ylabel("Displacement [m]")
    ax[2].plot(t, z, label="Base height")
    ax[2].set_ylabel("Height [m]")
    ax[3].plot(t, tilt, label="Base tilt")
    ax[3].set_ylabel("Tilt [deg]")
    ax[3].set_xlabel("Simulation time [s]")
    for axis in ax:
        for i, (issue, _, _) in enumerate(COMMANDS):
            if issue > t[-1]:
                continue
            if i:
                axis.axvline(issue, color="0.45", linestyle="--", linewidth=0.8)
            if ramps[i] > 0:
                axis.axvspan(issue, min(issue+ramps[i], t[-1]), color="0.7", alpha=0.15)
        axis.set_xlim(0.0, DURATION)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", default=None)
    parser.add_argument("--terrain", choices=("flat", "rough"), default="flat")
    parser.add_argument("--swing-height-mm", type=float, default=10.0)
    parser.add_argument("--speed", type=float, default=1.0, help="GUI playback speed")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--zmp", action="store_true", help="Show measured ZMP and support polygon")
    parser.add_argument("--exit-on-finish", action="store_true", help="Close GUI at the end")
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive and finite")

    if not math.isfinite(args.swing_height_mm) or args.swing_height_mm <= 0:
        parser.error("--swing-height-mm must be positive and finite")

    import mujoco
    from .terrain_cfg import load_terrain_model, out_of_terrain_patch
    from .actuator_interface import ActuatorInterface
    from .walk_controller import WalkConfig, WalkController, JOINT_NAMES
    from .run_common import (find_mjcf, initialize_simulation,
                             adaptive_ramp_duration, runner_command_time)

    config = WalkConfig(swing_height=args.swing_height_mm / 1000.0)
    dt = config.dt
    ramps = ramp_times(config.period_phase, adaptive_ramp_duration)
    n = round(DURATION / dt)
    if not math.isclose(n*dt, DURATION, rel_tol=0, abs_tol=1e-9):
        raise ValueError("DURATION must align with the control timestep")
    if any(not math.isclose(round(t/dt)*dt, t, rel_tol=0, abs_tol=1e-9) for t in ISSUE_TIMES):
        raise ValueError("Command issue times must align with control ticks")

    xml = find_mjcf(args.xml)
    model = load_terrain_model(xml, args.terrain)
    data = mujoco.MjData(model)
    # Preserve initialization order of run_common.py (BAM armature before home).
    actuator = ActuatorInterface(model, data, JOINT_NAMES)
    initialize_simulation(model, data)
    actuator.reset()
    mujoco.mj_forward(model, data)
    controller = WalkController(model, num_envs=1, config=config, device="cpu")
    controller.reset(data)

    physics_dt = float(model.opt.timestep)
    nsub = round(dt/physics_dt)
    if nsub < 1 or not math.isclose(nsub*physics_dt, dt, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Control dt must be a multiple of physics dt")
    base_id = controller.estimator.base_id
    t0 = float(data.time)
    x0 = float(data.subtree_com[base_id, 0])
    x_ref = 0.0
    completed = 0.0
    samples = []
    reason = "Completed"
    last_phase = -1

    print(f"Model: {xml} | Terrain: {args.terrain} | Swing height: {args.swing_height_mm:g} mm")
    print(f"Control dt={dt:g} s | physics dt={physics_dt:g} s | {nsub} substeps")
    print("Causal preview: each target is revealed at its issue time; no future target leakage.")
    print("Zero velocity does not disable the gait scheduler.")
    print("\nCommand schedule:")
    for i, (start, target, label) in enumerate(COMMANDS):
        stop = COMMANDS[i+1][0] if i+1 < len(COMMANDS) else DURATION
        print(f"{start:5.1f}-{stop:5.1f} s | target={target:+.3f} m/s | ramp={ramps[i]:.2f} s | {label}")

    visualizer = support_reader = None
    if args.terrain == "rough" and args.zmp:
        print("ZMP/support overlay disabled on Random Grid.")
    if args.terrain == "flat" and args.zmp and not args.no_gui:
        from .walk_visualizer import WalkVisualizer
        from .walk_plotter import WalkPlotter
        visualizer = WalkVisualizer(zmp_enabled=True)
        support_reader = WalkPlotter(controller, case_name="Velocity transitions")

    viewer_ctx = nullcontext(None)
    if not args.no_gui:
        from mujoco import viewer as mj_viewer
        viewer_ctx = mj_viewer.launch_passive(model, data)

    with viewer_ctx as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.azimuth = 145.0
                viewer.cam.elevation = -20.0
                viewer.cam.distance = 1.0
                viewer.cam.lookat[:] = [*data.xpos[base_id, :2], 0.17]
            viewer.sync()

        for k in range(n):
            if viewer is not None and not viewer.is_running():
                reason = "Viewer closed early"
                break
            wall_start = time.perf_counter()
            t = runner_command_time(controller.scheduler, float(data.time)-t0)
            i = phase_index(t)
            preview = make_preview(t, ramps, controller.device)
            vx_cmd = float(preview.velocity_at(0.0)[0, 0].item())
            if not math.isclose(vx_cmd, reference_at(t, ramps), rel_tol=0, abs_tol=2e-7):
                raise AssertionError("Instantaneous command and preview disagree")
            if i != last_phase:
                print(f"\n[t={t:5.2f} s] {COMMANDS[i][2]} | target={COMMANDS[i][1]:+.3f} m/s", flush=True)
                last_phase = i

            # Full preview reaches the actual Footstep Planner and LIPM-MPC.
            out = controller.step(data, preview)
            q_target = out.q_cmd[0].detach().cpu().numpy().astype(np.float64)
            if not bool(out.valid.all()) or q_target.shape != (10,) or not np.isfinite(q_target).all():
                reason = f"Invalid controller output at t={t:.3f} s"
                break
            actuator.set_position_target(q_target)
            for _ in range(nsub):
                actuator.update()
                mujoco.mj_step(model, data)

            completed = runner_command_time(controller.scheduler, float(data.time)-t0)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                reason = f"Non-finite physical state at t={completed:.3f} s"
                break
            mujoco.mj_forward(model, data)
            mujoco.mj_subtreeVel(model, data)
            # Same-time reference/measurement at the end of the tick for plots.
            vx_ref = float(preview.velocity_at(dt)[0, 0].item())
            x_ref += float(preview.integrate(0.0, dt)[0, 0].item())
            vx_meas = float(data.subtree_linvel[base_id, 0])
            x_meas = float(data.subtree_com[base_id, 0])-x0
            z = float(data.xpos[base_id, 2])
            tilt = math.degrees(math.acos(float(np.clip(data.xmat[base_id].reshape(3,3)[2,2], -1, 1))))
            samples.append((completed, vx_ref, vx_meas, x_ref, x_meas, z, tilt, vx_cmd))

            if viewer is not None and viewer.is_running():
                if visualizer is not None:
                    active, polygon, zmp = support_reader.measure_support_world(data)
                    visualizer.update_zmp(completed, active, polygon, zmp,
                                          float(data.geom_xpos[support_reader.floor_geom_id, 2]))
                with viewer.lock():
                    viewer.cam.lookat[:2] = data.xpos[base_id, :2]
                    if visualizer is not None:
                        visualizer.draw(viewer)
                viewer.sync()
                remaining = dt/args.speed - (time.perf_counter()-wall_start)
                if remaining > 0:
                    time.sleep(remaining)

            if (k+1) % max(1, round(1.0/dt)) == 0:
                recent = samples[-max(1, round(1.0/dt)):]
                mean_vx = np.mean([row[2] for row in recent])
                print(f"t={completed:5.2f} s | ref={vx_ref:+.3f} | mean vx (1 s)={mean_vx:+.3f} m/s | tilt={tilt:.1f} deg", flush=True)
            if args.terrain == "rough" and out_of_terrain_patch(data.xpos[base_id, :2]):
                reason = f"Finite terrain patch edge reached at t={completed:.3f} s"
                break
            # Same fall threshold as the existing adaptive smoke test; never reset.
            if tilt > 60.0:
                reason = f"Fall/tilt > 60 deg at t={completed:.3f} s"
                break

        print_summary(samples, ramps, completed, reason)
        if viewer is not None and viewer.is_running() and not args.exit_on_finish:
            print("Close MuJoCo viewer to show the plots (or exit if --no-plot).", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)

    if samples and not args.no_plot:
        show_results(samples, ramps, dt)


if __name__ == "__main__":
    main()
