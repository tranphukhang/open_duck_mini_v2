
"""Standalone ONNX adaptive walking on MuJoCo CPU (no MJLab).

Reuse the model-based BAM interface, velocity ramp, keyboard push,
visualizer and plotter.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .policy import (
    OnnxPolicy,
    DEFAULT_POLICY_DIR,
    OBS_DIM,
    ACTION_DIM,
)

from .adaptive_controller import AdaptiveController

from ..model_based.walk_controller import JOINT_NAMES
from ..model_based.actuator_interface import ActuatorInterface

from ..model_based.run_common import (
    find_mjcf,
    initialize_simulation,
    resolve_ramp_durations,
    velocity_reference,
    KeyboardPush,
    PUSH_FORCE,
    PUSH_DURATION,
)

from ..model_based.walk_plotter import WalkPlotter
from ..model_based.walk_visualizer import WalkVisualizer


CASE_NAME = "V6 - BAM M5 + ONNX Adaptive CP/Swing"


# ==========================================================
# 1. COMMAND-LINE ARGUMENTS
# ==========================================================

def parse_args(argv=None):

    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
    )

    p.add_argument(
        "--xml",
        type=str,
        default=None,
    )

    p.add_argument(
        "--vx",
        type=float,
        default=0.1,
    )

    p.add_argument(
        "--duration",
        type=float,
        default=15.0,
    )

    p.add_argument(
        "--ramp-up",
        type=float,
        default=None,
    )

    p.add_argument(
        "--ramp-down",
        type=float,
        default=0.0,
        help="Default 0: hold command until end, as in training.",
    )

    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--no-gui",
        "--headless",
        dest="no_gui",
        action="store_true",
    )

    p.add_argument(
        "--no-plot",
        action="store_true",
    )

    p.add_argument(
        "--no-zmp-visual",
        action="store_true",
    )

    p.add_argument(
        "--no-swing-visual",
        action="store_true",
        help="Disable desired swing-foot trajectory visualization.",
    )

    p.add_argument(
        "--opaque-robot",
        action="store_true",
    )

    p.add_argument(
        "--no-follow-camera",
        dest="follow_camera",
        action="store_false",
    )

    p.add_argument(
        "--exit-on-finish",
        action="store_true",
    )

    p.set_defaults(
        follow_camera=True,
        vy=0.0,
    )

    a = p.parse_args(argv)

    if (
        not all(
            math.isfinite(x)
            for x in (
                a.vx,
                a.duration,
                a.speed,
            )
        )
        or a.duration <= 0
        or a.speed <= 0
    ):

        p.error(
            "vx must be finite; duration and speed "
            "must be positive and finite."
        )

    return a


# ==========================================================
# 2. EVALUATION PLOTS
# ==========================================================

def plot_results(
    plotter,
    times,
    requested,
    applied,
    nominal,
    lower,
    upper,
    swing_started,
    height_update_allowed,
):

    import matplotlib.pyplot as plt

    figures = plotter.make_figures()

    # The original CP figure labels K as fixed.
    # Correct its two titles for adaptive runs.
    # Its plotted correction is already the executed output.

    for fig in figures:

        for ax in fig.axes:

            title = ax.get_title()

            if title.startswith((
                "CP X | K=",
                "CP Y | K=",
            )):

                prefix, rest = title.split(
                    " | K=",
                    1,
                )

                if ", dz=" in rest:

                    ax.set_title(
                        prefix
                        + " | K adaptive, dz="
                        + rest.split(", dz=", 1)[1]
                    )

    t = np.asarray(times)

    req = np.asarray(requested)
    app = np.asarray(applied)

    swing_started = np.asarray(
        swing_started,
        dtype=bool,
    )

    height_update_allowed = np.asarray(
        height_update_allowed,
        dtype=bool,
    )

    # --------------------------------------------------
    # Adaptive parameter plots
    # --------------------------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(11, 8),
    )

    fig.suptitle(
        CASE_NAME + " | Adaptive parameters",
        fontweight="bold",
    )

    parameter_info = (

        (
            "CP gain X",
            "Gain",
            1,
        ),

        (
            "CP gain Y",
            "Gain",
            1,
        ),

        (
            "Swing height",
            "mm",
            1000,
        ),
    )

    for i, (label, unit, scale) in enumerate(
        parameter_info
    ):

        ax = axes[i]

        ax.plot(
            t,
            scale * req[:, i],
            "--",
            label="Requested",
            linewidth=1.3,
        )

        ax.step(
            t,
            scale * app[:, i],
            where="post",
            label="Applied",
            linewidth=1.5,
        )

        ax.axhline(
            scale * nominal[i],
            color="0.4",
            linestyle=":",
            label="Nominal",
        )

        ax.axhline(
            scale * lower[i],
            color="0.6",
            linestyle="--",
            linewidth=0.7,
        )

        ax.axhline(
            scale * upper[i],
            color="0.6",
            linestyle="--",
            linewidth=0.7,
        )

        if i == 2:

            # Mark ticks where the requested swing
            # height is allowed to update the trajectory.

            ax.scatter(
                t[height_update_allowed],
                scale * app[height_update_allowed, i],
                s=12,
                label="Height update allowed",
                zorder=3,
            )

            # Mark the beginning of each SSP separately.

            ax.scatter(
                t[swing_started],
                scale * app[swing_started, i],
                s=28,
                marker="x",
                label="SSP entry",
                zorder=4,
            )

        ax.set_ylabel(unit)

        ax.set_title(label)

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend(
            loc="best"
        )

    axes[-1].set_xlabel(
        "Controller time t_k (s)"
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    plt.show(block=True)


# ==========================================================
# 3. SIMULATION RUNNER
# ==========================================================

def run(argv=None):

    args = parse_args(argv)

    # --------------------------------------------------
    # 3.1. Load ONNX Actor
    # --------------------------------------------------

    policy = OnnxPolicy(
        args.policy_dir
    )

    lo, hi = policy.metadata[
        "control"
    ]["vx_range_m_s"]

    if not lo <= args.vx <= hi:

        raise SystemExit(
            f"vx must be in [{lo}, {hi}] m/s."
        )

    # --------------------------------------------------
    # 3.2. Initialize MuJoCo and BAM
    # --------------------------------------------------

    xml = find_mjcf(
        args.xml
    )

    model = mujoco.MjModel.from_xml_path(
        str(xml)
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

    # --------------------------------------------------
    # 3.3. Initialize adaptive controller
    # --------------------------------------------------

    adaptive = AdaptiveController(
        model,
        policy,
    )

    adaptive.reset(data)

    controller = adaptive.controller

    dt = adaptive.dt
    physics_dt = adaptive.physics_dt
    nsub = adaptive.nsub

    # --------------------------------------------------
    # 3.4. Velocity reference and simulation duration
    # --------------------------------------------------

    try:

        ramp_up, ramp_down = resolve_ramp_durations(
            args,
            adaptive.config.period_phase,
        )

    except ValueError as exc:

        raise SystemExit(
            str(exc)
        ) from None

    cycles = math.ceil(
        args.duration / dt
    )

    base_id = controller.estimator.base_id

    # --------------------------------------------------
    # 3.5. Plotter and visualizer
    # --------------------------------------------------

    plotter = (

        None

        if args.no_plot

        else WalkPlotter(
            controller,
            case_name=CASE_NAME,
        )
    )

    visual = (

        None

        if args.no_gui

        else WalkVisualizer(

            zmp_enabled=not args.no_zmp_visual,

            swing_enabled=not args.no_swing_visual,
        )
    )

    zmp_enabled = (

        visual is not None

        and visual.zmp_enabled
    )

    swing_enabled = (

        visual is not None

        and visual.swing_enabled
    )

    # Avoid duplicate wrench measurements when
    # the full model-based plotter is enabled.

    support_reader = plotter

    if (
        zmp_enabled
        and support_reader is None
    ):

        support_reader = WalkPlotter(
            controller,
            case_name=CASE_NAME,
        )

    # --------------------------------------------------
    # 3.6. Keyboard external disturbance
    # --------------------------------------------------

    push = (

        None

        if args.no_gui

        else KeyboardPush(
            model,
            base_id,
            physics_dt,
        )
    )

    viewer_ctx = nullcontext(None)

    if push is not None:

        from mujoco import viewer as mj_viewer

        viewer_ctx = mj_viewer.launch_passive(
            model,
            data,
            key_callback=push.key_callback,
        )

    # --------------------------------------------------
    # 3.7. Simulation information
    # --------------------------------------------------

    print(
        f"{CASE_NAME}\n"
        f"Policy: {policy.model_path}\n"
        f"MJCF: {xml}"
    )

    print(
        f"Actor observation dimension: {OBS_DIM} | "
        f"Action dimension: {ACTION_DIM}"
    )

    print(
        f"Metadata schema version: "
        f"{policy.metadata['schema_version']}"
    )

    print(
        f"vx={args.vx:g} m/s | "
        f"duration={args.duration:g} s | "
        f"ramp up/down={ramp_up:g}/{ramp_down:g} s"
    )

    print(
        f"Control dt={dt:g} s | "
        f"physics dt={physics_dt:g} s | "
        f"substeps={nsub}"
    )

    print(
        "Height update: first half of planned SSP; "
        "held during second half of SSP and DSP."
    )

    print(
        "ZMP visualization: "
        f"{'ON' if zmp_enabled else 'OFF'}"
    )

    print(
        "Desired swing trajectory visualization: "
        f"{'ON (purple)' if swing_enabled else 'OFF'}"
    )

    if swing_enabled:

        print(
            "Swing reference frame: World "
            "(P = W; no measured-foot anchoring)."
        )

    actuator.print_info()

    if push is not None:

        print(
            f"Keyboard pushes W: +X heading; "
            f"A: +Y heading; "
            f"{PUSH_FORCE:g} N for "
            f"{PUSH_DURATION:g} s."
        )

    # --------------------------------------------------
    # 3.8. Evaluation buffers
    # --------------------------------------------------

    times = []

    requested = []

    applied = []

    swing_started_history = []

    height_update_history = []

    swing_start_count = 0

    height_update_count = 0

    min_z = math.inf

    max_tilt = 0.0

    peak_torque = 0.0

    vel_sq = 0.0

    last_report = -1

    stopped = "completed"

    t0 = float(data.time)

    # --------------------------------------------------
    # 3.9. Simulation loop
    # --------------------------------------------------

    with viewer_ctx as viewer:

        try:

            if viewer is not None:

                with viewer.lock():

                    if (
                        zmp_enabled
                        and not args.opaque_robot
                    ):

                        viewer.opt.flags[
                            mujoco.mjtVisFlag.mjVIS_TRANSPARENT
                        ] = 1

                    viewer.cam.azimuth = 145.0

                    viewer.cam.elevation = -20.0

                    viewer.cam.distance = 1.0

                    viewer.cam.lookat[:] = [
                        0.0,
                        0.0,
                        0.17,
                    ]

                    if args.follow_camera:

                        viewer.cam.lookat[:2] = (
                            data.xpos[base_id, :2]
                        )

                viewer.sync()

            for _ in range(cycles):

                if (
                    viewer is not None
                    and not viewer.is_running()
                ):

                    stopped = "viewer closed"

                    break

                start = time.perf_counter()

                t = float(data.time) - t0

                # --------------------------------------
                # 1. Reference velocity
                # --------------------------------------

                cmd = velocity_reference(

                    t,

                    args.vx,

                    0.0,

                    args.duration,

                    ramp_up,

                    ramp_down,
                )

                # --------------------------------------
                # 2. Adaptive model-based controller
                # --------------------------------------

                out = adaptive.step(
                    data,
                    cmd[0],
                )

                req = (

                    adaptive.last_requested_parameters[0]

                    .copy()
                )

                app = np.r_[

                    out.cp_gain[0]
                    .detach()
                    .cpu()
                    .numpy(),

                    out.swing_height[0].item(),
                ]

                # --------------------------------------
                # 3. Apply WBIK joint position command
                # --------------------------------------

                actuator.set_position_target(

                    out.q_cmd[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                physics_start = float(
                    data.time
                )

                for _ in range(nsub):

                    actuator.update()

                    if push is None:

                        mujoco.mj_step(
                            model,
                            data,
                        )

                    else:

                        push.step(data)

                # --------------------------------------
                # 4. Validate physical simulation
                # --------------------------------------

                if not math.isclose(

                    float(data.time) - physics_start,

                    dt,

                    abs_tol=1e-8,

                    rel_tol=0,
                ):

                    raise RuntimeError(
                        "Unexpected MuJoCo time increment."
                    )

                if (

                    not np.isfinite(data.qpos).all()

                    or not np.isfinite(data.qvel).all()
                ):

                    raise FloatingPointError(
                        "Non-finite physics state."
                    )

                # Refresh post-physics Cartesian
                # positions and subtree velocity.

                mujoco.mj_forward(
                    model,
                    data,
                )

                mujoco.mj_subtreeVel(
                    model,
                    data,
                )

                elapsed = float(data.time) - t0

                com_vel = np.array(

                    data.subtree_linvel[
                        base_id, :2
                    ],

                    copy=True,
                )

                err = (

                    com_vel

                    - np.asarray(cmd)
                )

                vel_sq += float(
                    err @ err
                )

                # --------------------------------------
                # 5. Record adaptive parameters
                # --------------------------------------

                times.append(t)

                requested.append(req)

                applied.append(app)

                started = bool(
                    out.swing_started[0]
                )

                height_update_allowed = bool(
                    out.swing_height_update_allowed[0]
                )

                swing_started_history.append(
                    started
                )

                height_update_history.append(
                    height_update_allowed
                )

                swing_start_count += int(
                    started
                )

                height_update_count += int(
                    height_update_allowed
                )

                # --------------------------------------
                # 6. Physical performance metrics
                # --------------------------------------

                min_z = min(

                    min_z,

                    float(
                        data.xpos[base_id, 2]
                    ),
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

                peak_torque = max(

                    peak_torque,

                    float(

                        np.abs(
                            data.qfrc_actuator
                        ).max()
                    ),
                )

                # --------------------------------------
                # 7. Record model-based plots
                # --------------------------------------

                if plotter is not None:

                    plotter.record(
                        out,
                        data,
                        cmd,
                    )

                # --------------------------------------
                # 8. Update ZMP visualization
                # --------------------------------------

                if zmp_enabled:

                    active, polygon, zmp = (

                        plotter.latest_support_world()

                        if plotter is not None

                        else support_reader.measure_support_world(
                            data
                        )
                    )

                    visual.update_zmp(

                        elapsed,

                        active,

                        polygon,

                        zmp,

                        float(

                            data.geom_xpos[
                                support_reader.floor_geom_id,
                                2,
                            ]
                        ),
                    )

                # --------------------------------------
                # 9. Update desired swing trajectory
                # --------------------------------------

                # WalkOutput.feet_des contains the exact
                # reference generated by the swing
                # trajectory generator at t_(k+1).
                #
                # Standalone MuJoCo uses coincident
                # planning and World frames:
                #
                #     feet_des_world = feet_des_plan
                #
                # Therefore no additional translation
                # or rotation is required.
                #
                # Capture Point corrections, adaptive
                # swing height and planner reanchoring
                # are already included in feet_des.
                #
                # Do not use measured foot positions
                # to translate the desired trajectory.
                #
                # Keep this visualization independent
                # from ZMP and Matplotlib logging.

                if swing_enabled:

                    visual.update_swing_trajectory(

                        time_s=elapsed,

                        output=out,
                    )

                # --------------------------------------
                # 10. Update MuJoCo viewer
                # --------------------------------------

                if (

                    viewer is not None

                    and viewer.is_running()
                ):

                    force, key = (
                        push.active_force()
                    )

                    visual.update_external_force(

                        data.subtree_com[base_id],

                        force,

                        key,

                        nominal_force=PUSH_FORCE,
                    )

                    with viewer.lock():

                        if args.follow_camera:

                            viewer.cam.lookat[:2] = (
                                data.xpos[base_id, :2]
                            )

                        visual.draw(viewer)

                    viewer.sync()

                    sleep_s = (

                        dt / args.speed

                        - (
                            time.perf_counter()
                            - start
                        )
                    )

                    if sleep_s > 0:

                        time.sleep(sleep_s)

                # --------------------------------------
                # 11. Terminal diagnostics
                # --------------------------------------

                sec = int(
                    elapsed + 1e-9
                )

                if (

                    sec > last_report

                    and sec % 2 == 0
                ):

                    last_report = sec

                    print(

                        f"t={elapsed:5.2f} s | "

                        f"vx_ref={cmd[0]:+.3f} | "

                        f"vx_CoM={com_vel[0]:+.3f} m/s | "

                        f"Kx={app[0]:.3f} "

                        f"Ky={app[1]:.3f} | "

                        f"h={1000 * app[2]:.2f} mm | "

                        f"tilt={tilt:.1f} deg"
                    )

                # --------------------------------------
                # 12. Fall detection
                # --------------------------------------

                if tilt > 60.0:

                    stopped = (

                        f"fall detected at "

                        f"{elapsed:.3f} s "

                        f"(tilt={tilt:.1f} deg)"
                    )

                    break

        except KeyboardInterrupt:

            stopped = "interrupted"

        finally:

            if push is not None:

                push.stop()

                visual.update_external_force()

                if (

                    viewer is not None

                    and viewer.is_running()
                ):

                    with viewer.lock():

                        visual.draw(viewer)

                    viewer.sync()

                print(

                    f"Keyboard pushes started: "

                    f"{len(push.events)}"
                )

        # --------------------------------------------------
        # 3.10. Evaluation summary
        # --------------------------------------------------

        print(
            f"\nStatus: {stopped}"
        )

        if times:

            completed_ticks = len(times)

            print(

                f"Completed {completed_ticks}/{cycles} ticks | "

                f"simulated {completed_ticks * dt:.2f} s"
            )

            print(

                f"CoM XY velocity RMSE: "

                f"{math.sqrt(vel_sq / completed_ticks):.6f} m/s"
            )

            print(

                f"Min base z={min_z:.4f} m | "

                f"max tilt={max_tilt:.2f} deg | "

                f"peak sampled torque={peak_torque:.4f} Nm"
            )

            # ----------------------------------------------
            # Swing height adaptation statistics
            # ----------------------------------------------

            print(

                f"SSP start events: "

                f"{swing_start_count}"
            )

            print(

                f"Swing height update events: "

                f"{height_update_count}"
            )

            print(

                f"Height update allowed ratio: "

                f"{height_update_count / completed_ticks:.4f}"
            )

            if swing_start_count > 0:

                print(

                    f"Height updates per SSP: "

                    f"{height_update_count / swing_start_count:.4f}"
                )

            # ----------------------------------------------
            # Requested and applied parameter ranges
            # ----------------------------------------------

            for name, values in (

                (
                    "Requested",
                    requested,
                ),

                (
                    "Applied",
                    applied,
                ),
            ):

                a = np.asarray(values)

                print(

                    f"{name} min={a.min(0)}; "

                    f"max={a.max(0)} "

                    "(Kx, Ky, h in m)"
                )

        # --------------------------------------------------
        # 3.11. Keep viewer open after simulation
        # --------------------------------------------------

        if (

            viewer is not None

            and viewer.is_running()

            and not args.exit_on_finish
        ):

            print(

                "Close MuJoCo viewer "

                "to see plots / exit."
            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.05)

    # --------------------------------------------------
    # 3.12. Display evaluation plots
    # --------------------------------------------------

    if (

        plotter is not None

        and plotter.n_samples
    ):

        plot_results(

            plotter=plotter,

            times=times,

            requested=requested,

            applied=applied,

            nominal=adaptive.mapper.nominal,

            lower=adaptive.mapper.lower,

            upper=adaptive.mapper.upper,

            swing_started=swing_started_history,

            height_update_allowed=height_update_history,
        )

    if stopped.startswith("fall detected"):

        raise SystemExit(1)


if __name__ == "__main__":
    run()
