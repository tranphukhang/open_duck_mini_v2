
"""MuJoCo simulation runner for Open Duck Mini V6 with BAM M5.
Matplotlib is opened only after the MuJoCo viewer has closed.
"""
from __future__ import annotations

import argparse
import math
import time
from threading import Lock
from contextlib import nullcontext
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "capture_point.model_based"

import mujoco
import numpy as np
import torch

from .actuator_interface import ActuatorInterface
from .walk_controller import WalkConfig, WalkController, JOINT_NAMES
from .walk_plotter import WalkPlotter
from .terrain_cfg import TERRAIN_MODES, load_terrain_model, out_of_terrain_patch
from .walk_visualizer import WalkVisualizer
from .velocity_preview import VelocityPreview, adaptive_ramp_duration


HERE = Path(__file__).resolve().parent

CASE_NAME = "V6 - BAM M5"

# Keyboard push: W = +heading X, A = +heading Y.
# Sample yaw once at pulse onset; hold the resulting world force fixed.

PUSH_FORCE = 2.0
PUSH_DURATION = 0.12


class KeyboardPush:
    """One non-overlapping force pulse per accepted key event.

    The viewer callback runs on another thread; it only requests a push.
    All force application stays on the simulation thread.
    """

    def __init__(self, model, base_id, physics_dt):

        self.model = model
        self.base_id = int(base_id)
        self.dt = float(physics_dt)

        ticks = PUSH_DURATION / self.dt
        self.nsteps = int(round(ticks))

        if self.nsteps < 1 or not math.isclose(
            ticks,
            self.nsteps,
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "PUSH_DURATION must be an integer multiple "
                "of physics dt"
            )

        self.lock = Lock()

        self.pending = None
        self.remaining = 0
        self.enabled = True

        self.force = np.zeros(3, dtype=np.float64)
        self.zero_torque = np.zeros(3, dtype=np.float64)

        self.generalized = np.zeros(
            model.nv,
            dtype=np.float64,
        )

        self.saved_qfrc = np.zeros(
            model.nv,
            dtype=np.float64,
        )

        self.start_time = 0.0
        self.start_yaw = 0.0

        self.active_key = None
        self.events = []

    def key_callback(self, keycode):

        # GLFW key codes for letters are uppercase ASCII.
        # Accept lowercase too.

        if keycode in (ord("W"), ord("w")):
            direction = "W"

        elif keycode in (ord("A"), ord("a")):
            direction = "A"

        else:
            return

        with self.lock:

            if (
                self.enabled
                and self.pending is None
                and self.remaining == 0
            ):
                self.pending = direction

    def step(self, data):
        """Advance exactly one physics step."""

        started = None

        with self.lock:

            if (
                self.remaining == 0
                and self.pending is not None
            ):

                started = self.pending
                self.pending = None
                self.remaining = self.nsteps

                # Refresh kinematics BEFORE reading yaw.

                mujoco.mj_kinematics(
                    self.model,
                    data,
                )

                R = data.xmat[
                    self.base_id
                ].reshape(3, 3)

                # Heading is the horizontal projection
                # of base +X.

                if math.hypot(
                    R[0, 0],
                    R[1, 0],
                ) > 1e-8:

                    self.start_yaw = math.atan2(
                        R[1, 0],
                        R[0, 0],
                    )

                else:

                    self.start_yaw = math.atan2(
                        -R[0, 1],
                        R[1, 1],
                    )

                c = math.cos(self.start_yaw)
                sn = math.sin(self.start_yaw)

                if started == "W":

                    self.force[:] = (
                        PUSH_FORCE * c,
                        PUSH_FORCE * sn,
                        0.0,
                    )

                else:

                    self.force[:] = (
                        -PUSH_FORCE * sn,
                        PUSH_FORCE * c,
                        0.0,
                    )

                self.active_key = started
                self.start_time = float(data.time)

                self.events.append(
                    (self.start_time, started)
                )

            active = self.remaining > 0

        if started is not None:

            axis = (
                "+X_H"
                if started == "W"
                else "+Y_H"
            )

            print(
                f"[PUSH] t={self.start_time:.4f} s | "
                f"{started}: {axis}, "
                f"{PUSH_FORCE:g} N, "
                f"{PUSH_DURATION:g} s | "
                f"yaw={math.degrees(self.start_yaw):.2f} deg | "
                f"f_W=({self.force[0]:.3f}, "
                f"{self.force[1]:.3f}, 0) N"
            )

        if not active:

            mujoco.mj_step(
                self.model,
                data,
            )

            return

        # Refresh positional kinematics at current qpos
        # before evaluating the whole-robot CoM
        # and the Jacobian.

        if started is None:

            mujoco.mj_kinematics(
                self.model,
                data,
            )

        mujoco.mj_comPos(
            self.model,
            data,
        )

        point = data.subtree_com[
            self.base_id
        ].copy()

        self.generalized.fill(0.0)

        mujoco.mj_applyFT(
            self.model,
            data,
            self.force,
            self.zero_torque,
            point,
            self.base_id,
            self.generalized,
        )

        # Preserve unrelated applied generalized forces.

        self.saved_qfrc[:] = data.qfrc_applied

        data.qfrc_applied[:] += self.generalized

        try:

            mujoco.mj_step(
                self.model,
                data,
            )

        finally:

            data.qfrc_applied[:] = self.saved_qfrc

        with self.lock:

            self.remaining -= 1

            if self.remaining == 0:

                self.force.fill(0.0)

                self.active_key = None

    def active_force(self):
        """Return the active force and keyboard direction."""

        with self.lock:

            if self.remaining <= 0:

                return None, None

            return (
                self.force.copy(),
                self.active_key,
            )

    def stop(self):
        """Disable requests and cancel any remaining pulse."""

        with self.lock:

            self.enabled = False
            self.pending = None
            self.remaining = 0

            self.force.fill(0.0)

            self.active_key = None


# ==========================================================
# 1. MJCF AND SIMULATION INITIALIZATION
# ==========================================================

def find_mjcf(xml_path: str | None) -> Path:

    if xml_path is not None:

        path = (
            Path(xml_path)
            .expanduser()
            .resolve()
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Khong tim thay MJCF: {path}"
            )

        return path

    for root in (HERE, *HERE.parents):

        path = (
            root
            / "xmls"
            / "scene_flat_terrian_v6.xml"
        )

        if path.is_file():

            return path

    raise FileNotFoundError(
        "Khong tim thay "
        "xmls/scene_flat_terrian_v6.xml. "
        "Hay dung --xml."
    )


def initialize_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:

    home_id = next(
        (
            i
            for i in range(model.nkey)
            if model.key(i).name == "home"
        ),
        None,
    )

    if home_id is None:

        raise ValueError(
            "MJCF phai co keyframe ten 'home'."
        )

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        home_id,
    )

    mujoco.mj_forward(
        model,
        data,
    )


# ==========================================================
# 2. VELOCITY REFERENCE
# ==========================================================

def resolve_ramp_durations(
    args,
    period_phase: float,
) -> tuple[float, float]:
    """Resolve automatic or manually specified ramps."""

    auto_duration = adaptive_ramp_duration(
        args.vx,
        args.vy,
        period_phase,
    )

    ramp_up = (

        auto_duration

        if args.ramp_up is None

        else args.ramp_up
    )

    ramp_down = (

        auto_duration

        if args.ramp_down is None

        else args.ramp_down
    )

    if not all(

        math.isfinite(v) and v >= 0.0

        for v in (
            ramp_up,
            ramp_down,
        )
    ):

        raise ValueError(
            "Ramp durations must be "
            "finite and nonnegative"
        )

    if (
        ramp_up + ramp_down
        > args.duration + 1e-12
    ):

        raise ValueError(
            f"--duration={args.duration:g} s is too short for "
            f"ramp-up={ramp_up:g} s and "
            f"ramp-down={ramp_down:g} s. "
            "Increase --duration "
            "(or explicitly override ramp times)."
        )

    return ramp_up, ramp_down


def runner_command_time(
    scheduler,
    physics_elapsed: float,
) -> float:
    """Use the integer scheduler clock and verify MuJoCo synchronization."""
    if scheduler.tick.numel() != 1:
        raise ValueError("Standalone runner requires exactly one environment")

    if not math.isfinite(physics_elapsed):
        raise ValueError("Physics elapsed time must be finite")

    t_cmd = int(scheduler.tick[0].item()) * scheduler.dt

    if not math.isclose(
        t_cmd, physics_elapsed, rel_tol=0.0, abs_tol=1e-7,
    ):
        raise RuntimeError(
            "Controller and MuJoCo clocks are not synchronized: "
            f"controller={t_cmd:.9f} s, physics={physics_elapsed:.9f} s"
        )

    return t_cmd


def build_velocity_preview(
    t: float,
    vx: float,
    vy: float,
    duration: float,
    ramp_up: float,
    ramp_down: float,
    *,
    device="cpu",
) -> VelocityPreview:
    """Build the known motion profile relative to the current tick."""
    if not all(math.isfinite(x) for x in (
        t, vx, vy, duration, ramp_up, ramp_down,
    )):
        raise ValueError("Velocity preview parameters must be finite")

    if t < 0.0:
        raise ValueError("Motion elapsed time must be nonnegative")

    target_velocity = torch.tensor(
        [[vx, vy]], dtype=torch.float32, device=device,
    )
    elapsed = torch.tensor([t], dtype=torch.float32, device=device)

    return VelocityPreview.from_motion(
        target_velocity=target_velocity,
        elapsed=elapsed,
        duration=duration,
        ramp_up=ramp_up,
        ramp_down=ramp_down,
    )


# ==========================================================
# 3. COMMAND-LINE ARGUMENTS
# ==========================================================

def parse_args(
    argv: list[str] | None = None,
):

    parser = argparse.ArgumentParser(
        description=(
            "Open Duck Mini V6 - Model-based Walking"
        )
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help="Thoi gian mo phong [s]",
    )

    parser.add_argument(
        "--vx",
        type=float,
        default=0.06,
        help="Van toc X dat [m/s]",
    )

    parser.add_argument(
        "--vy",
        type=float,
        default=0.0,
        help="Van toc Y dat [m/s]",
    )

    parser.add_argument(
        "--ramp-up",
        type=float,
        default=None,
        help=(
            "Thoi gian tang toc [s]; "
            "mac dinh tu dong; 0 = tat noi suy"
        ),
    )

    parser.add_argument(
        "--ramp-down",
        type=float,
        default=0.0,
        help=(
            "Thoi gian giam toc [s]; "
            "mac dinh tu dong; 0 = tat noi suy"
        ),
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Toc do xem: 1=real time",
    )

    parser.add_argument(
        "--xml",
        type=str,
        default=None,
        help="Duong dan toi MJCF scene",
    )

    parser.add_argument("--terrain", choices=TERRAIN_MODES, default="flat")
    parser.add_argument("--swing-height-mm", type=float, default=10.0,
                        help="Fixed swing height [mm]")

    camera = (
        parser.add_mutually_exclusive_group()
    )

    camera.add_argument(
        "--follow-camera",
        dest="follow_camera",
        action="store_true",
        help="Camera theo robot theo X/Y (mac dinh)",
    )

    camera.add_argument(
        "--no-follow-camera",
        dest="follow_camera",
        action="store_false",
        help="Giu tam camera co dinh",
    )

    parser.set_defaults(
        follow_camera=True
    )

    parser.add_argument(
        "--exit-on-finish",
        action="store_true",
        help=(
            "Dong viewer ngay khi mo phong xong, "
            "sau do ve plot"
        ),
    )

    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Khong mo MuJoCo Viewer",
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Khong ghi va hien thi do thi",
    )

    parser.add_argument(
        "--no-zmp-visual",
        action="store_true",
        help=(
            "Tat ZMP va support polygon trong viewer"
        ),
    )

    parser.add_argument(
        "--opaque-robot",
        action="store_true",
        help=(
            "Giu robot khong trong suot "
            "khi bat ZMP overlay"
        ),
    )

    args = parser.parse_args(argv)
    if not math.isfinite(args.swing_height_mm) or args.swing_height_mm <= 0:
        parser.error("--swing-height-mm must be positive and finite")

    if not all(

        math.isfinite(x)

        for x in (
            args.duration,
            args.vx,
            args.vy,
            args.speed,
        )
    ):

        parser.error(
            "Tat ca gia tri tham so phai huu han"
        )

    if (
        args.duration <= 0
        or args.speed <= 0
    ):

        parser.error(
            "--duration va --speed phai > 0"
        )

    for value in (
        args.ramp_up,
        args.ramp_down,
    ):

        if value is not None and (

            not math.isfinite(value)

            or value < 0.0
        ):

            parser.error(
                "--ramp-up va --ramp-down "
                "phai huu han va >= 0"
            )

    return args


# ==========================================================
# 4. SIMULATION RUNNER
# ==========================================================

def run(
    argv: list[str] | None = None,
) -> None:
    """Run the V6 model-based controller with BAM M5."""

    args = parse_args(argv)

    config = WalkConfig(
        swing_height=args.swing_height_mm / 1000.0,
        step_gain=(1.0, 1.0),
    )

    try:

        ramp_up, ramp_down = (
            resolve_ramp_durations(
                args,
                config.period_phase,
            )
        )

    except ValueError as exc:

        raise SystemExit(str(exc)) from None

    # --------------------------------------------------
    # 4.1. Initialize MuJoCo
    # --------------------------------------------------

    xml = find_mjcf(
        args.xml
    )

    model = load_terrain_model(xml, args.terrain)

    data = mujoco.MjData(model)

    # BAM must set its armature before resetting
    # the robot to home.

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

    mujoco.mj_forward(
        model,
        data,
    )

    # --------------------------------------------------
    # 4.2. Initialize model-based controller
    # --------------------------------------------------

    controller = WalkController(
        model,
        num_envs=1,
        config=config,
        device="cpu",
    )

    controller.reset(data)

    # --------------------------------------------------
    # 4.3. Initialize plotter and visualizer
    # --------------------------------------------------

    plotter = (

        None

        if args.no_plot

        else WalkPlotter(
            controller,
            case_name=CASE_NAME,
            planar_diagnostics=args.terrain == 'flat',
        )
    )

    walk_visualizer = (

        None

        if args.no_gui

        else WalkVisualizer(
            zmp_enabled=(args.terrain == 'flat' and not args.no_zmp_visual),
        )
    )

    zmp_visual_enabled = (

        walk_visualizer is not None

        and walk_visualizer.zmp_enabled
    )

    # No duplicate wrench measurement if full plotting
    # is enabled. With --no-plot, use only the support
    # measurement.

    support_reader = plotter

    if (
        zmp_visual_enabled
        and support_reader is None
    ):

        support_reader = WalkPlotter(
            controller,
            case_name=CASE_NAME,
        )

    # --------------------------------------------------
    # 4.4. Simulation timing
    # --------------------------------------------------

    physics_dt = float(
        model.opt.timestep
    )

    nsub_float = (
        config.dt / physics_dt
    )

    nsub = int(
        round(nsub_float)
    )

    if (
        nsub < 1
        or not math.isclose(
            nsub_float,
            nsub,
            rel_tol=1e-9,
            abs_tol=1e-8,
        )
    ):

        raise ValueError(
            "dt dieu khien phai la boi so nguyen "
            "cua timestep MuJoCo"
        )

    cycles = math.ceil(
        args.duration / config.dt
    )

    base_id = (
        controller.estimator.base_id
    )

    # These foot-site indices are retained for
    # support-anchored CoM tracking diagnostics.

    foot_site_ids = list(
        controller.estimator.foot_site_ids
    )

    # --------------------------------------------------
    # 4.5. Print simulation information
    # --------------------------------------------------

    print("=" * 65)

    print(
        "Open Duck Mini V6 - Model-based Walking"
    )

    print(f"MJCF: {xml}")
    print(f"Terrain: {args.terrain} | Swing height: {args.swing_height_mm:g} mm")
    if args.terrain == "rough":
        print("Planar ZMP/support/wrench diagnostics disabled; LIPM-MPC unchanged.")

    print(
        f"vx={args.vx:.3f} m/s, "
        f"vy={args.vy:.3f} m/s, "
        f"T={args.duration:.2f} s"
    )

    print(
        f"Velocity profile: ramp up={ramp_up:g} s "
        f"({'auto' if args.ramp_up is None else 'manual'}), "
        f"ramp down={ramp_down:g} s "
        f"({'auto' if args.ramp_down is None else 'manual'})"
    )

    print(
        f"Control dt={config.dt:.4f} s; "
        f"physics dt={physics_dt:.4f} s; "
        f"steps/cmd={nsub}"
    )

    print(
        f"Control frequency: "
        f"{1.0 / config.dt:.1f} Hz"
    )

    print(
        f"Physics frequency: "
        f"{1.0 / physics_dt:.1f} Hz"
    )

    print(
        f"BAM update frequency: "
        f"{1.0 / physics_dt:.1f} Hz"
    )

    print(
        "ZMP visualization: "
        f"{'ON' if zmp_visual_enabled else 'OFF'}"
    )

    print("=" * 65)

    actuator.print_info()

    # --------------------------------------------------
    # 4.6. Keyboard push and viewer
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

    if not args.no_gui:

        from mujoco import viewer as mj_viewer

        print(
            "Keyboard push: "
            "W = +X_H (red), A = +Y_H (blue), "
            f"{PUSH_FORCE:g} N / {PUSH_DURATION:g} s; "
            "heading fixed at pulse onset"
        )

        viewer_ctx = mj_viewer.launch_passive(
            model,
            data,
            key_callback=push.key_callback,
        )

    # --------------------------------------------------
    # 4.7. Evaluation metrics
    # --------------------------------------------------

    num_valid = 0
    num_run = 0

    com_xy_err_squared = 0.0
    vel_x_sq = 0.0
    vel_y_sq = 0.0

    min_base_z = math.inf

    max_actuator_torque = 0.0

    last_report = -1

    initial_time = float(data.time)

    # --------------------------------------------------
    # 4.8. Simulation loop
    # --------------------------------------------------

    with viewer_ctx as viewer:

        if viewer is not None:

            with viewer.lock():

                if (
                    zmp_visual_enabled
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

                print(
                    "Nguoi dung da dong viewer "
                    "truoc khi het mo phong."
                )

                break

            if args.terrain == "rough" and out_of_terrain_patch(data.xpos[base_id, :2]):
                print("Stopped: finite Random Grid patch edge reached.")
                break

            wall_start = time.perf_counter()

            # ------------------------------------------
            # 1. Reference velocity and preview
            # ------------------------------------------

            physics_elapsed = float(data.time) - initial_time
            t_cmd = runner_command_time(
                controller.scheduler, physics_elapsed,
            )

            preview = build_velocity_preview(
                t_cmd,
                args.vx,
                args.vy,
                args.duration,
                ramp_up,
                ramp_down,
                device=controller.device,
            )

            # Preserve the existing instantaneous-command logging API.
            cmd = preview.velocity_at(0.0)[0].detach().cpu().tolist()

            # ------------------------------------------
            # 2. Model-based gait controller
            # ------------------------------------------
            mujoco.mj_forward(model, data)

            out = controller.step(
                data,
                preview,
            )

            q_target = (
                out.q_cmd[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

            if (
                q_target.shape != (10,)
                or not np.isfinite(q_target).all()
            ):

                raise FloatingPointError(
                    "q_cmd khong hop le"
                )

            # ------------------------------------------
            # 3. Apply WBIK joint position command
            # ------------------------------------------

            # Hold the position target at 50 Hz,
            # update BAM at every physics step.

            actuator.set_position_target(
                q_target
            )

            physics_start = float(data.time)

            for _ in range(nsub):

                actuator.update()

                if push is None:

                    mujoco.mj_step(
                        model,
                        data,
                    )

                else:

                    push.step(data)

            # ------------------------------------------
            # 4. Validate physical simulation
            # ------------------------------------------

            if not math.isclose(
                float(data.time) - physics_start,
                nsub * physics_dt,
                rel_tol=0.0,
                abs_tol=1e-8,
            ):

                raise RuntimeError(
                    "Unexpected MuJoCo time increment"
                )

            if not (

                np.isfinite(data.qpos).all()

                and np.isfinite(data.qvel).all()
            ):

                raise FloatingPointError(
                    "Trang thai MuJoCo khong huu han"
                )

            # Same post-physics world-frame CoM velocity as RL deployment.
            mujoco.mj_forward(model, data)
            mujoco.mj_subtreeVel(model, data)
            com_vel = np.array(data.subtree_linvel[base_id, :2], copy=True)
            vel_err = com_vel - np.asarray(cmd)
            vel_x_sq += float(vel_err[0] ** 2)
            vel_y_sq += float(vel_err[1] ** 2)

            elapsed = (
                float(data.time)
                - initial_time
            )

            # ------------------------------------------
            # 5. Record model-based plots
            # ------------------------------------------

            # Only record in RAM here.
            # Matplotlib opens after the viewer closes.

            if plotter is not None:

                plotter.record(
                    out,
                    data,
                    cmd,
                )

            # ------------------------------------------
            # 6. ZMP and support visualization
            # ------------------------------------------

            if zmp_visual_enabled:

                if plotter is not None:

                    active, polygon, zmp = (
                        plotter.latest_support_world()
                    )

                else:

                    active, polygon, zmp = (
                        support_reader.measure_support_world(
                            data
                        )
                    )

                walk_visualizer.update_zmp(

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

            # ------------------------------------------
            # 7. Read measured World-frame positions
            # ------------------------------------------

            # These measurements are used for CoM tracking
            # diagnostics and external-force visualization.

            com_world = np.asarray(
                data.subtree_com[base_id],
                dtype=float,
            )

            feet_world = np.asarray(
                data.site_xpos[foot_site_ids],
                dtype=float,
            )

            # ------------------------------------------
            # 8. CoM tracking performance
            # ------------------------------------------

            # Same support-foot anchoring as WalkPlotter,
            # including when --no-plot is enabled.
            #
            # This diagnostic convention is preserved
            # independently of swing visualization.

            feet_plan = (
                out.feet_des[0]
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            support = (
                out.contact[0]
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            if support.sum() <= 0:

                raise ValueError(
                    "Khong co chan ho tro "
                    "theo Contact Scheduler"
                )

            com_actual = (

                (
                    (
                        feet_plan
                        + com_world
                        - feet_world
                    )
                    * support[:, None]
                ).sum(axis=0)

                / support.sum()
            )

            com_des = (
                out.com_des[0]
                .detach()
                .cpu()
                .numpy()
            )

            err = (
                com_actual[:2]
                - com_des[:2]
            )

            com_xy_err_squared += float(
                np.dot(err, err)
            )

            min_base_z = min(
                min_base_z,
                float(
                    data.xpos[base_id, 2]
                ),
            )

            max_actuator_torque = max(
                max_actuator_torque,
                float(
                    np.abs(
                        data.qfrc_actuator
                    ).max()
                ),
            )

            num_valid += int(
                bool(out.valid[0])
            )

            num_run += 1

            # ------------------------------------------
            # 9. Render MuJoCo viewer
            # ------------------------------------------

            if (
                viewer is not None
                and viewer.is_running()
            ):

                force, key = (
                    push.active_force()
                )

                walk_visualizer.update_external_force(
                    com_world,
                    force,
                    key,
                    nominal_force=PUSH_FORCE,
                )

                with viewer.lock():

                    if args.follow_camera:

                        viewer.cam.lookat[:2] = (
                            data.xpos[base_id, :2]
                        )

                    walk_visualizer.draw(
                        viewer
                    )

                viewer.sync()

                sleep_s = (

                    config.dt / args.speed

                    - (
                        time.perf_counter()
                        - wall_start
                    )
                )

                if sleep_s > 0:

                    time.sleep(sleep_s)

            # ------------------------------------------
            # 10. Terminal diagnostics
            # ------------------------------------------

            sec = int(elapsed)

            if (
                sec > last_report
                and sec % 2 == 0
            ):

                last_report = sec

                print(
                    f"t={elapsed:5.2f} s | "
                    f"base z={data.xpos[base_id, 2]:.3f} m | "
                    f"CoM XY err={np.linalg.norm(err):.4f} m | "
                    f"peak sampled torque="
                    f"{max_actuator_torque:.3f} Nm"
                )

        # ----------------------------------------------
        # 4.9. Clear external force visualization
        # ----------------------------------------------

        if push is not None:

            push.stop()

            walk_visualizer.update_external_force()

            if (
                viewer is not None
                and viewer.is_running()
            ):

                with viewer.lock():

                    walk_visualizer.draw(viewer)

                viewer.sync()

            print(
                f"Keyboard pushes started: "
                f"{len(push.events)}"
            )

        # ----------------------------------------------
        # 4.10. Evaluation summary
        # ----------------------------------------------

        if num_run:

            print(
                f"\n--- Summary: {CASE_NAME} ---"
            )

            print(
                f"Simulated: {num_run * config.dt:.2f} s / "
                f"requested {args.duration:.2f} s"
            )

            print(
                f"CoM XY RMSE (support-anchored): "
                f"{math.sqrt(com_xy_err_squared / num_run):.5f} m"
            )

            rmse_vx = math.sqrt(vel_x_sq / num_run)
            rmse_vy = math.sqrt(vel_y_sq / num_run)
            rmse_vxy = math.hypot(rmse_vx, rmse_vy)

            print(f"CoM X velocity RMSE:  {rmse_vx:.6f} m/s")
            print(f"CoM Y velocity RMSE:  {rmse_vy:.6f} m/s")
            print(f"CoM XY velocity RMSE: {rmse_vxy:.6f} m/s")

            print(
                f"Min base z: {min_base_z:.5f} m"
            )

            print(
                f"Peak sampled |qfrc_actuator|: "
                f"{max_actuator_torque:.5f} N*m"
            )

            print(
                f"Valid controller ticks: "
                f"{num_valid}/{num_run}"
            )

        # ----------------------------------------------
        # 4.11. Keep final pose visible
        # ----------------------------------------------

        if (
            viewer is not None
            and viewer.is_running()
            and not args.exit_on_finish
        ):

            print(

                "\nMo phong da ket thuc. "
                "Dong MuJoCo Viewer de xem do thi."

                if plotter is not None

                else

                "\nMo phong da ket thuc. "
                "Dong MuJoCo Viewer de thoat."
            )

            while viewer.is_running():

                viewer.sync()

                time.sleep(0.05)

    # --------------------------------------------------
    # 4.12. Display Matplotlib figures
    # --------------------------------------------------

    # The viewer context has exited.
    # Matplotlib now owns its blocking event loop.

    if (
        plotter is not None
        and plotter.n_samples
    ):

        plotter.show(
            block=True
        )


if __name__ == "__main__":
    run()
