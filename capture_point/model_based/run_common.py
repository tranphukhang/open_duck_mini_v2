"""Shared MuJoCo simulation runner for the three compensation experiments.

Put this file and the three run_*.py entry points in capture_point/model_based/.
Matplotlib is opened only after the MuJoCo viewer has closed.
"""
from __future__ import annotations

import argparse
import math
import time
from threading import Lock
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from .load_compensation import CompensationMode, COMPENSATION_MODES
from .walk_controller import WalkConfig, WalkController, JOINT_NAMES
from .walk_plotter import WalkPlotter
from .walk_visualizer import WalkVisualizer

HERE = Path(__file__).resolve().parent
CASE_NAMES = {
    "baseline": "Baseline",
    "gravity_compensation": "Gravity Compensation",
    "gravity_wrench_compensation": "Gravity & Wrench Compensation",
}


# Keyboard push: W = +heading X, A = +heading Y.
# Sample yaw once at pulse onset; hold the resulting world force fixed.
PUSH_FORCE = 2.0          # N
PUSH_DURATION = 0.12      # seconds of simulation time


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
        if self.nsteps < 1 or not math.isclose(ticks, self.nsteps, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("PUSH_DURATION must be an integer multiple of physics dt")
        self.lock = Lock()
        self.pending = None
        self.remaining = 0
        self.enabled = True
        self.force = np.zeros(3, dtype=np.float64)
        self.zero_torque = np.zeros(3, dtype=np.float64)
        self.generalized = np.zeros(model.nv, dtype=np.float64)
        self.saved_qfrc = np.zeros(model.nv, dtype=np.float64)
        self.start_time = 0.0
        self.start_yaw = 0.0
        self.active_key = None
        self.events = []

    def key_callback(self, keycode):
        # GLFW key codes for letters are uppercase ASCII. Accept lowercase too.
        if keycode in (ord("W"), ord("w")):
            direction = "W"
        elif keycode in (ord("A"), ord("a")):
            direction = "A"
        else:
            return
        with self.lock:
            if self.enabled and self.pending is None and self.remaining == 0:
                self.pending = direction

    def step(self, data):
        """Advance exactly one physics step, applying the current pulse if any."""
        started = None
        with self.lock:
            if self.remaining == 0 and self.pending is not None:
                started = self.pending
                self.pending = None
                self.remaining = self.nsteps
                # Refresh kinematics BEFORE reading yaw: mj_step may leave
                # Cartesian poses at the previous integration state.
                mujoco.mj_kinematics(self.model, data)
                R = data.xmat[self.base_id].reshape(3, 3)
                # Heading is the horizontal projection of base +X.
                # Near a vertical forward axis, use projected base +Y instead.
                if math.hypot(R[0, 0], R[1, 0]) > 1e-8:
                    self.start_yaw = math.atan2(R[1, 0], R[0, 0])
                else:
                    self.start_yaw = math.atan2(-R[0, 1], R[1, 1])
                c, sn = math.cos(self.start_yaw), math.sin(self.start_yaw)
                self.force[:] = (PUSH_FORCE*c, PUSH_FORCE*sn, 0.) if started == "W" else (-PUSH_FORCE*sn, PUSH_FORCE*c, 0.)
                self.active_key = started
                self.start_time = float(data.time)
                self.events.append((self.start_time, started))
            active = self.remaining > 0
        if started is not None:
            axis = "+X_H" if started == "W" else "+Y_H"
            print(f"[PUSH] t={self.start_time:.4f} s | {started}: {axis}, "
                  f"{PUSH_FORCE:g} N, {PUSH_DURATION:g} s | "
                  f"yaw={math.degrees(self.start_yaw):.2f} deg | "
                  f"f_W=({self.force[0]:.3f}, {self.force[1]:.3f}, 0) N")
        if not active:
            mujoco.mj_step(self.model, data)
            return

        # Refresh positional kinematics at current qpos before evaluating the
        # whole-robot CoM and the Jacobian. mj_step will compute full dynamics.
        if started is None:
            mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        point = data.subtree_com[self.base_id].copy()
        self.generalized.fill(0.0)
        mujoco.mj_applyFT(self.model, data, self.force, self.zero_torque,
                          point, self.base_id, self.generalized)
        # Add only our own generalized force for this physics step; preserve
        # unrelated forces and restore even on exception.
        self.saved_qfrc[:] = data.qfrc_applied
        data.qfrc_applied[:] += self.generalized
        try:
            mujoco.mj_step(self.model, data)
        finally:
            data.qfrc_applied[:] = self.saved_qfrc
        with self.lock:
            self.remaining -= 1
            if self.remaining == 0:
                self.force.fill(0.0)
                self.active_key = None

    def active_force(self):
        """Return a snapshot of the currently active force, or (None, None)."""
        with self.lock:
            if self.remaining <= 0:
                return None, None
            return self.force.copy(), self.active_key

    def stop(self):
        """Disable requests and cancel a partial pulse when the run ends."""
        with self.lock:
            self.enabled = False
            self.pending = None
            self.remaining = 0
            self.force.fill(0.0)
            self.active_key = None


def find_mjcf(xml_path: str | None) -> Path:
    if xml_path is not None:
        path = Path(xml_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Khong tim thay MJCF: {path}")
        return path
    for root in (HERE, *HERE.parents):
        path = root / "xmls" / "scene_flat_terrian_v5.xml"
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Khong tim thay xmls/scene_flat_terrian_v5.xml. Hay dung --xml."
    )


def initialize_simulation(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    home_id = next((i for i in range(model.nkey) if model.key(i).name == "home"), None)
    if home_id is None:
        raise ValueError("MJCF phai co keyframe ten 'home'.")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)


# Adaptive velocity ramp: 0.1 m/s in two gait cycles.
RAMP_REF_VELOCITY = 0.1  # m/s
RAMP_REF_CYCLES = 2.0
RAMP_MIN_CYCLES = 0.5


def adaptive_ramp_duration(delta_vx: float, delta_vy: float,
                           period_phase: float) -> float:
    """Ramp duration based on the Euclidean horizontal velocity change."""
    if not all(math.isfinite(v) for v in (delta_vx, delta_vy, period_phase)):
        raise ValueError("Velocity changes and gait period must be finite")
    if period_phase <= 0.0:
        raise ValueError("period_phase must be positive")
    delta_v = math.hypot(delta_vx, delta_vy)
    if delta_v == 0.0:
        return 0.0
    return period_phase * max(
        RAMP_MIN_CYCLES, RAMP_REF_CYCLES * delta_v / RAMP_REF_VELOCITY
    )


def resolve_ramp_durations(args, period_phase: float) -> tuple[float, float]:
    """Resolve automatic ramps; explicit CLI values remain optional overrides."""
    auto_duration = adaptive_ramp_duration(args.vx, args.vy, period_phase)
    ramp_up = auto_duration if args.ramp_up is None else args.ramp_up
    ramp_down = auto_duration if args.ramp_down is None else args.ramp_down
    if not all(math.isfinite(v) and v >= 0.0 for v in (ramp_up, ramp_down)):
        raise ValueError("Ramp durations must be finite and nonnegative")
    if ramp_up + ramp_down > args.duration + 1e-12:
        raise ValueError(
            f"--duration={args.duration:g} s is too short for "
            f"ramp-up={ramp_up:g} s and ramp-down={ramp_down:g} s. "
            "Increase --duration (or explicitly override ramp times)."
        )
    return ramp_up, ramp_down


def smoothstep5(s: float) -> float:
    """Quintic interpolation with zero first and second endpoint derivatives."""
    s = min(1.0, max(0.0, float(s)))
    return s**3 * (10.0 + s * (-15.0 + 6.0 * s))


def velocity_reference(t: float, vx: float, vy: float, duration: float,
                       ramp_up: float, ramp_down: float) -> list[float]:
    """Horizontal velocity command at controller time t_k, in m/s.

    A zero ramp duration disables that edge. The caller validates that
    the ramp durations are nonnegative and their sum does not exceed duration.
    This shapes only the velocity command; it does not stop the gait scheduler.
    """
    up = smoothstep5(t / ramp_up) if ramp_up > 0.0 else 1.0
    down = smoothstep5((duration - t) / ramp_down) if ramp_down > 0.0 else 1.0
    scale = up * down
    return [vx * scale, vy * scale]


def parse_args(mode: CompensationMode, argv: list[str] | None = None):
    if mode not in COMPENSATION_MODES:
        raise ValueError(f"Invalid compensation mode: {mode!r}")
    parser = argparse.ArgumentParser(
        description=f"Open Duck Mini V2 - {CASE_NAMES[mode]}"
    )
    parser.add_argument("--duration", type=float, default=8.0, help="Thoi gian mo phong [s]")
    parser.add_argument("--vx", type=float, default=0.06, help="Van toc X dat [m/s]")
    parser.add_argument("--vy", type=float, default=0.0, help="Van toc Y dat [m/s]")
    parser.add_argument("--ramp-up", type=float, default=None,
                        help="Thoi gian tang toc [s]; mac dinh tu dong; 0 = tat noi suy")
    parser.add_argument("--ramp-down", type=float, default=None,
                        help="Thoi gian giam toc [s]; mac dinh tu dong; 0 = tat noi suy")
    parser.add_argument("--speed", type=float, default=1.0, help="Toc do xem: 1=real time")
    parser.add_argument("--xml", type=str, default=None, help="Duong dan toi MJCF scene")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--follow-camera", dest="follow_camera", action="store_true",
                        help="Camera theo robot theo X/Y (mac dinh)")
    camera.add_argument("--no-follow-camera", dest="follow_camera", action="store_false",
                        help="Giu tam camera co dinh")
    parser.set_defaults(follow_camera=True)
    parser.add_argument("--exit-on-finish", action="store_true", help="Dong viewer ngay khi mo phong xong, sau do ve plot")
    parser.add_argument("--no-gui", action="store_true", help="Khong mo MuJoCo Viewer")
    parser.add_argument("--no-plot", action="store_true", help="Khong ghi va hien thi do thi")
    parser.add_argument("--no-zmp-visual", action="store_true",
                        help="Tat ZMP va support polygon trong viewer")
    parser.add_argument("--opaque-robot", action="store_true",
                        help="Giu robot khong trong suot khi bat ZMP overlay")
    args = parser.parse_args(argv)
    if not all(math.isfinite(x) for x in (args.duration, args.vx, args.vy, args.speed)):
        parser.error("Tat ca gia tri tham so phai huu han")
    if args.duration <= 0 or args.speed <= 0:
        parser.error("--duration va --speed phai > 0")
    for value in (args.ramp_up, args.ramp_down):
        if value is not None and (not math.isfinite(value) or value < 0.0):
            parser.error("--ramp-up va --ramp-down phai huu han va >= 0")
    return args


def run(mode: CompensationMode, argv: list[str] | None = None) -> None:
    """Run one experiment; only compensation_mode differs among entry points."""
    args = parse_args(mode, argv)
    case_name = CASE_NAMES[mode]
    config = WalkConfig(compensation_mode=mode)
    try:
        ramp_up, ramp_down = resolve_ramp_durations(args, config.period_phase)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    xml = find_mjcf(args.xml)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    initialize_simulation(model, data)

    controller = WalkController(model, num_envs=1, config=config, device="cpu")
    controller.reset(data)
    plotter = None if args.no_plot else WalkPlotter(controller, case_name=case_name)
    walk_visualizer = None if args.no_gui else WalkVisualizer(zmp_enabled=not args.no_zmp_visual)
    zmp_visual_enabled = walk_visualizer is not None and walk_visualizer.zmp_enabled
    # No duplicate wrench measurement if full plotting is enabled. With
    # --no-plot, use only the support measurement (no full sample logging).
    support_reader = plotter
    if zmp_visual_enabled and support_reader is None:
        support_reader = WalkPlotter(controller, case_name=case_name)

    act_ids = np.asarray([model.actuator(name).id for name in JOINT_NAMES], dtype=int)
    if len(act_ids) != 10 or len(np.unique(act_ids)) != 10 or np.any(act_ids < 0):
        raise ValueError("Khong tim thay 10 actuator rieng biet")

    physics_dt = float(model.opt.timestep)
    nsub_float = config.dt / physics_dt
    nsub = int(round(nsub_float))
    if nsub < 1 or not math.isclose(nsub_float, nsub, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("dt dieu khien phai la boi so nguyen cua timestep MuJoCo")
    cycles = math.ceil(args.duration / config.dt)
    base_id = controller.estimator.base_id
    foot_site_ids = list(controller.estimator.foot_site_ids)
    print("=" * 65)
    print(f"Open Duck Mini V2 - {case_name}")
    print(f"MJCF: {xml}")
    print(f"vx={args.vx:.3f} m/s, vy={args.vy:.3f} m/s, T={args.duration:.2f} s")
    print(f"Velocity profile: ramp up={ramp_up:g} s "
          f"({'auto' if args.ramp_up is None else 'manual'}), "
          f"ramp down={ramp_down:g} s "
          f"({'auto' if args.ramp_down is None else 'manual'})")
    print(f"control dt={config.dt:.4f} s; physics dt={physics_dt:.4f} s; steps/cmd={nsub}")
    print(f"Compensation mode: {controller.compensation_mode}, gain={config.load_gain:.2f}")
    print("=" * 65)

    push = None if args.no_gui else KeyboardPush(model, base_id, physics_dt)
    viewer_ctx = nullcontext(None)
    if not args.no_gui:
        from mujoco import viewer as mj_viewer
        print(f"Keyboard push: W = +X_H (red), A = +Y_H (blue), "
              f"{PUSH_FORCE:g} N / {PUSH_DURATION:g} s; heading fixed at pulse onset")
        viewer_ctx = mj_viewer.launch_passive(model, data, key_callback=push.key_callback)

    num_valid = num_run = 0
    com_xy_err_squared = 0.0
    min_base_z = math.inf
    max_actuator_torque = max_delta_q_deg = max_reanchor_dx = 0.0
    max_gravity_torque = max_contact_torque = max_load_torque = 0.0
    last_report = -1
    initial_time = float(data.time)

    with viewer_ctx as viewer:
        if viewer is not None:
            with viewer.lock():
                if zmp_visual_enabled and not args.opaque_robot:
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
                viewer.cam.azimuth = 145.0
                viewer.cam.elevation = -20.0
                viewer.cam.distance = 1.0
                viewer.cam.lookat[:] = [0.0, 0.0, 0.17]
                if args.follow_camera:
                    viewer.cam.lookat[:2] = data.xpos[base_id, :2]
            viewer.sync()

        for _ in range(cycles):
            if viewer is not None and not viewer.is_running():
                print("Nguoi dung da dong viewer truoc khi het mo phong.")
                break

            wall_start = time.perf_counter()
            t_cmd = float(data.time) - initial_time
            cmd = velocity_reference(t_cmd, args.vx, args.vy, args.duration,
                                     ramp_up, ramp_down)
            out = controller.step(data, cmd)
            q_target = out.q_cmd[0].detach().cpu().numpy().astype(np.float64)
            if q_target.shape != (10,) or not np.isfinite(q_target).all():
                raise FloatingPointError("q_cmd khong hop le")

            # Hold the same joint-position command throughout the physics substeps.
            data.ctrl[act_ids] = q_target
            for _ in range(nsub):
                if push is None:
                    mujoco.mj_step(model, data)
                else:
                    push.step(data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                raise FloatingPointError("Trang thai MuJoCo khong huu han")

            # The plotter only records in RAM here; no Matplotlib GUI is opened.
            if plotter is not None:
                plotter.record(out, data, cmd)
            if zmp_visual_enabled:
                if plotter is not None:
                    active, polygon, zmp = plotter.latest_support_world()
                else:
                    active, polygon, zmp = support_reader.measure_support_world(data)
                walk_visualizer.update_zmp(float(data.time)-initial_time, active, polygon, zmp,
                                      float(data.geom_xpos[support_reader.floor_geom_id, 2]))

            # Same support-foot anchoring as current WalkPlotter, even with --no-plot.
            # The older runners compared raw world CoM against reanchored plan CoM.
            com_world = np.asarray(data.subtree_com[base_id], dtype=float)
            feet_world = np.asarray(data.site_xpos[foot_site_ids], dtype=float)
            feet_plan = out.feet_des[0].detach().cpu().numpy().astype(float)
            support = out.contact[0].detach().cpu().numpy().astype(float)
            if support.sum() <= 0:
                raise ValueError("Khong co chan ho tro theo Contact Scheduler")
            com_actual = ((feet_plan + com_world - feet_world) * support[:, None]).sum(axis=0) / support.sum()
            com_des = out.com_des[0].detach().cpu().numpy()
            err = com_actual[:2] - com_des[:2]
            com_xy_err_squared += float(np.dot(err, err))
            min_base_z = min(min_base_z, float(data.xpos[base_id, 2]))
            max_actuator_torque = max(max_actuator_torque, float(np.abs(data.qfrc_actuator).max()))
            max_delta_q_deg = max(max_delta_q_deg, float(np.rad2deg(out.delta_q_load[0].abs().max().item())))
            max_reanchor_dx = max(max_reanchor_dx, float(out.reanchor_dx.abs().max().item()))
            max_gravity_torque = max(max_gravity_torque, float(out.tau_gravity.abs().max().item()))
            max_contact_torque = max(max_contact_torque, float(out.tau_contact.abs().max().item()))
            max_load_torque = max(max_load_torque, float(out.tau_load.abs().max().item()))
            num_valid += int(bool(out.valid[0]))
            num_run += 1

            if viewer is not None and viewer.is_running():
                force, key = push.active_force()
                walk_visualizer.update_external_force(com_world, force, key, nominal_force=PUSH_FORCE)
                with viewer.lock():
                    if args.follow_camera:
                        viewer.cam.lookat[:2] = data.xpos[base_id, :2]
                    walk_visualizer.draw(viewer)
                viewer.sync()
                sleep_s = config.dt / args.speed - (time.perf_counter() - wall_start)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            elapsed = float(data.time) - initial_time
            sec = int(elapsed)
            if sec > last_report and sec % 2 == 0:
                last_report = sec
                print(f"t={elapsed:5.2f} s | base z={data.xpos[base_id, 2]:.3f} m | "
                      f"CoM XY err={np.linalg.norm(err):.4f} m | max dQ load={max_delta_q_deg:.3f} deg")

        if push is not None:
            push.stop()
            walk_visualizer.update_external_force()
            if viewer is not None and viewer.is_running():
                with viewer.lock():
                    walk_visualizer.draw(viewer)
                viewer.sync()
            print(f"Keyboard pushes started: {len(push.events)}")

        if num_run:
            print(f"\n--- Summary: {case_name} ---")
            print(f"Simulated: {num_run * config.dt:.2f} s / requested {args.duration:.2f} s")
            print(f"CoM XY RMSE (support-anchored): {math.sqrt(com_xy_err_squared / num_run):.5f} m")
            print(f"Min base z: {min_base_z:.5f} m")
            print(f"Peak |qfrc_actuator|: {max_actuator_torque:.5f} N*m")
            print(f"Peak |tau_gravity| (used): {max_gravity_torque:.5f} N*m")
            print(f"Peak |tau_contact| (used): {max_contact_torque:.5f} N*m")
            print(f"Peak |tau_load| (unscaled): {max_load_torque:.5f} N*m")
            print(f"Max load correction (before clipping): {max_delta_q_deg:.5f} deg")
            print(f"Max |reanchor_x|: {max_reanchor_dx:.5f} m")
            print(f"Valid controller ticks: {num_valid}/{num_run}")

        # Preserve final-pose viewing by default, but do NOT open Matplotlib yet.
        if viewer is not None and viewer.is_running() and not args.exit_on_finish:
            print("\nMo phong da ket thuc. Dong MuJoCo Viewer de xem do thi."
                  if plotter is not None else "\nMo phong da ket thuc. Dong MuJoCo Viewer de thoat.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)

    # The viewer context has exited. Matplotlib now owns its blocking event loop.
    # No plt.pause(), no viewer.sync() while the plots are open.
    if plotter is not None and plotter.n_samples:
        plotter.show(block=True)
