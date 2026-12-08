"""Standalone ONNX adaptive walking on MuJoCo CPU (no MJLab).

Reuse the model-based BAM interface, velocity ramp, keyboard push, visualizer
and plotter. No modifications to the existing model_based package.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .policy import OnnxPolicy, DEFAULT_POLICY_DIR
from .adaptive_controller import AdaptiveController
from ..model_based.walk_controller import JOINT_NAMES
from ..model_based.actuator_interface import ActuatorInterface
from ..model_based.run_common import (
    find_mjcf, initialize_simulation, resolve_ramp_durations,
    velocity_reference, KeyboardPush, PUSH_FORCE, PUSH_DURATION,
)
from ..model_based.walk_plotter import WalkPlotter
from ..model_based.walk_visualizer import WalkVisualizer

CASE_NAME = 'V6 - BAM M5 + ONNX Adaptive CP/Swing'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy-dir', type=Path, default=DEFAULT_POLICY_DIR)
    p.add_argument('--xml', type=str, default=None)
    p.add_argument('--vx', type=float, default=0.1)
    p.add_argument('--duration', type=float, default=15.0)
    p.add_argument('--ramp-up', type=float, default=None)
    p.add_argument('--ramp-down', type=float, default=0.0,
                   help='Default 0: hold command until end, as in training.')
    p.add_argument('--speed', type=float, default=1.0)
    p.add_argument('--no-gui', '--headless', dest='no_gui', action='store_true')
    p.add_argument('--no-plot', action='store_true')
    p.add_argument('--no-zmp-visual', action='store_true')
    p.add_argument('--opaque-robot', action='store_true')
    p.add_argument('--no-follow-camera', dest='follow_camera', action='store_false')
    p.add_argument('--exit-on-finish', action='store_true')
    p.set_defaults(follow_camera=True, vy=0.0)
    a = p.parse_args(argv)
    if not all(math.isfinite(x) for x in (a.vx,a.duration,a.speed)) or a.duration <= 0 or a.speed <= 0:
        p.error('vx must be finite; duration and speed must be positive and finite.')
    return a


def plot_results(plotter, times, requested, applied, nominal, lower, upper):
    import matplotlib.pyplot as plt
    figures = plotter.make_figures()
    # The original CP figure labels K as fixed. Correct its two titles for
    # adaptive runs; its plotted correction is already the executed output.
    for fig in figures:
        for ax in fig.axes:
            title = ax.get_title()
            if title.startswith(('CP X | K=', 'CP Y | K=')):
                prefix, rest = title.split(' | K=', 1)
                if ', dz=' in rest:
                    ax.set_title(prefix + ' | K adaptive, dz=' + rest.split(', dz=', 1)[1])
    t = np.asarray(times)
    req, app = np.asarray(requested), np.asarray(applied)
    fig, axes = plt.subplots(3,1,sharex=True,figsize=(11,8))
    fig.suptitle(CASE_NAME + ' | Adaptive parameters', fontweight='bold')
    for i, (label, unit, scale) in enumerate((('CP gain X','Gain',1),('CP gain Y','Gain',1),('Swing height','mm',1000))):
        ax = axes[i]
        ax.plot(t, scale*req[:,i], '--', label='Requested', linewidth=1.3)
        ax.step(t, scale*app[:,i], where='post', label='Applied', linewidth=1.5)
        ax.axhline(scale*nominal[i], color='0.4', linestyle=':', label='Nominal')
        ax.axhline(scale*lower[i], color='0.6', linestyle='--', linewidth=0.7)
        ax.axhline(scale*upper[i], color='0.6', linestyle='--', linewidth=0.7)
        ax.set_ylabel(unit)
        ax.set_title(label)
        ax.grid(True, alpha=.25)
        ax.legend(loc='best')
    axes[-1].set_xlabel('Controller time t_k (s)')
    fig.tight_layout(rect=(0,0,1,.95))
    plt.show(block=True)


def run(argv=None):
    args = parse_args(argv)
    policy = OnnxPolicy(args.policy_dir)
    lo,hi = policy.metadata['control']['vx_range_m_s']
    if not lo <= args.vx <= hi:
        raise SystemExit(f'vx must be in [{lo}, {hi}] m/s.')
    xml = find_mjcf(args.xml)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    actuator = ActuatorInterface(model, data, JOINT_NAMES)
    initialize_simulation(model, data)
    actuator.reset()
    adaptive = AdaptiveController(model, policy)
    adaptive.reset(data)
    controller = adaptive.controller
    dt, physics_dt, nsub = adaptive.dt, adaptive.physics_dt, adaptive.nsub
    try:
        ramp_up,ramp_down = resolve_ramp_durations(args, adaptive.config.period_phase)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    cycles = math.ceil(args.duration/dt)
    base_id = controller.estimator.base_id
    plotter = None if args.no_plot else WalkPlotter(controller, case_name=CASE_NAME)
    visual = None if args.no_gui else WalkVisualizer(zmp_enabled=not args.no_zmp_visual)
    zmp_enabled = visual is not None and visual.zmp_enabled
    support_reader = plotter
    if zmp_enabled and support_reader is None:
        support_reader = WalkPlotter(controller, case_name=CASE_NAME)
    push = None if args.no_gui else KeyboardPush(model, base_id, physics_dt)
    viewer_ctx = nullcontext(None)
    if push is not None:
        from mujoco import viewer as mj_viewer
        viewer_ctx = mj_viewer.launch_passive(model, data, key_callback=push.key_callback)
    print(f'{CASE_NAME}\nPolicy: {policy.model_path}\nMJCF: {xml}')
    print(f'vx={args.vx:g} m/s | duration={args.duration:g} s | ramp up/down={ramp_up:g}/{ramp_down:g} s')
    print(f'Control dt={dt:g} s | physics dt={physics_dt:g} s | substeps={nsub}')
    actuator.print_info()
    if push is not None:
        print(f'Keyboard pushes W: +X heading; A: +Y heading; {PUSH_FORCE:g} N for {PUSH_DURATION:g} s.')
    times, requested, applied = [], [], []
    latches = 0
    min_z, max_tilt, peak_torque = math.inf, 0., 0.
    vel_sq = 0.
    last_report = -1
    stopped = 'completed'
    t0 = float(data.time)
    with viewer_ctx as viewer:
        try:
            if viewer is not None:
                with viewer.lock():
                    if zmp_enabled and not args.opaque_robot:
                        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
                    viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 145., -20., 1.
                    viewer.cam.lookat[:] = [0.,0.,.17]
                    if args.follow_camera:
                        viewer.cam.lookat[:2] = data.xpos[base_id,:2]
                viewer.sync()
            for _ in range(cycles):
                if viewer is not None and not viewer.is_running():
                    stopped = 'viewer closed'
                    break
                start = time.perf_counter()
                t = float(data.time)-t0
                cmd = velocity_reference(t,args.vx,0.,args.duration,ramp_up,ramp_down)
                out = adaptive.step(data,cmd[0])
                req = adaptive.last_requested_parameters[0].copy()
                app = np.r_[out.cp_gain[0].detach().cpu().numpy(),out.swing_height[0].item()]
                actuator.set_position_target(out.q_cmd[0].detach().cpu().numpy())
                physics_start = float(data.time)
                for _ in range(nsub):
                    actuator.update()
                    if push is None:
                        mujoco.mj_step(model,data)
                    else:
                        push.step(data)
                if not math.isclose(float(data.time)-physics_start,dt,abs_tol=1e-8,rel_tol=0):
                    raise RuntimeError('Unexpected MuJoCo time increment.')
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise FloatingPointError('Non-finite physics state.')
                mujoco.mj_forward(model,data)
                mujoco.mj_subtreeVel(model,data)
                elapsed = float(data.time)-t0
                com_vel = np.array(data.subtree_linvel[base_id,:2],copy=True)
                err = com_vel-np.asarray(cmd)
                vel_sq += float(err@err)
                times.append(t); requested.append(req); applied.append(app)
                latches += int(bool(out.swing_started[0]))
                min_z = min(min_z,float(data.xpos[base_id,2]))
                tilt = math.degrees(math.acos(float(np.clip(data.xmat[base_id].reshape(3,3)[2,2],-1,1))))
                max_tilt = max(max_tilt,tilt)
                peak_torque = max(peak_torque,float(np.abs(data.qfrc_actuator).max()))
                if plotter is not None:
                    plotter.record(out,data,cmd)
                if zmp_enabled:
                    active, polygon, zmp = (plotter.latest_support_world() if plotter is not None else support_reader.measure_support_world(data))
                    visual.update_zmp(elapsed,active,polygon,zmp,float(data.geom_xpos[support_reader.floor_geom_id,2]))
                if viewer is not None and viewer.is_running():
                    force,key = push.active_force()
                    visual.update_external_force(data.subtree_com[base_id],force,key,nominal_force=PUSH_FORCE)
                    with viewer.lock():
                        if args.follow_camera:
                            viewer.cam.lookat[:2] = data.xpos[base_id,:2]
                        visual.draw(viewer)
                    viewer.sync()
                    sleep_s = dt/args.speed-(time.perf_counter()-start)
                    if sleep_s>0:
                        time.sleep(sleep_s)
                sec = int(elapsed+1e-9)
                if sec>last_report and sec%2==0:
                    last_report = sec
                    print(f't={elapsed:5.2f} s | vx_ref={cmd[0]:+.3f} | vx_CoM={com_vel[0]:+.3f} m/s | Kx={app[0]:.3f} Ky={app[1]:.3f} | h={1000*app[2]:.2f} mm | tilt={tilt:.1f} deg')
                if tilt>60.:
                    stopped = f'fall detected at {elapsed:.3f} s (tilt={tilt:.1f} deg)'
                    break
        except KeyboardInterrupt:
            stopped = 'interrupted'
        finally:
            if push is not None:
                push.stop()
                visual.update_external_force()
                if viewer is not None and viewer.is_running():
                    with viewer.lock():
                        visual.draw(viewer)
                    viewer.sync()
                print(f'Keyboard pushes started: {len(push.events)}')
        print(f'\nStatus: {stopped}')
        if times:
            print(f'Completed {len(times)}/{cycles} ticks | simulated {len(times)*dt:.2f} s')
            print(f'CoM XY velocity RMSE: {math.sqrt(vel_sq/len(times)):.6f} m/s')
            print(f'Min base z={min_z:.4f} m | max tilt={max_tilt:.2f} deg | peak sampled torque={peak_torque:.4f} Nm')
            print(f'SSP height latches: {latches}')
            for name, values in (('Requested',requested),('Applied',applied)):
                a=np.asarray(values)
                print(f'{name} min={a.min(0)}; max={a.max(0)} (Kx, Ky, h in m)')
        if viewer is not None and viewer.is_running() and not args.exit_on_finish:
            print('Close MuJoCo viewer to see plots / exit.')
            while viewer.is_running():
                viewer.sync()
                time.sleep(.05)
    if plotter is not None and plotter.n_samples:
        plot_results(plotter,times,requested,applied,adaptive.mapper.nominal,adaptive.mapper.lower,adaptive.mapper.upper)
    if stopped.startswith('fall detected'):
        raise SystemExit(1)


if __name__ == '__main__':
    run()
