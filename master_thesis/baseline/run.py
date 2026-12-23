# Windows PowerShell: use the verified BAM 1.2.0 overlay if needed:
# $env:PYTHONPATH = "$PWD\.bam12_deps;$env:PYTHONPATH"
#
# Run one gait with MuJoCo viewer:
# python -m master_thesis.baseline.run --gait forward
#
# Run without viewer:
# python -m master_thesis.baseline.run --gait forward --headless
#
# Run all six gaits without viewer:
# python -m master_thesis.baseline.run --gait all --headless
#
# Run without plots:
# python -m master_thesis.baseline.run --gait all --headless --no-plot

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from .config import BaselineConfig
from .controller import BaselineController
from .actuator_interface import ActuatorInterface


ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / 'xmls' / 'scene_flat_terrian_v7.xml'

GAITS = {
    'forward':    (0,  1),
    'backward':   (0, -1),
    'side-left':  (1,  1),
    'side-right': (1, -1),
    'yaw-left':   (2,  1),
    'yaw-right':  (2, -1),
}


def velocity_target(gait, speed):
    axis, sign = GAITS[gait]
    target = np.zeros(3)
    target[axis] = sign*speed
    return target


def make_viewer(model, data, headless):
    if headless:
        return nullcontext(None)

    import mujoco.viewer
    return mujoco.viewer.launch_passive(model, data)


def physics_step(cfg, model, data, actuator):
    # One 50 Hz control interval consists of forty 2 kHz physics steps.
    for _ in range(cfg.physics_substeps):
        actuator.update()
        mujoco.mj_step(model, data)


def sync_viewer(viewer, start, dt):
    if viewer is None:
        return True
    if not viewer.is_running():
        return False

    viewer.sync()
    remaining = dt - (time.perf_counter() - start)
    if remaining > 0:
        time.sleep(remaining)
    return True


def foot_normal_forces(model, data, floor_id, foot_ids):
    """Sum normal forces of floor contacts with the two foot geoms."""
    forces = np.zeros(2)
    wrench = np.zeros(6)

    for k in range(data.ncon):
        contact = data.contact[k]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if floor_id not in (g1, g2):
            continue

        other = g2 if g1 == floor_id else g1
        if other in foot_ids:
            mujoco.mj_contactForce(model, data, k, wrench)
            forces[foot_ids.index(other)] += max(0.0, wrench[0])
    return forces


def measure(model, data, measurement_data, base_id, jac_com,
            nominal_yaw, floor_id, foot_ids):
    # Independent position-stage measurement, without advancing physics
    # or modifying the simulation data used by BAM.
    measurement_data.qpos[:] = data.qpos
    measurement_data.qvel[:] = data.qvel
    mujoco.mj_kinematics(model, measurement_data)
    mujoco.mj_comPos(model, measurement_data)
    mujoco.mj_jacSubtreeCom(model, measurement_data, jac_com, base_id)

    com = measurement_data.subtree_com[base_id].copy()
    v_world = jac_com @ data.qvel
    body_R = measurement_data.xmat[base_id].reshape(3, 3)
    body_omega_world = body_R @ data.qvel[3:6]

    # Express measured horizontal velocity in the nominal heading frame.
    c, s = np.cos(nominal_yaw), np.sin(nominal_yaw)
    v_nominal = np.array([
        c*v_world[0] + s*v_world[1],
        -s*v_world[0] + c*v_world[1],
        body_omega_world[2],
    ])
    tilt = np.degrees(np.arccos(np.clip(body_R[2, 2], -1.0, 1.0)))
    forces = foot_normal_forces(model, data, floor_id, foot_ids)
    return com, v_nominal, tilt, forces


def run_gait(cfg, gait, speed, duration, stop_time, headless):
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)

    controller = BaselineController(cfg, model, num_envs=1)
    actuator = ActuatorInterface(cfg, model, data)

    # Restore the home state after BAM has initialized the model.
    home_id = model.key('home').id
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    actuator.reset()
    mujoco.mj_forward(model, data)

    # Ensure the initial physical configuration matches the home keyframe.
    if not np.allclose(data.qpos, model.key_qpos[home_id],
                       atol=1e-12, rtol=0.0):
        raise RuntimeError('Incorrect initial home configuration')

    if not np.allclose(data.qvel, model.key_qvel[home_id],
                       atol=1e-12, rtol=0.0):
        raise RuntimeError('Incorrect initial home velocity')

    # Separate measurement data keeps diagnostics outside the control loop.
    measurement_data = mujoco.MjData(model)
    jac_com = np.zeros((3, model.nv))
    base_id = controller.kinematics.base_id
    floor_id = model.geom('floor').id
    foot_ids = [model.geom('left_foot_collision').id,
                model.geom('right_foot_collision').id]

    home_target = controller.home_joint_positions()
    command = velocity_target(gait, speed)
    total_ticks = int(round(duration / cfg.control_dt))
    stop_tick = None if stop_time is None else int(round(stop_time / cfg.control_dt))
    standing_time = cfg.stand_ticks * cfg.control_dt

    history = {
        'time': [], 'command': [], 'velocity': [], 'com': [],
        'tilt': [], 'forces': [], 'controller_ms': [],
    }
    reason = 'completed'

    def record(vref, nominal_yaw, elapsed_ms):
        com, velocity, tilt, forces = measure(
            model, data, measurement_data, base_id, jac_com,
            nominal_yaw, floor_id, foot_ids
        )
        history['time'].append(data.time)
        history['command'].append(np.asarray(vref).copy())
        history['velocity'].append(velocity)
        history['com'].append(com)
        history['tilt'].append(tilt)
        history['forces'].append(forces)
        history['controller_ms'].append(elapsed_ms)
        return tilt

    print(f'\nRUN {gait}: speed={speed:g}; stand={standing_time:g}s; duration={duration:g}s')

    with make_viewer(model, data, headless) as viewer:
        # Initial physical settling. The nominal controller stays at home.
        for _ in range(cfg.stand_ticks):
            start = time.perf_counter()
            actuator.set_position_target(home_target)
            physics_step(cfg, model, data, actuator)
            tilt = record(np.zeros(3), 0.0, np.nan)
            if data.qpos[2] < 0.12 or tilt > 50.0:
                reason = 'fell during initial standing'
                break
            if not sync_viewer(viewer, start, cfg.control_dt):
                reason = 'viewer closed'
                break

        if reason == 'completed':
            # Begin the nominal gait; zero command initiates ramp-down and closing step.
            for k in range(total_ticks):
                start = time.perf_counter()
                target = command if stop_tick is None or k < stop_tick else np.zeros(3)

                t0 = time.perf_counter()
                out = controller.step(target[None, :])
                if cfg.device.startswith('cuda'):
                    import torch
                    torch.cuda.synchronize(cfg.device)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                if not bool(out['success'][0]):
                    reason = f'QP-IK failed at tick {k}'
                    break

                # 50 Hz joint-position command, 2000 Hz BAM/physics update.
                actuator.set_position_target(out['joint_pos_ref'])
                physics_step(cfg, model, data, actuator)

                vref = controller.command.current()[0].cpu().numpy()
                yaw = float(controller.planner.yaw[0])
                tilt = record(vref, yaw, elapsed_ms)

                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    reason = 'non-finite simulation state'
                    break
                if data.qpos[2] < 0.12 or tilt > 50.0:
                    reason = f'fell at gait time {k*cfg.control_dt:.2f}s'
                    break
                if not sync_viewer(viewer, start, cfg.control_dt):
                    reason = 'viewer closed'
                    break

    history = {name: np.asarray(values) for name, values in history.items()}
    history['gait'] = gait
    history['reason'] = reason
    history['speed'] = speed
    history['stop_time'] = None if stop_time is None else standing_time + stop_time
    history['standing_time'] = standing_time
    print_summary(history)
    return history


def print_summary(h):
    print('Result:', h['reason'])
    if len(h['time']) == 0:
        return

    axis, sign = GAITS[h['gait']]
    steady = sign*h['command'][:, axis] >= 0.95*h['speed']
    if steady.any():
        actual = sign*h['velocity'][steady, axis]
        ref = sign*h['command'][steady, axis]
        unit = 'rad/s' if axis == 2 else 'm/s'
        print(f'Steady mean velocity: {actual.mean():.5f} {unit}')
        print(f'Steady instantaneous RMSE: {np.sqrt(np.mean((actual-ref)**2)):.5f} {unit}')

    print(f'Max body tilt: {np.max(h["tilt"]):.3f} deg')
    if h['stop_time'] is not None and h['reason'] == 'completed':
        final = h['time'] >= h['time'][-1] - 1.0
        if final.any():
            both = (h['forces'][final] > 1.0).all(axis=1).mean() * 100
            p = h['com'][final, :2]
            drift = np.linalg.norm(p[-1] - p[0]) * 1000
            print(f'Final 1 s both feet loaded: {both:.1f}%')
            print(f'Final 1 s CoM XY drift: {drift:.3f} mm')

    ms = h['controller_ms'][np.isfinite(h['controller_ms'])]
    if len(ms):
        print(f'Controller mean: {ms.mean():.3f} ms; P99: {np.percentile(ms,99):.3f} ms')


def plot_gait(h):
    import matplotlib.pyplot as plt

    t = h['time']
    if len(t) == 0:
        return
    fig, axes = plt.subplots(
        3, 2, figsize=(14, 9), sharex=True,
        num=f'V7 MuJoCo - {h["gait"]}', layout='constrained'
    )

    velocity_axes = (axes[0, 0], axes[0, 1], axes[1, 0])
    labels = ('Vx [mm/s]', 'Vy [mm/s]', 'Yaw rate [rad/s]')
    for i, ax in enumerate(velocity_axes):
        scale = 1000.0 if i < 2 else 1.0
        ax.plot(t, h['command'][:, i]*scale, 'r--', label='Reference')
        ax.plot(t, h['velocity'][:, i]*scale, color='tab:blue', label='Measured')
        ax.set_ylabel(labels[i])
        ax.legend(loc='best')

    axes[1, 1].plot(t, h['tilt'], color='tab:purple')
    axes[1, 1].set_ylabel('Body tilt [deg]')

    axes[2, 0].plot(t, h['forces'][:, 0], label='Left foot')
    axes[2, 0].plot(t, h['forces'][:, 1], label='Right foot')
    axes[2, 0].set_ylabel('Normal force [N]')
    axes[2, 0].legend(loc='best')

    axes[2, 1].plot(t, h['controller_ms'], color='tab:green')
    axes[2, 1].axhline(20.0, color='red', linestyle='--', label='20 ms budget')
    axes[2, 1].set_ylabel('Controller time [ms]')
    axes[2, 1].legend(loc='best')

    for ax in axes.flat:
        if h['stop_time'] is not None:
            ax.axvline(h['stop_time'], color='black', linestyle=':', alpha=0.6)
        ax.grid(True, alpha=0.3)
    axes[2, 0].set_xlabel('Simulation time [s]')
    axes[2, 1].set_xlabel('Simulation time [s]')
    fig.suptitle(f'V7 walking: {h["gait"]} ({h["reason"]})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gait', choices=['all', *GAITS], default='forward')
    parser.add_argument('--speed', type=float, default=None)
    parser.add_argument('--duration', type=float, default=8.0)
    parser.add_argument('--stop-time', type=float, default=4.12)
    parser.add_argument('--no-stop', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    cfg = BaselineConfig()
    if args.duration <= 0 or (args.speed is not None and args.speed <= 0):
        parser.error('Duration and speed must be positive')
    if not args.no_stop and not 0 <= args.stop_time < args.duration:
        parser.error('Stop time must be within the gait duration')
    if args.gait == 'all' and args.speed is not None:
        parser.error('Custom speed requires a single gait')

    gaits = list(GAITS) if args.gait == 'all' else [args.gait]
    histories = []
    for gait in gaits:
        axis, _ = GAITS[gait]
        speed = args.speed if args.speed is not None else (0.6 if axis == 2 else 0.04)
        histories.append(run_gait(
            cfg, gait, speed, args.duration,
            None if args.no_stop else args.stop_time,
            args.headless or args.gait == 'all'
        ))

    if not args.no_plot:
        import matplotlib.pyplot as plt
        for h in histories:
            plot_gait(h)
        plt.show()


if __name__ == '__main__':
    main()
