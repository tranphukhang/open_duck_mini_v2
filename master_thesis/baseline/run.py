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

import mujoco
import numpy as np

from .config import BaselineConfig, DEFAULT_SCENE_XML
from .controller import BaselineController
from .actuator_interface import ActuatorInterface


XML = DEFAULT_SCENE_XML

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


def body_roll_pitch(rotation):
    """Extract ZYX roll and pitch from a body rotation matrix."""
    return np.array([
        np.arctan2(rotation[2, 1], rotation[2, 2]),
        np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)),
    ])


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

    # Separate measurement data avoids modifying physics state.
    measurement_data = mujoco.MjData(model)
    jac_com = np.zeros((3, model.nv))
    base_id = controller.kinematics.base_id

    # The V8 IMU site is aligned with base_link.
    gyro_id = model.sensor('imu_ang_vel').id
    if int(model.sensor_dim[gyro_id]) != 3:
        raise RuntimeError('Expected a three-axis gyro')
    gyro_adr = int(model.sensor_adr[gyro_id])

    # Ideal attitude measurement from MuJoCo, with native IMU gyro.
    # Initialize after mj_forward, including the case stand_ticks = 0.
    measured_rp = body_roll_pitch(data.xmat[base_id].reshape(3, 3))
    measured_gyro = data.sensordata[gyro_adr:gyro_adr+3].copy()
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
        'roll_pitch': [], 'roll_pitch_ref': [], 'angular_velocity': [],
    }
    reason = 'completed'

    def record(vref, nominal_yaw, elapsed_ms, roll_pitch_ref=None):
        nonlocal measured_rp, measured_gyro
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

        # Measurements at the end of this tick are used at the start
        # of the next control tick; no additional 50 Hz sample delay.
        measured_rp = body_roll_pitch(
            measurement_data.xmat[base_id].reshape(3, 3)
        )
        measured_gyro = data.sensordata[gyro_adr:gyro_adr+3].copy()
        history['roll_pitch'].append(measured_rp.copy())
        history['angular_velocity'].append(measured_gyro.copy())
        history['roll_pitch_ref'].append(
            np.zeros(2) if roll_pitch_ref is None
            else np.asarray(roll_pitch_ref).copy()
        )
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
                out = controller.step(
                    target[None, :],
                    roll_pitch=measured_rp[None, :],
                    angular_velocity=measured_gyro[None, :]
                )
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
                yaw = float(controller.world_yaw()[0])
                rp_ref = out['roll_pitch_ref'][0].cpu().numpy()
                tilt = record(vref, yaw, elapsed_ms, rp_ref)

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
    rp_norm = np.linalg.norm(h['roll_pitch_ref'], axis=1)
    print(f'Max attitude reference norm: {np.degrees(rp_norm.max()):.3f} deg')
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
        num=f'V8 MuJoCo - {h["gait"]}', layout='constrained'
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
    fig.suptitle(f'V8 walking: {h["gait"]} ({h["reason"]})')

    # Attitude feedback and the resulting PD reference.
    fig_attitude, axes_attitude = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True,
        num=f'V8 attitude - {h["gait"]}', layout='constrained'
    )
    for i, ax in enumerate(axes_attitude):
        ax.plot(t, np.degrees(h['roll_pitch'][:, i]),
                color='tab:blue', label='Measured')
        ax.plot(t, np.degrees(h['roll_pitch_ref'][:, i]),
                'r--', label='PD reference')
        ax.axhline(0.0, color='gray', linewidth=0.8)
        if h['stop_time'] is not None:
            ax.axvline(h['stop_time'], color='black', linestyle=':', alpha=0.6)
        ax.set_ylabel(('Roll [deg]', 'Pitch [deg]')[i])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
    axes_attitude[-1].set_xlabel('Simulation time [s]')
    fig_attitude.suptitle(f'V8 attitude feedback: {h["gait"]}')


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
