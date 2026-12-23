# Run actuator tests and display the simulated joint response:
# python -m master_thesis.baseline.tests.test_actuator_interface
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_actuator_interface --no-plot

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..config import BaselineConfig
from ..actuator_interface import ActuatorInterface


ROOT = Path(__file__).resolve().parents[3]
XML = ROOT / 'xmls' / 'scene_flat_terrian_v7.xml'


def make_actuator(cfg):
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    actuator = ActuatorInterface(cfg, model, data)
    actuator.reset()
    return model, data, actuator


def check(actual, expected, atol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0.0)


def test_delay_and_reset(cfg):
    model, data, a = make_actuator(cfg)
    home = data.qpos[a.qpos_ids].copy()
    target = home + np.linspace(0.002, 0.011, a.num_joints)

    # Accept the same Torch format produced by QP-IK.
    a.set_position_target(torch.tensor(target[None], dtype=cfg.dtype))
    check(a.q_target, target)

    # With 5 ms delay and 0.5 ms physics dt, the first ten updates
    # must still use the previous target.
    for _ in range(a.delay_steps):
        a.update()
        check(a.q_target_delayed, home)
        data.time += cfg.physics_dt

    # At the next update, the target reaches the BAM controllers.
    a.update()
    check(a.q_target_delayed, target)
    check(a.delay_steps * cfg.physics_dt, cfg.actuator_command_delay)

    # Reset flushes all previous commands from the delay buffer.
    a.reset()
    check(a.q_target, home)
    check(a.q_target_delayed, home)
    check(data.ctrl[a.act_ids], np.zeros(a.num_joints))
    assert len(a.delay_buffer) == a.delay_steps + 1
    for queued in a.delay_buffer:
        check(queued, home)

    print(f'PASS: exact {a.delay_steps}-substep command delay and buffer reset')


def test_gains_and_torque_limit(cfg):
    model, data, a = make_actuator(cfg)

    assert len(a.group_indices['main']) == 8
    assert len(a.group_indices['ankle']) == 2
    check(a.bam_models['main'].actuator.kp, cfg.bam_kp_main)
    check(a.bam_models['ankle'].actuator.kp, cfg.bam_kp_ankle)

    main = a.equivalent_kp[a.group_indices['main']]
    ankle = a.equivalent_kp[a.group_indices['ankle']]
    check(main / ankle[0], np.full(8, cfg.bam_kp_main / cfg.bam_kp_ankle))

    check(model.actuator_forcerange[a.act_ids, 0], -a.torque_limit, atol=1e-6)
    check(model.actuator_forcerange[a.act_ids, 1], +a.torque_limit, atol=1e-6)

    # Saturation test at zero joint speed, without advancing the robot pose.
    home = data.qpos[a.qpos_ids].copy()
    ranges = model.jnt_range[a.joint_ids]
    direction = np.where(np.arange(a.num_joints) % 2 == 0, 1.0, -1.0)
    target = np.clip(home + 0.4*direction, ranges[:, 0], ranges[:, 1])
    a.set_position_target(target)

    # Allow the internal firmware target to reach the requested position.
    # BAM uses elapsed simulation time to update the rate-limited target.
    settle_steps = int(round(0.15 / cfg.physics_dt))
    peak_torque = 0.0

    for _ in range(a.delay_steps + settle_steps + 1):
        # Advance time only; keep qpos and qvel fixed in this isolated test.
        data.time += cfg.physics_dt
        a.update()
        command_torque = data.ctrl[a.act_ids].copy()
        assert np.isfinite(command_torque).all()
        peak_torque = max(peak_torque, np.max(np.abs(command_torque)))
        assert np.max(np.abs(command_torque)) <= a.torque_limit + 1e-6

    assert peak_torque >= 0.9*a.torque_limit, (
        f'Actual peak torque: {peak_torque:.9f} Nm; '
        f'expected saturation near {a.torque_limit:.9f} Nm'
    )

    # Confirm that the physical state remained fixed throughout this test.
    check(data.qpos[a.qpos_ids], home)
    check(data.qvel[a.dof_ids], np.zeros(a.num_joints))

    print('PASS: firmware gain groups and motor torque saturation')
    print(f'  Main equivalent Kp : {main[0]:.9f} Nm/rad')
    print(f'  Ankle equivalent Kp: {ankle[0]:.9f} Nm/rad')
    print(f'  Torque limit        : {a.torque_limit:.9f} Nm')
    print(f'  Peak command torque : {peak_torque:.9f} Nm')


def test_physics_substeps(cfg):
    model, data, a = make_actuator(cfg)
    home = data.qpos[a.qpos_ids].copy()
    a.set_position_target(home)
    start = data.time

    for _ in range(cfg.physics_substeps):
        a.update()
        mujoco.mj_step(model, data)

    check(data.time - start, cfg.control_dt)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()
    print(f'PASS: {cfg.physics_substeps} physics steps = {cfg.control_dt*1000:.1f} ms')


def simulate_joint_response(cfg):
    model, data, a = make_actuator(cfg)
    home = data.qpos[a.qpos_ids].copy()

    # Apply a small symmetric hip-pitch step after initial standing.
    left = a.joint_names.index('L_hip_pitch')
    right = a.joint_names.index('R_hip_pitch')
    selected = [left, right]
    target_step = home.copy()
    target_step[left] += 0.015
    target_step[right] -= 0.015

    start_tick = cfg.stand_ticks
    return_tick = start_tick + 20
    total_ticks = return_tick + 20

    time_hist = []
    target_hist = []
    delayed_hist = []
    actual_hist = []
    torque_hist = []

    for k in range(total_ticks):
        # Command at the 50 Hz control rate.
        target = target_step if start_tick <= k < return_tick else home
        a.set_position_target(target)

        for _ in range(cfg.physics_substeps):
            a.update()
            mujoco.mj_step(model, data)
            measured = a.joint_state()

            time_hist.append(data.time)
            target_hist.append(a.q_target[selected].copy())
            delayed_hist.append(a.q_target_delayed[selected].copy())
            actual_hist.append(measured['position'][selected])
            torque_hist.append(measured['torque'][selected])

    history = {
        'time': np.asarray(time_hist),
        'target': np.asarray(target_hist),
        'delayed': np.asarray(delayed_hist),
        'actual': np.asarray(actual_hist),
        'torque': np.asarray(torque_hist),
        'names': [a.joint_names[j] for j in selected],
        'torque_limit': a.torque_limit,
    }

    for name in ('target', 'delayed', 'actual', 'torque'):
        assert np.isfinite(history[name]).all()

    assert np.max(np.abs(history['torque'])) <= a.torque_limit + 1e-6
    print('PASS: finite native MuJoCo/BAM joint response')
    return history


def plot_response(history):
    import matplotlib.pyplot as plt

    t = history['time']
    target = np.rad2deg(history['target'])
    delayed = np.rad2deg(history['delayed'])
    actual = np.rad2deg(history['actual'])
    limit = history['torque_limit']

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 7), sharex=True,
        num='BAM actuator response', layout='constrained'
    )

    for i, name in enumerate(history['names']):
        ax = axes[0, i]
        ax.plot(t, target[:, i], 'k--', label='Position target')
        ax.plot(t, delayed[:, i], color='tab:orange', label='Delayed target')
        ax.plot(t, actual[:, i], color='tab:blue', label='Actual position')
        ax.set_ylabel('Position [deg]')
        ax.set_title(name)
        ax.legend(loc='best')

        ax = axes[1, i]
        ax.plot(t, history['torque'][:, i], color='tab:red', label='Actual motor torque')
        ax.axhline(limit, color='black', linestyle=':', label='Torque limit')
        ax.axhline(-limit, color='black', linestyle=':')
        ax.set_ylabel('Torque [Nm]')
        ax.set_xlabel('Time [s]')
        ax.legend(loc='best')

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    fig.suptitle('BAM M5 actuator interface: small joint-position step')
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    cfg = BaselineConfig()
    test_delay_and_reset(cfg)
    test_gains_and_torque_limit(cfg)
    test_physics_substeps(cfg)
    history = simulate_joint_response(cfg)
    print('ALL ACTUATOR INTERFACE TESTS PASSED')

    if not args.no_plot:
        plot_response(history)


if __name__ == '__main__':
    main()