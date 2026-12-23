# Run tests and display all six gaits:
# python -m master_thesis.baseline.tests.test_swing_trajectory
#
# Display only one gait:
# python -m master_thesis.baseline.tests.test_swing_trajectory --gait yaw-left
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_swing_trajectory --no-plot

import argparse
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.footstep_planner import FootstepPlanner
from ..planner.swing_trajectory import SwingTrajectory


HOME = [[0.0, 0.065, 0.0], [0.0, -0.065, 0.0]]
GAITS = (
    'forward', 'backward', 'side-left',
    'side-right', 'yaw-left', 'yaw-right'
)


def tensor(cfg, values):
    return torch.tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected):
    torch.testing.assert_close(
        actual, expected, atol=1e-10, rtol=1e-10
    )


def gait_targets(cfg):
    return tensor(cfg, [
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ])


def smooth(s):
    return s * s * (3.0 - 2.0 * s)


def analytical_sample(start, end, yaw0, yaw1, height, s):
    # Independent analytical reference at normalized SSP time s.
    s = max(0.0, min(1.0, s))
    a = smooth(s)
    p = (1.0 - a) * start + a * end
    yaw = (1.0 - a) * yaw0 + a * yaw1

    peak = torch.maximum(start[2], end[2]) + height
    if s <= 0.5:
        p[2] = start[2] + smooth(2.0 * s) * (peak - start[2])
    else:
        p[2] = end[2] + smooth(2.0 - 2.0 * s) * (peak - end[2])
    return p, yaw


def test_six_gaits(cfg, variable_timing=False):
    N = 6
    S = cfg.default_step_ticks
    D = cfg.default_dsp_ticks
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)

    durations = torch.tensor(
        [9, 10, 11, 9, 10, 11] if variable_timing else [S] * N,
        device=cfg.device
    )
    H = int(durations.max().item())

    cmd = VelocityCommand(cfg, N)
    scheduler = ContactScheduler(cfg, N)
    footstep = FootstepPlanner(cfg, HOME, N)
    swing = SwingTrajectory(cfg, HOME, N)

    center = footstep.home_center_xy.clone()
    yaw = tensor(cfg, [0.0] * N)

    # Independent reference bookkeeping.
    committed_p = tensor(cfg, HOME).repeat(N, 1, 1)
    committed_yaw = tensor(cfg, [[0.0, 0.0]] * N)
    start_p = committed_p[:, 0].clone()
    end_p = start_p.clone()
    start_yaw = committed_yaw[:, 0].clone()
    end_yaw = start_yaw.clone()
    height = torch.zeros_like(start_yaw)
    previous_swing = [-1] * N
    previous_next = None

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 4 * S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4 * H + 1

    pos_history = []
    yaw_history = []
    completed = [0] * N
    closing_seen = [False] * N

    for k in range(total_ticks):
        active_command = start_tick <= k < stop_tick
        cmd.set_target(targets if active_command else zero)
        requested, stopped = cmd.stop_signals()

        scheduler.update(cmd.target, requested, stopped, durations)
        phase = scheduler.current()
        v = cmd.preview(H)
        land = footstep.update(center, yaw, v, phase)
        current = swing.update(phase, land)
        next_sample = swing.sample(phase, offset_ticks=1)

        # The previous k+1 sample must match the current k sample.
        if previous_next is not None:
            check(current['feet_pos'], previous_next['feet_pos'])
            check(current['feet_yaw'], previous_next['feet_yaw'])
        previous_next = next_sample

        for i in range(N):
            if phase['step_finished'][i]:
                j = previous_swing[i]
                assert j in (0, 1)
                committed_p[i, j] = end_p[i]
                committed_yaw[i, j] = end_yaw[i]
                completed[i] += 1

            is_stand = int(phase['mode'][i]) == ContactScheduler.STAND
            if is_stand:
                check(current['feet_pos'][i], committed_p[i])
                check(current['feet_yaw'][i], committed_yaw[i])
                check(next_sample['feet_pos'][i], committed_p[i])
                assert bool(phase['contact'][i].all())
                continue

            j = int(phase['swing'][i])
            tick = int(phase['local_tick'][i])
            step_ticks = int(phase['step_ticks'][i])
            assert step_ticks == int(durations[i])

            if tick == 0:
                previous_swing[i] = j
                start_p[i] = committed_p[i, j]
                start_yaw[i] = committed_yaw[i, j]
                end_p[i] = land['p_land_ref'][i]
                end_yaw[i] = land['yaw_land_ref'][i]
                height[i] = (
                    cfg.first_swing_height
                    if int(phase['step_index'][i]) == 0
                    else cfg.swing_height
                )
            closing_seen[i] |= bool(phase['closing_step'][i])
            check(current['swing_height'][i], height[i])

            # Check position and yaw at k and k+1.
            for offset, output in ((0, current), (1, next_sample)):
                u = (tick + offset - D) / (step_ticks - D)
                expected_p, expected_yaw = analytical_sample(
                    start_p[i], end_p[i], start_yaw[i],
                    end_yaw[i], height[i], u
                )
                check(output['feet_pos'][i, j], expected_p)
                check(output['feet_yaw'][i, j], expected_yaw)

                # The stance foot must remain fixed.
                check(output['feet_pos'][i, 1 - j], committed_p[i, 1 - j])
                check(output['feet_yaw'][i, 1 - j], committed_yaw[i, 1 - j])

        pos_history.append(current['feet_pos'].cpu().clone())
        yaw_history.append(current['feet_yaw'].cpu().clone())

        # Advance the nominal body pose and time by one tick.
        center, yaw = footstep.integrate_command(
            center, yaw, v[:, :2],
            torch.ones(N, dtype=torch.long, device=cfg.device)
        )
        scheduler.advance()
        cmd.advance()

    assert all(n >= 4 for n in completed)
    assert all(closing_seen)
    assert bool((scheduler.current()['mode'] == ContactScheduler.STAND).all())

    label = '9/10/11 ticks' if variable_timing else '10 ticks'
    print(f'PASS: six gaits, XYZ/yaw, clearance, transition and stop ({label})')

    return (
        torch.stack(pos_history),
        torch.stack(yaw_history),
        stop_tick
    )


def test_height_correction(cfg):
    scheduler = ContactScheduler(cfg)
    footstep = FootstepPlanner(cfg, HOME)
    swing = SwingTrajectory(cfg, HOME)
    S = cfg.default_step_ticks
    target = tensor(cfg, [[0.04, 0.0, 0.0]])
    v = target[:, None, :].expand(-1, S + 1, -1).clone()

    scheduler.update(target, [False], [False])
    phase = scheduler.current()
    land = footstep.update([[0.0, 0.0]], [0.0], v, phase)

    out = swing.update(phase, land, height_correction=[0.003])
    expected = tensor(cfg, [cfg.first_swing_height + 0.003])
    check(out['swing_height'], expected)

    # A change after the start of the step must not be applied.
    for _ in range(S - 1):
        scheduler.advance()
        phase = scheduler.current()
        out = swing.update(phase, land, height_correction=[0.010])
        check(out['swing_height'], expected)

    scheduler.advance()
    scheduler.update([[0.0, 0.0, 0.0]], [True], [True])
    phase = scheduler.current()
    assert bool(phase['closing_step'][0])
    land = footstep.update(
        [[0.04 * cfg.default_step_time, 0.0]], [0.0],
        torch.zeros_like(v), phase
    )
    out = swing.update(phase, land, height_correction=[0.010])
    check(out['swing_height'], tensor(cfg, [cfg.swing_height]))
    print('PASS: swing-height correction, latch and closing step')


def test_partial_reset(cfg):
    scheduler = ContactScheduler(cfg, 2)
    footstep = FootstepPlanner(cfg, HOME, 2)
    swing = SwingTrajectory(cfg, HOME, 2)
    target = gait_targets(cfg)[:2]
    v = target[:, None, :].expand(-1, cfg.default_step_ticks + 1, -1)

    scheduler.update(target, [False, False], [False, False])
    phase = scheduler.current()
    land = footstep.update([[0, 0], [0, 0]], [0, 0], v, phase)
    swing.update(phase, land)
    for _ in range(cfg.default_dsp_ticks + 2):
        scheduler.advance()

    before = swing.sample(scheduler.current())
    scheduler.reset(env_ids=[0])
    footstep.reset(env_ids=[0])
    swing.reset(env_ids=[0])
    after = swing.sample(scheduler.current())

    check(after['feet_pos'][0], tensor(cfg, HOME))
    check(after['feet_yaw'][0], tensor(cfg, [0.0, 0.0]))
    for name in before:
        check(after[name][1], before[name][1])
    print('PASS: partial reset')


def plot_gait(cfg, history, gait):
    import numpy as np
    import matplotlib.pyplot as plt

    positions, headings, stop_tick = history
    i = GAITS.index(gait)
    xyz = positions[:, i].numpy() * 1000.0
    yaw = np.rad2deg(headings[:, i].numpy())
    time = np.arange(len(xyz)) * cfg.control_dt
    colors = ['tab:blue', 'tab:orange']
    names = ['Left foot', 'Right foot']

    # Separate time-domain plots and the horizontal XY trajectory.
    fig = plt.figure(
        num=f'Swing trajectory - {gait}',
        figsize=(15, 9), layout='constrained'
    )
    gs = fig.add_gridspec(4, 2, width_ratios=[1.4, 1.0])

    axes = [fig.add_subplot(gs[0, 0])]
    for row in range(1, 4):
        axes.append(fig.add_subplot(gs[row, 0], sharex=axes[0]))

    signals = [xyz[:, :, 0], xyz[:, :, 1], xyz[:, :, 2], yaw]
    labels = ['X [mm]', 'Y [mm]', 'Z [mm]', 'Yaw [deg]']

    for ax, signal, label in zip(axes, signals, labels):
        for j in range(2):
            ax.plot(time, signal[:, j], color=colors[j], label=names[j])

        ax.axvline(
            stop_tick * cfg.control_dt,
            color='black', linestyle='--', alpha=0.6,
            label='Stop command'
        )
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[0].legend(loc='upper right', ncol=3, fontsize=9)
    axes[-1].set_xlabel('Time [s]')

    # Horizontal foot trajectories, without a time axis.
    ax_xy = fig.add_subplot(gs[:, 1])

    for j in range(2):
        x = xyz[:, j, 0]
        y = xyz[:, j, 1]

        ax_xy.plot(x, y, color=colors[j], linewidth=2, label=names[j])

        # Starting position (hollow circle).
        ax_xy.scatter(x[0], y[0], s=75,
                      facecolors='white', edgecolors=colors[j],
                      linewidths=1.8, zorder=4)

        # Final position (square).
        ax_xy.scatter(x[-1], y[-1], s=65,
                      marker='s', color=colors[j], zorder=5)

    # Equal physical scale in both directions.
    points = xyz[:, :, :2].reshape(-1, 2)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = (lo + hi) / 2.0
    span = max(160.0, float((hi - lo).max()) + 40.0)

    ax_xy.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax_xy.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax_xy.set_aspect('equal', adjustable='box')
    ax_xy.set_xlabel('X [mm]')
    ax_xy.set_ylabel('Y [mm]')
    ax_xy.set_title('Horizontal foot trajectories (XY)')
    ax_xy.grid(True, alpha=0.3)

    # Marker legend shared by both feet.
    ax_xy.scatter([], [], s=65, facecolors='white',
                  edgecolors='black', label='Start')
    ax_xy.scatter([], [], s=65, marker='s', color='black', label='End')
    ax_xy.legend(loc='best')

    fig.suptitle(f'Swing trajectory: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    args = parser.parse_args()

    cfg = BaselineConfig()
    history = test_six_gaits(cfg)
    test_six_gaits(cfg, variable_timing=True)
    test_height_correction(cfg)
    test_partial_reset(cfg)
    print('ALL SWING TRAJECTORY TESTS PASSED')

    if not args.no_plot:
        import matplotlib.pyplot as plt

        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, history, gait)

        plt.show()


if __name__ == '__main__':
    main()