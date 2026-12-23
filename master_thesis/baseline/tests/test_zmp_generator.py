# Run tests and display all six gaits:
# python -m master_thesis.baseline.tests.test_zmp_generator
#
# Display only one gait:
# python -m master_thesis.baseline.tests.test_zmp_generator --gait yaw-left
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_zmp_generator --no-plot

import argparse
import math
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.footstep_planner import FootstepPlanner
from ..planner.swing_trajectory import SwingTrajectory
from ..planner.zmp_generator import ZMPGenerator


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
    s = max(0.0, min(1.0, s))
    return s * s * (3.0 - 2.0 * s)


def test_foot_anchors(cfg):
    zmp = ZMPGenerator(cfg, 2)
    p = tensor(cfg, HOME).repeat(2, 1, 1)
    d = cfg.zmp_lateral_offset
    yaw = tensor(cfg, [[0.0, 0.0], [math.pi / 2, -math.pi / 2]])

    expected = tensor(cfg, [
        [[0.0, 0.065 + d], [0.0, -0.065 - d]],
        [[-d, 0.065], [-d, -0.065]],
    ])
    check(zmp.foot_anchors(p, yaw), expected)
    print('PASS: foot-local ZMP offsets and yaw rotation')


def analytical_anchors(cfg, feet_pos, feet_yaw):
    # Independent scalar calculation of the two ZMP anchors.
    p = feet_pos[:, :, :2].clone()
    for i in range(p.shape[0]):
        for j in range(2):
            d = cfg.zmp_lateral_offset if j == 0 else -cfg.zmp_lateral_offset
            theta = float(feet_yaw[i, j])
            p[i, j, 0] -= d * math.sin(theta)
            p[i, j, 1] += d * math.cos(theta)
    return p


def test_six_gaits(cfg, variable_timing=False):
    N = 6
    S = cfg.default_step_ticks
    D = cfg.default_dsp_ticks
    B = cfg.zmp_stop_blend_ticks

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
    zmp = ZMPGenerator(cfg, N)

    center = footstep.home_center_xy.clone()
    yaw = tensor(cfg, [0.0] * N)

    # Independent analytical bookkeeping.
    previous_anchor = torch.zeros((N, 2), device=cfg.device, dtype=cfg.dtype)
    dsp_from = torch.zeros_like(previous_anchor)
    stop_from = torch.zeros_like(previous_anchor)
    previous_zmp = torch.zeros_like(previous_anchor)
    previous_active = [False] * N
    stop_count = [B] * N
    first_dsp_seen = [False] * N
    later_dsp_seen = [False] * N
    stop_seen = [False] * N

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 4 * S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4 * H + B + 1

    phase_history = []
    pos_history = []
    yaw_history = []
    anchor_history = []
    zmp_history = []

    for k in range(total_ticks):
        cmd.set_target(targets if start_tick <= k < stop_tick else zero)
        requested, stopped = cmd.stop_signals()
        scheduler.update(cmd.target, requested, stopped, durations)
        phase = scheduler.current()
        v = cmd.preview(H)
        land = footstep.update(center, yaw, v, phase)
        feet = swing.update(phase, land)

        p = feet['feet_pos']
        heading = feet['feet_yaw']
        anchors = analytical_anchors(cfg, p, heading)
        current = zmp.update(phase, p, heading)
        check(zmp.foot_anchors(p, heading), anchors)

        expected = torch.zeros_like(current)

        for i in range(N):
            active = int(phase['mode'][i]) != ContactScheduler.STAND
            if active:
                j = int(phase['stance'][i])
                anchor = anchors[i, j]
                tick = int(phase['local_tick'][i])
                step = int(phase['step_index'][i])

                if tick == 0:
                    if step == 0:
                        dsp_from[i] = anchor
                        first_dsp_seen[i] = True
                    else:
                        dsp_from[i] = previous_anchor[i]
                        later_dsp_seen[i] = True

                # DSP: cubic interpolation; SSP: stance anchor.
                if tick < D:
                    a = smooth(tick / D)
                    expected[i] = (1.0 - a) * dsp_from[i] + a * anchor
                else:
                    expected[i] = anchor

                previous_anchor[i] = anchor
            else:
                mid = anchors[i].mean(dim=0)
                if previous_active[i]:
                    stop_from[i] = previous_zmp[i]
                    stop_count[i] = 0
                    stop_seen[i] = True
                else:
                    stop_count[i] = min(stop_count[i] + 1, B)

                b = smooth(stop_count[i] / B)
                expected[i] = (1.0 - b) * stop_from[i] + b * mid

                assert bool(phase['contact'][i].all())
                if stop_count[i] == B:
                    check(current[i], mid)

            previous_active[i] = active

        check(current, expected)
        previous_zmp = expected.clone()

        phase_history.append(phase)
        pos_history.append(p.clone())
        yaw_history.append(heading.clone())
        anchor_history.append(anchors.clone())
        zmp_history.append(current.clone())

        center, yaw = footstep.integrate_command(
            center, yaw, v[:, :2],
            torch.ones(N, dtype=torch.long, device=cfg.device)
        )
        scheduler.advance()
        cmd.advance()

    assert all(first_dsp_seen)
    assert all(later_dsp_seen)
    assert all(stop_seen)
    assert all(t == B for t in stop_count)
    assert bool((scheduler.current()['mode'] == ContactScheduler.STAND).all())

    # All sequences use [N, time, ...] ordering.
    history = {
        'phase': {
            name: torch.stack([frame[name] for frame in phase_history], dim=1)
            for name in phase_history[0]
        },
        'feet_pos': torch.stack(pos_history, dim=1),
        'feet_yaw': torch.stack(yaw_history, dim=1),
        'anchors': torch.stack(anchor_history, dim=1),
        'zmp': torch.stack(zmp_history, dim=1),
        'start_tick': start_tick,
        'stop_tick': stop_tick,
    }

    label = '9/10/11 ticks' if variable_timing else '10 ticks'
    print(f'PASS: six gaits, first DSP, subsequent DSP, SSP and stop ({label})')
    return history


def test_preview(cfg, history):
    phase = history['phase']
    feet_pos = history['feet_pos']
    feet_yaw = history['feet_yaw']
    expected = history['zmp']
    N, K = expected.shape[:2]

    zmp = ZMPGenerator(cfg, N)

    # Check previews during initial STAND, DSP, SSP, stopping,
    # closing step and final STAND.
    start = history['start_tick']
    stop = history['stop_tick']
    ticks = {
        0, start, start + 1, start + 5,
        start + cfg.default_step_ticks,
        stop - 1, stop, stop + cfg.ramp_ticks,
        K - 15
    }

    for k in range(K):
        frame = {name: values[:, k] for name, values in phase.items()}
        actual = zmp.update(frame, feet_pos[:, k], feet_yaw[:, k])
        check(actual, expected[:, k])

        if k not in ticks:
            continue

        # Preview exactly 30 future ticks when available.
        end = min(k + 31, K)
        future_phase = {
            name: values[:, k:end] for name, values in phase.items()
        }
        before = {
            name: getattr(zmp, name).clone()
            for name in ZMPGenerator.STATE_NAMES
        }

        pred = zmp.preview(
            future_phase,
            feet_pos[:, k:end],
            feet_yaw[:, k:end]
        )
        check(pred, expected[:, k:end])

        # The prediction must not modify the current generator.
        for name, value in before.items():
            check(getattr(zmp, name), value)

    print('PASS: ZMP preview matches tick-by-tick reference; state unchanged')


def test_partial_reset(cfg):
    scheduler = ContactScheduler(cfg, 2)
    zmp = ZMPGenerator(cfg, 2)
    targets = gait_targets(cfg)[:2]
    p = tensor(cfg, HOME).repeat(2, 1, 1)
    yaw = tensor(cfg, [[0.0, 0.0]] * 2)

    scheduler.update(targets, [False, False], [False, False])
    zmp.update(scheduler.current(), p, yaw)
    before = {
        name: getattr(zmp, name).clone()
        for name in ZMPGenerator.STATE_NAMES
    }

    zmp.reset(env_ids=[0])
    assert not bool(zmp.was_active[0])
    assert int(zmp.last_step[0]) == -1
    assert int(zmp.stop_tick[0]) == cfg.zmp_stop_blend_ticks
    check(zmp.current()[0], tensor(cfg, [0.0, 0.0]))

    for name, value in before.items():
        check(getattr(zmp, name)[1], value[1])
    print('PASS: partial reset')


def plot_gait(cfg, history, gait):
    import numpy as np
    import matplotlib.pyplot as plt

    i = GAITS.index(gait)
    zmp = history['zmp'][i].cpu().numpy() * 1000.0
    anchors = history['anchors'][i].cpu().numpy() * 1000.0
    time = np.arange(len(zmp)) * cfg.control_dt
    stop_time = history['stop_tick'] * cfg.control_dt
    colors = ['tab:blue', 'tab:orange']
    names = ['Left foot anchor', 'Right foot anchor']

    fig = plt.figure(
        num=f'ZMP reference - {gait}',
        figsize=(14, 7), layout='constrained'
    )
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_y = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_xy = fig.add_subplot(gs[:, 1])

    # ZMP X and Y over time, with the two foot anchors.
    for dim, ax in enumerate((ax_x, ax_y)):
        for j in range(2):
            ax.plot(time, anchors[:, j, dim], '--', color=colors[j],
                    alpha=0.75, label=names[j])
        ax.plot(time, zmp[:, dim], color='tab:red',
                linewidth=2, label='ZMP reference', zorder=3)
        ax.axvline(stop_time, color='black', linestyle=':',
                   label='Stop command')
        ax.set_ylabel(('X' if dim == 0 else 'Y') + ' [mm]')
        ax.grid(True, alpha=0.3)

    ax_x.tick_params(labelbottom=False)
    ax_x.legend(loc='best', fontsize=9, ncol=2)
    ax_y.set_xlabel('Time [s]')

    # Horizontal trajectories without a time axis.
    for j in range(2):
        ax_xy.plot(anchors[:, j, 0], anchors[:, j, 1], '--',
                   color=colors[j], alpha=0.8, label=names[j])
    ax_xy.plot(zmp[:, 0], zmp[:, 1], color='tab:red',
               linewidth=2, label='ZMP reference', zorder=3)

    ax_xy.scatter(zmp[0, 0], zmp[0, 1], s=75,
                  facecolors='white', edgecolors='tab:red',
                  linewidth=1.8, label='Start', zorder=4)
    ax_xy.scatter(zmp[-1, 0], zmp[-1, 1], s=65,
                  marker='s', color='tab:red', label='End', zorder=5)

    points = np.vstack([zmp, anchors.reshape(-1, 2)])
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = (lo + hi) / 2.0
    span = max(160.0, float((hi - lo).max()) + 40.0)
    ax_xy.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax_xy.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax_xy.set_aspect('equal', adjustable='box')
    ax_xy.set_xlabel('X [mm]')
    ax_xy.set_ylabel('Y [mm]')
    ax_xy.set_title('Horizontal ZMP trajectory (XY)')
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc='best', fontsize=9)

    fig.suptitle(f'ZMP reference: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    args = parser.parse_args()

    cfg = BaselineConfig()
    test_foot_anchors(cfg)
    history = test_six_gaits(cfg)
    test_preview(cfg, history)
    variable = test_six_gaits(cfg, variable_timing=True)
    test_preview(cfg, variable)
    test_partial_reset(cfg)
    print('ALL ZMP GENERATOR TESTS PASSED')

    if not args.no_plot:
        import matplotlib.pyplot as plt

        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, history, gait)
        plt.show()


if __name__ == '__main__':
    main()