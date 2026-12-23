# Run tests and display all six gaits:
# python -m master_thesis.baseline.tests.test_motion_planner
#
# Display only one gait:
# python -m master_thesis.baseline.tests.test_motion_planner --gait yaw-left
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_motion_planner --no-plot

import argparse
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.motion_planner import MotionPlanner


HOME = [[0.0, 0.065, 0.0], [0.0, -0.065, 0.0]]
GAITS = (
    'forward', 'backward', 'side-left',
    'side-right', 'yaw-left', 'yaw-right'
)
HORIZON = 30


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


def test_six_gaits(cfg):
    N = 6
    S = cfg.default_step_ticks
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)

    cmd = VelocityCommand(cfg, N)
    planner = MotionPlanner(cfg, HOME, N)

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 4 * S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4 * S + cfg.zmp_stop_blend_ticks

    records = []
    previous = None
    closing_seen = torch.zeros(N, dtype=torch.bool, device=cfg.device)

    for k in range(total_ticks):
        cmd.set_target(targets if start_tick <= k < stop_tick else zero)
        center_before = planner.center_xy.clone()
        yaw_before = planner.yaw.clone()
        time_before = cmd.elapsed.clone()

        out = planner.update(cmd, prediction_ticks=HORIZON)

        # Current state must not be advanced by prediction.
        check(planner.center_xy, center_before)
        check(planner.yaw, yaw_before)
        check(cmd.elapsed, time_before)
        check(out['center_xy_preview'][:, 0], center_before)
        check(out['yaw_preview'][:, 0], yaw_before)
        check(out['p_zmp_ref'], out['zmp_preview'][:, 0])
        check(out['p_zmp_ref'], planner.zmp.current())

        assert out['zmp_preview'].shape == (N, HORIZON + 1, 2)
        assert out['velocity_xy_preview'].shape == (N, HORIZON + 1, 2)

        # Current contact state must be identical to the first preview frame.
        for name, value in out['phase'].items():
            check(out['phase_preview'][name][:, 0], value)
            check(planner.scheduler.current()[name], value)

        # The previous k+1 reference must match the current k reference.
        if previous is not None:
            check(out['feet_pos'], previous['feet_pos_ref'])
            check(out['feet_yaw'], previous['feet_yaw_ref'])
            check(center_before, previous['center_xy_ref'])
            check(yaw_before, previous['yaw_ref'])

        # Independent check of body-to-planning-frame velocity rotation.
        v = cmd.current()
        vx = torch.cos(yaw_before) * v[:, 0] - torch.sin(yaw_before) * v[:, 1]
        vy = torch.sin(yaw_before) * v[:, 0] + torch.cos(yaw_before) * v[:, 1]
        check(out['velocity_xy_preview'][:, 0], torch.stack([vx, vy], dim=-1))

        closing_seen |= out['phase']['closing_step']
        records.append(out)
        previous = out

        planner.advance()
        cmd.advance()

    assert bool(closing_seen.all())
    final = records[-1]
    assert bool((final['phase']['mode'] == ContactScheduler.STAND).all())
    assert bool(final['phase']['contact'].all())

    check(final['feet_pos'], final['feet_pos_ref'])
    check(final['feet_yaw'], final['feet_yaw_ref'])
    check(final['feet_pos'][:, :, 2], torch.zeros_like(final['feet_pos'][:, :, 2]))
    check(final['p_zmp_ref'], planner.zmp.foot_anchors(
        final['feet_pos'], final['feet_yaw']
    ).mean(dim=1))

    print('PASS: six gaits, continuous references and closing-step stop')
    return records, start_tick, stop_tick


def test_preview(records, start_tick, stop_tick, cfg):
    # Only compare over intervals where the requested command stays the same.
    # Future command changes are intentionally unknown to the planner.
    K = len(records)
    ticks = (
        0, start_tick, start_tick + 2,
        start_tick + cfg.default_step_ticks,
        stop_tick, stop_tick + 3,
        stop_tick + cfg.ramp_ticks, K - 15
    )

    for k in ticks:
        if k < start_tick:
            segment_end = start_tick
        elif k < stop_tick:
            segment_end = stop_tick
        else:
            segment_end = K

        end = min(k + HORIZON + 1, segment_end, K)
        count = end - k
        pred = records[k]

        expected_zmp = torch.stack(
            [r['p_zmp_ref'] for r in records[k:end]], dim=1
        )
        check(pred['zmp_preview'][:, :count], expected_zmp)

        expected_velocity = torch.stack(
            [r['velocity_xy_preview'][:, 0] for r in records[k:end]], dim=1
        )
        check(pred['velocity_xy_preview'][:, :count], expected_velocity)

        for name, value in pred['phase_preview'].items():
            expected = torch.stack(
                [r['phase'][name] for r in records[k:end]], dim=1
            )
            check(value[:, :count], expected)

        expected_center = torch.stack(
            [r['center_xy_preview'][:, 0] for r in records[k:end]], dim=1
        )
        expected_yaw = torch.stack(
            [r['yaw_preview'][:, 0] for r in records[k:end]], dim=1
        )
        check(pred['center_xy_preview'][:, :count], expected_center)
        check(pred['yaw_preview'][:, :count], expected_yaw)

    print('PASS: predicted contact, ZMP, velocity, center and yaw match execution')


def test_variable_timing_and_corrections(cfg):
    N = 3
    cmd = VelocityCommand(cfg, N)
    planner = MotionPlanner(cfg, HOME, N)
    cmd.set_target([[0.04, 0.0, 0.0]] * N)

    durations = torch.tensor([9, 10, 11], device=cfg.device)
    proposed = torch.tensor([11, 11, 11], device=cfg.device)
    correction = tensor(cfg, [[0.002, 0.003, 0.01]] * N)
    height = tensor(cfg, [0.002, 0.003, 0.004])

    first = planner.update(
        cmd, HORIZON, proposed_step_ticks=durations,
        landing_correction=correction, height_correction=height
    )
    check(first['phase']['step_ticks'], durations)
    check(first['swing_height'], cfg.first_swing_height + height)
    check(first['landing']['p_land_ref'][:, :2],
          first['landing']['p_land_nom'][:, :2] + correction[:, :2])
    check(first['landing']['yaw_land_ref'],
          first['landing']['yaw_land_nom'] + correction[:, 2])

    # The preview uses nominal timing for future uncommitted steps.
    for i, duration in enumerate(durations.tolist()):
        assert int(first['phase_preview']['step_ticks'][i, duration]) == cfg.default_step_ticks

    changed = tensor(cfg, [[0.004, -0.002, -0.02]] * N)
    changed_height = tensor(cfg, [0.005] * N)

    planner.advance()
    cmd.advance()

    for _ in range(1, 9):
        out = planner.update(
            cmd, HORIZON, proposed_step_ticks=proposed,
            landing_correction=changed,
            height_correction=changed_height
        )

        # None of the three environments has reached a new step yet.
        check(out['phase']['step_ticks'], durations)
        check(out['landing']['p_land_ref'], first['landing']['p_land_ref'])
        check(out['landing']['yaw_land_ref'], first['landing']['yaw_land_ref'])
        check(out['swing_height'], first['swing_height'])
        planner.advance()
        cmd.advance()

    # At tick 9, only environment 0 begins its next step.
    out = planner.update(
        cmd, HORIZON, proposed_step_ticks=proposed,
        landing_correction=changed,
        height_correction=changed_height
    )
    check(out['phase']['step_ticks'],
          torch.tensor([11, 10, 11], device=cfg.device))
    check(out['phase']['step_index'],
          torch.tensor([1, 0, 0], device=cfg.device))
    check(out['swing_height'][0], tensor(cfg, cfg.swing_height + 0.005))
    check(out['swing_height'][1:], first['swing_height'][1:])
    check(out['landing']['p_land_ref'][1:], first['landing']['p_land_ref'][1:])
    check(out['landing']['p_land_ref'][0, :2],
          out['landing']['p_land_nom'][0, :2] + changed[0, :2])
    check(out['landing']['yaw_land_ref'][0],
          out['landing']['yaw_land_nom'][0] + changed[0, 2])

    planner.advance()
    cmd.advance()
    print('PASS: variable timing and RL corrections latch only at step boundaries')


def test_partial_reset(cfg):
    cmd = VelocityCommand(cfg, 2)
    planner = MotionPlanner(cfg, HOME, 2)
    cmd.set_target([[0.04, 0.0, 0.0], [0.0, 0.0, 0.60]])

    for _ in range(5):
        planner.update(cmd, HORIZON)
        planner.advance()
        cmd.advance()

    center = planner.center_xy.clone()
    yaw = planner.yaw.clone()
    phase = planner.scheduler.current()
    landing = planner.footstep.current()
    zmp = planner.zmp.current()
    feet = planner.swing.sample(phase)

    planner.reset(env_ids=[0])
    cmd.reset(env_ids=[0])
    new_phase = planner.scheduler.current()
    new_feet = planner.swing.sample(new_phase)

    assert int(new_phase['mode'][0]) == ContactScheduler.STAND
    check(planner.center_xy[0], tensor(cfg, [0.0, 0.0]))
    check(planner.yaw[0], tensor(cfg, 0.0))
    check(new_feet['feet_pos'][0], tensor(cfg, HOME))
    check(new_feet['feet_yaw'][0], tensor(cfg, [0.0, 0.0]))

    # The second environment must remain unchanged.
    check(planner.center_xy[1], center[1])
    check(planner.yaw[1], yaw[1])
    check(planner.zmp.current()[1], zmp[1])
    for name, value in phase.items():
        check(new_phase[name][1], value[1])
    for name, value in landing.items():
        check(planner.footstep.current()[name][1], value[1])
    for name, value in feet.items():
        check(new_feet[name][1], value[1])

    print('PASS: independent environment reset')


def plot_gait(cfg, records, stop_tick, gait):
    import numpy as np
    import matplotlib.pyplot as plt

    i = GAITS.index(gait)
    feet = torch.stack([r['feet_pos'][i] for r in records]).cpu().numpy() * 1000.0
    zmp = torch.stack([r['p_zmp_ref'][i] for r in records]).cpu().numpy() * 1000.0
    center = torch.stack([
        r['center_xy_preview'][i, 0] for r in records
    ]).cpu().numpy() * 1000.0
    time = np.arange(len(records)) * cfg.control_dt
    stop_time = stop_tick * cfg.control_dt
    colors = ['tab:blue', 'tab:orange']
    labels = ['Left foot', 'Right foot']

    fig = plt.figure(
        num=f'Motion planner - {gait}',
        figsize=(15, 8), layout='constrained'
    )
    gs = fig.add_gridspec(3, 2, width_ratios=[1.4, 1.0])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_y = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_z = fig.add_subplot(gs[2, 0], sharex=ax_x)
    ax_xy = fig.add_subplot(gs[:, 1])

    for dim, ax in enumerate((ax_x, ax_y)):
        ax.plot(time, zmp[:, dim], color='tab:red',
                linewidth=2, label='ZMP reference')
        ax.set_ylabel(('X' if dim == 0 else 'Y') + ' ZMP [mm]')

    for j in range(2):
        ax_z.plot(time, feet[:, j, 2], color=colors[j], label=labels[j])
    ax_z.set_ylabel('Foot Z [mm]')
    ax_z.set_xlabel('Time [s]')

    for ax in (ax_x, ax_y, ax_z):
        ax.axvline(stop_time, color='black', linestyle='--', label='Stop command')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
    ax_x.tick_params(labelbottom=False)
    ax_y.tick_params(labelbottom=False)

    # Horizontal view: foot paths, ZMP and nominal center.
    for j in range(2):
        ax_xy.plot(feet[:, j, 0], feet[:, j, 1],
                   color=colors[j], label=labels[j])
        ax_xy.scatter(feet[0, j, 0], feet[0, j, 1],
                      facecolors='white', edgecolors=colors[j], s=55, zorder=4)
        ax_xy.scatter(feet[-1, j, 0], feet[-1, j, 1],
                      marker='s', color=colors[j], s=55, zorder=4)

    ax_xy.plot(zmp[:, 0], zmp[:, 1], color='tab:red',
               linewidth=2, label='ZMP reference')
    ax_xy.plot(center[:, 0], center[:, 1], 'k--', label='Nominal center')

    points = np.vstack([feet[:, :, :2].reshape(-1, 2), zmp, center])
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = (lo + hi) / 2.0
    span = max(160.0, float((hi - lo).max()) + 40.0)
    ax_xy.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax_xy.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax_xy.set_aspect('equal', adjustable='box')
    ax_xy.set_xlabel('X [mm]')
    ax_xy.set_ylabel('Y [mm]')
    ax_xy.set_title('Horizontal trajectories (XY)')
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc='best', fontsize=9)
    fig.suptitle(f'Motion planner: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    args = parser.parse_args()

    cfg = BaselineConfig()
    records, start_tick, stop_tick = test_six_gaits(cfg)
    test_preview(records, start_tick, stop_tick, cfg)
    test_variable_timing_and_corrections(cfg)
    test_partial_reset(cfg)
    print('ALL MOTION PLANNER TESTS PASSED')

    if not args.no_plot:
        import matplotlib.pyplot as plt

        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, records, stop_tick, gait)
        plt.show()


if __name__ == '__main__':
    main()