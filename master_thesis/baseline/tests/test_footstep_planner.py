# Run tests and display plots:
# python -m master_thesis.baseline.tests.test_footstep_planner
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_footstep_planner --no-plot

import argparse
import math
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.footstep_planner import FootstepPlanner


HOME = [[0.0, 0.065, 0.0], [0.0, -0.065, 0.0]]


def tensor(cfg, values):
    return torch.tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected):
    torch.testing.assert_close(actual, expected)


def gait_targets(cfg):
    return tensor(cfg, [
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ])


def constant_preview(targets, ticks):
    return targets[:, None, :].expand(-1, ticks + 1, -1).clone()


def test_six_gaits(cfg):
    targets = gait_targets(cfg)
    S = cfg.default_step_ticks
    T = cfg.default_step_time
    s = ContactScheduler(cfg, 6)
    f = FootstepPlanner(cfg, HOME, 6)
    false = torch.zeros(6, dtype=torch.bool, device=cfg.device)
    s.update(targets, false, false)

    phase = s.current()
    center = tensor(cfg, [[0.0, 0.0]] * 6)
    yaw = tensor(cfg, [0.0] * 6)
    v = constant_preview(targets, S)

    plan = f.update(center, yaw, v, phase)

    # Independent analytical solution for six single-axis gaits.
    theta = targets[:, 2] * T
    offset_y = torch.where(
        phase['swing'] == 0,
        torch.full_like(theta, 0.065),
        torch.full_like(theta, -0.065)
    )

    expected = torch.stack([
        targets[:, 0] * T - offset_y * torch.sin(theta),
        targets[:, 1] * T + offset_y * torch.cos(theta),
        torch.zeros_like(theta),
    ], dim=-1)

    check(plan['p_land_nom'], expected)
    check(plan['p_land_ref'], expected)
    check(plan['yaw_land_nom'], theta)
    check(plan['yaw_land_ref'], theta)
    assert plan['valid'].all()

    print('PASS: six nominal landing poses and zero correction')


def test_ramp_and_step_timing(cfg):
    v = VelocityCommand(cfg, 3)
    f = FootstepPlanner(cfg, HOME, 3)
    T = cfg.ramp_ticks
    assert T >= 11

    v.set_target([[0.04, 0.0, 0.0]] * 3)
    ticks = torch.tensor([9, 10, 11], device=cfg.device)
    center = tensor(cfg, [[0.0, 0.0]] * 3)
    yaw = tensor(cfg, [0.0] * 3)

    center_end, yaw_end = f.integrate_command(
        center, yaw, v.preview(11), ticks
    )

    expected_x = (
        0.04 * cfg.control_dt * ticks.to(cfg.dtype).square()
        / (2 * T)
    )
    check(center_end[:, 0], expected_x)
    check(center_end[:, 1], torch.zeros_like(expected_x))
    check(yaw_end, yaw)

    print('PASS: ramp integration with 9/10/11 ticks')


def test_local_correction(cfg):
    f = FootstepPlanner(cfg, HOME)
    S = cfg.default_step_ticks
    targets = tensor(cfg, [[0.04, 0.0, 0.0]])

    plan = f.predict_landing(
        center_xy=[[0.0, 0.0]],
        yaw=[math.pi / 2],
        velocity_preview=constant_preview(targets, S),
        step_ticks=[S],
        swing=[1],
        correction=[[0.002, 0.003, 0.01]]
    )

    dx = 0.04 * cfg.default_step_time
    check(plan['p_land_nom'], tensor(cfg, [[0.065, dx, 0.0]]))
    check(plan['p_land_ref'], tensor(cfg, [[0.062, dx + 0.002, 0.0]]))
    check(plan['yaw_land_ref'], tensor(cfg, [math.pi / 2 + 0.01]))

    print('PASS: body-frame XY and yaw correction')


def test_commit_and_closing(cfg):
    s = ContactScheduler(cfg)
    f = FootstepPlanner(cfg, HOME)
    S = cfg.default_step_ticks
    assert cfg.closing_steps == 1

    targets = tensor(cfg, [[0.04, 0.0, 0.0]])
    v = constant_preview(targets, S)

    s.update(targets, [False], [False])
    first = f.update(
        [[0, 0]], [0], v, s.current(), [[0.002, 0.003, 0.01]]
    )

    # Mid-step changes must not affect the committed landing.
    for _ in range(S - 1):
        s.advance()
        s.update(targets, [False], [False])
        current = f.update(
            [[0.1, 0.2]], [0.5], v, s.current(), [[0.01, 0.02, 0.1]]
        )
        for name in ('p_land_ref', 'yaw_land_ref'):
            check(current[name], first[name])

    # Complete current step and begin the closing step.
    s.advance()
    s.update([[0, 0, 0]], [True], [True])
    assert s.current()['closing_step'].all()

    zero = torch.zeros_like(v)
    center_x = 0.04 * cfg.default_step_time
    closed = f.update(
        [[center_x, 0]], [0], zero, s.current(), [[0.01, 0.02, 0.1]]
    )

    check(closed['p_land_nom'], tensor(cfg, [[center_x, 0.065, 0]]))
    check(closed['p_land_ref'], closed['p_land_nom'])
    check(closed['yaw_land_ref'], closed['yaw_land_nom'])

    for _ in range(S):
        s.advance()

    stand = f.update([[center_x, 0]], [0], zero, s.current())
    assert not stand['valid'].any()
    assert (stand['swing'] == -1).all()

    print('PASS: fixed landing, closing step, invalid swing in STAND')


def test_partial_reset(cfg):
    s = ContactScheduler(cfg, 2)
    f = FootstepPlanner(cfg, HOME, 2)
    targets = gait_targets(cfg)[:2]
    s.update(targets, [False, False], [False, False])

    before = f.update(
        [[0, 0], [0, 0]], [0, 0],
        constant_preview(targets, cfg.default_step_ticks), s.current()
    )
    f.reset(env_ids=[0])
    after = f.current()

    assert not after['valid'][0]
    for name in before:
        check(after[name][1], before[name][1])

    print('PASS: partial reset')


def plot_footsteps(cfg):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    N = 6
    S = cfg.default_step_ticks
    targets = gait_targets(cfg)
    v = constant_preview(targets, S)
    s = ContactScheduler(cfg, N)
    f = FootstepPlanner(cfg, HOME, N)
    false = torch.zeros(N, dtype=torch.bool, device=cfg.device)

    center = f.home_center_xy.clone()
    yaw = tensor(cfg, [0.0] * N)
    foot_history = []
    yaw_history = []
    swing_history = []
    center_history = [center.cpu().clone()]

    for _ in range(10):
        s.update(targets, false, false)
        phase = s.current()
        plan = f.update(center, yaw, v, phase)

        foot_history.append(plan['p_land_ref'].cpu())
        yaw_history.append(plan['yaw_land_ref'].cpu())
        swing_history.append(plan['swing'].cpu())

        center, yaw = f.integrate_command(
            center, yaw, v, phase['step_ticks']
        )
        center_history.append(center.cpu().clone())

        for _ in range(S):
            s.advance()

    feet = torch.stack(foot_history).numpy() * 1000
    angles = torch.stack(yaw_history).numpy()
    swings = torch.stack(swing_history).numpy()
    centers = torch.stack(center_history).numpy() * 1000
    home_xy = np.asarray(HOME)[:, :2] * 1000

    names = ['Forward', 'Backward', 'Side left', 'Side right',
             'Yaw left', 'Yaw right']
    colors = ['tab:blue', 'tab:orange']

    # Use the same physical scale for every subplot.
    bounds = []
    for i in range(N):
        points = np.vstack([feet[:, i, :2], centers[:, i], home_xy])
        bounds.append((points.min(axis=0), points.max(axis=0)))

    max_span = max(float(np.max(hi - lo)) for lo, hi in bounds)
    span = max(160.0, math.ceil((max_span + 40) / 50) * 50)

    fig, axs = plt.subplots(2, 3, figsize=(14, 8))

    for i, ax in enumerate(axs.flat):
        ax.plot(centers[:, i, 0], centers[:, i, 1],
                'k--', alpha=0.55, zorder=1)

        for foot in (0, 1):
            # Starting footprint: hollow circle.
            ax.scatter(home_xy[foot, 0], home_xy[foot, 1],
                       facecolors='white', edgecolors=colors[foot],
                       linewidths=1.5, s=90, zorder=3)

            mask = swings[:, i] == foot
            ax.scatter(feet[mask, i, 0], feet[mask, i, 1],
                       color=colors[foot], s=50, zorder=4)

        for k in range(len(feet)):
            x, y = feet[k, i, :2]
            angle = angles[k, i]
            foot = swings[k, i]
            color = colors[foot]

            ax.quiver(x, y,
                      12 * math.cos(angle), 12 * math.sin(angle),
                      angles='xy', scale_units='xy', scale=1,
                      width=0.005, color=color, zorder=5)

            # Separate left/right step numbers from the markers.
            offset = (5, 8) if foot == 0 else (5, -12)
            ax.annotate(str(k + 1), (x, y), xytext=offset,
                        textcoords='offset points', fontsize=9,
                        color=color, fontweight='bold', zorder=6)

        lo, hi = bounds[i]
        mid = (lo + hi) * 0.5

        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
        ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
        ax.set_aspect('equal', adjustable='box')

        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.yaxis.set_major_locator(MultipleLocator(50))
        ax.set_title(names[i], fontsize=13, fontweight='bold')
        ax.set_xlabel('X [mm]')
        ax.set_ylabel('Y [mm]')
        ax.grid(True, alpha=0.25)

    # One shared legend, outside the plots.
    handles = [
        Line2D([0], [0], linestyle='--', color='black', label='Nominal center'),
        Line2D([0], [0], marker='o', linestyle='None',
               color=colors[0], label='Left landing'),
        Line2D([0], [0], marker='o', linestyle='None',
               color=colors[1], label='Right landing'),
        Line2D([0], [0], marker='o', linestyle='None',
               markerfacecolor='white', markeredgecolor='black',
               label='Home position'),
    ]

    fig.suptitle('Nominal footstep placement and heading', fontsize=16)
    fig.legend(handles=handles, loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, 0.015), frameon=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90,
                        bottom=0.11, wspace=0.25, hspace=0.35)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    cfg = BaselineConfig()
    test_six_gaits(cfg)
    test_ramp_and_step_timing(cfg)
    test_local_correction(cfg)
    test_commit_and_closing(cfg)
    test_partial_reset(cfg)
    print('ALL FOOTSTEP PLANNER TESTS PASSED')

    if not args.no_plot:
        plot_footsteps(cfg)


if __name__ == '__main__':
    main()