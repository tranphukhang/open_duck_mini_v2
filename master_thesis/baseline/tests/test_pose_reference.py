# Run tests and display all six gaits:
# python -m master_thesis.baseline.tests.test_pose_reference
#
# Display only one gait:
# python -m master_thesis.baseline.tests.test_pose_reference --gait side-left
#
# Run without plots:
# python -m master_thesis.baseline.tests.test_pose_reference --no-plot

import argparse
import math
from dataclasses import replace

import mujoco
import torch

from ..config import BaselineConfig, DEFAULT_SCENE_XML
from ..velocity_command import VelocityCommand
from ..planner.motion_planner import MotionPlanner
from ..planner.contact_scheduler import ContactScheduler
from ..lipm_mpc import LIPMMPC
from ..kinematics import RobotKinematics
from ..pose_reference import PoseReference


XML = DEFAULT_SCENE_XML
GAITS = (
    'forward', 'backward', 'side-left',
    'side-right', 'yaw-left', 'yaw-right'
)


def tensor(cfg, values):
    return torch.tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def gait_targets(cfg):
    return tensor(cfg, [
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ])


def test_home(cfg, kin):
    h = kin.home()
    ref = PoseReference(cfg, kin)
    out = ref.compute(
        h['com_pos'][:, :2],
        h['feet_pos'][:, :, :2].mean(dim=1),
        [0.0], h['feet_pos'], h['feet_yaw'],
        roll_pitch_ref=[[0.0, 0.0]]
    )

    check(out['body_pos_ref'], h['body_pos'])
    check(out['body_rot_ref'], h['body_rot'])
    check(out['feet_pos_ref'], h['feet_pos'])
    check(out['feet_rot_ref'], h['feet_rot'])
    print('PASS: home pose preservation')


def test_lateral_scaling(cfg, kin):
    h = kin.home()
    yaw = tensor(cfg, [0.0, math.pi/2])

    # Independent horizontal unit vectors at yaw = 0 and 90 degrees.
    x_axis = tensor(cfg, [[1.0, 0.0], [0.0, 1.0]])
    y_axis = tensor(cfg, [[0.0, 1.0], [-1.0, 0.0]])

    # Command-based nominal displacement.
    displacement = tensor(cfg, [[0.03, 0.01], [0.03, 0.01]])
    def rotate_home(p):
        return p[0] * x_axis + p[1] * y_axis

    center = rotate_home(h['feet_pos'][0, :, :2].mean(dim=0)) + displacement
    p_nom = rotate_home(h['body_pos'][0, :2]) + displacement

    # CoM-derived body position differs by 20 mm longitudinally
    # and 40 mm laterally from the command-based nominal position.
    com_xy = rotate_home(h['com_pos'][0, :2]) + displacement + 0.02*x_axis + 0.04*y_axis
    feet_pos = h['feet_pos'].expand(2, -1, -1)
    feet_yaw = h['feet_yaw'] + yaw[:, None]

    for scale in (0.0, 0.5, 1.0):
        ref = PoseReference(replace(cfg, body_lateral_scale=scale), kin)
        out = ref.compute(com_xy, center, yaw, feet_pos, feet_yaw,
                          roll_pitch_ref=torch.zeros_like(com_xy))
        expected_xy = p_nom + 0.02*x_axis + scale*0.04*y_axis

        check(out['body_pos_ref'][:, :2], expected_xy)
        check(out['body_pos_ref'][:, 2], h['body_pos'][0, 2].expand(2))

    # Independently construct the rotation for yaw = 90 degrees.
    R90 = tensor(cfg, [[0.0, -1.0, 0.0],
                       [1.0,  0.0, 0.0],
                       [0.0,  0.0, 1.0]])
    check(out['body_rot_ref'][0], h['body_rot'][0])
    check(out['body_rot_ref'][1], R90 @ h['body_rot'][0])
    check(out['feet_rot_ref'][0], h['feet_rot'][0])
    check(out['feet_rot_ref'][1], R90 @ h['feet_rot'][0])
    check(out['feet_pos_ref'], feet_pos)

    print('PASS: lateral scales 0/0.5/1 at yaw 0/90 deg; orientations and height')


def test_body_correction(cfg, kin):
    h = kin.home()
    ref = PoseReference(cfg, kin)
    yaw = tensor(cfg, [math.pi/2])
    inputs = (
        h['com_pos'][:, :2],
        h['feet_pos'][:, :, :2].mean(dim=1),
        yaw, h['feet_pos'], h['feet_yaw'] + yaw[:, None]
    )

    baseline = ref.compute(*inputs, roll_pitch_ref=torch.zeros_like(inputs[0]))
    zero = ref.compute(*inputs, roll_pitch_ref=torch.zeros_like(inputs[0]),
                       body_position_correction=[[0, 0, 0]])
    for name in baseline:
        check(zero[name], baseline[name])

    # Local correction [2, 3, 4] mm at yaw 90 deg -> [-3, 2, 4] mm.
    corrected = ref.compute(*inputs, roll_pitch_ref=torch.zeros_like(inputs[0]),
                       body_position_correction=[[0.002, 0.003, 0.004]])
    expected = tensor(cfg, [[-0.003, 0.002, 0.004]])
    check(corrected['body_pos_ref'] - baseline['body_pos_ref'], expected)

    for name in ('body_rot_ref', 'feet_pos_ref', 'feet_rot_ref'):
        check(corrected[name], baseline[name])
    print('PASS: zero correction equals baseline; correction uses nominal body frame')


def test_six_gaits(cfg, kin):
    M = 6
    H = cfg.lipm_prediction_steps
    S = cfg.default_step_ticks
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)
    h = kin.home()

    cmd = VelocityCommand(cfg, M)
    planner = MotionPlanner(
        cfg, h['feet_pos'][0], M,
        home_yaw=h['feet_yaw'][0]
    )
    mpc = LIPMMPC(cfg, initial_com_xy=h['com_pos'][0, :2], num_envs=M)
    ref = PoseReference(cfg, kin)
    unscaled = PoseReference(replace(cfg, body_lateral_scale=1.0), kin)

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 10*S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4*S + H

    before_history = []
    after_history = []
    nominal_history = []
    before_lateral = []
    after_lateral = []

    for k in range(total_ticks):
        cmd.set_target(targets if start_tick <= k < stop_tick else zero)
        plan = planner.update(cmd, prediction_ticks=H)
        motion = mpc.update(plan['zmp_preview'], plan['velocity_xy_preview'])

        inputs = (
            motion['com_xy_ref'], plan['center_xy_ref'], plan['yaw_ref'],
            plan['feet_pos_ref'], plan['feet_yaw_ref']
        )
        raw = unscaled.compute(*inputs, roll_pitch_ref=torch.zeros_like(inputs[0]))
        out = ref.compute(*inputs, roll_pitch_ref=torch.zeros_like(inputs[0]))

        p_before = raw['body_pos_ref'][:, :2]
        p_after = out['body_pos_ref'][:, :2]
        yaw = plan['yaw_ref']
        x_axis = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        y_axis = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
        offset = h['body_pos'][0, :2] - ref.home_center_xy
        p_nom = plan['center_xy_ref'] + offset[0] * x_axis + offset[1] * y_axis

        dx_before = ((p_before - p_nom) * x_axis).sum(dim=-1)
        dx_after = ((p_after - p_nom) * x_axis).sum(dim=-1)
        dy_before = ((p_before - p_nom) * y_axis).sum(dim=-1)
        dy_after = ((p_after - p_nom) * y_axis).sum(dim=-1)

        # Longitudinal displacement is unchanged; lateral deviation is scaled.
        check(dx_after, dx_before)
        check(dy_after, cfg.body_lateral_scale * dy_before)
        check(out['body_pos_ref'][:, 2], h['body_pos'][0, 2].expand(M))
        check(out['body_rot_ref'], raw['body_rot_ref'])
        check(out['feet_pos_ref'], plan['feet_pos_ref'])
        check(out['feet_rot_ref'], raw['feet_rot_ref'])

        before_history.append(p_before.cpu())
        after_history.append(p_after.cpu())
        nominal_history.append(p_nom.cpu())
        before_lateral.append(dy_before.cpu())
        after_lateral.append(dy_after.cpu())

        mpc.advance()
        planner.advance()
        cmd.advance()

    assert bool((planner.scheduler.current()['mode'] == ContactScheduler.STAND).all())

    history = {
        'before': torch.stack(before_history),
        'after': torch.stack(after_history),
        'nominal': torch.stack(nominal_history),
        'lateral_before': torch.stack(before_lateral),
        'lateral_after': torch.stack(after_lateral),
        'stop_tick': stop_tick,
    }
    print('PASS: MotionPlanner + LIPM-MPC + PoseReference, six gaits')
    return history


def plot_gait(cfg, history, gait):
    import numpy as np
    import matplotlib.pyplot as plt

    i = GAITS.index(gait)
    before = history['before'][:, i].numpy() * 1000
    after = history['after'][:, i].numpy() * 1000
    nominal = history['nominal'][:, i].numpy() * 1000
    lateral_before = history['lateral_before'][:, i].numpy() * 1000
    lateral_after = history['lateral_after'][:, i].numpy() * 1000
    t = (np.arange(len(before)) + 1) * cfg.control_dt
    stop_t = history['stop_tick'] * cfg.control_dt

    fig = plt.figure(
        num=f'Pose reference - {gait}',
        figsize=(15, 8), layout='constrained'
    )
    gs = fig.add_gridspec(3, 2, width_ratios=[1.4, 1.0])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_y = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_lat = fig.add_subplot(gs[2, 0], sharex=ax_x)
    ax_xy = fig.add_subplot(gs[:, 1])

    for dim, ax in enumerate((ax_x, ax_y)):
        ax.plot(t, before[:, dim], color='tab:blue', label='Before scaling')
        ax.plot(t, after[:, dim], color='tab:red', label='Body reference (0.5)')
        ax.plot(t, nominal[:, dim], 'k--', label='Command-based nominal')
        ax.set_ylabel(('X' if dim == 0 else 'Y') + ' [mm]')

    ax_lat.plot(t, lateral_before, color='tab:blue', label='Before scaling')
    ax_lat.plot(t, lateral_after, color='tab:red', label='After scaling')
    ax_lat.axhline(0, color='black', linestyle=':', alpha=0.5)
    ax_lat.set_ylabel('Lateral deviation [mm]')
    ax_lat.set_xlabel('Time [s]')

    for ax in (ax_x, ax_y, ax_lat):
        ax.axvline(stop_t, color='gray', linestyle=':')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)

    ax_x.tick_params(labelbottom=False)
    ax_y.tick_params(labelbottom=False)

    ax_xy.plot(before[:, 0], before[:, 1], color='tab:blue', label='Before scaling')
    ax_xy.plot(after[:, 0], after[:, 1], color='tab:red', label='Body reference (0.5)')
    ax_xy.plot(nominal[:, 0], nominal[:, 1], 'k--', label='Command-based nominal')

    points = np.vstack([before, after, nominal])
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    mid = (lo + hi) / 2.0
    span = max(30.0, float((hi - lo).max()) + 15.0)
    ax_xy.set_xlim(mid[0] - span/2, mid[0] + span/2)
    ax_xy.set_ylim(mid[1] - span/2, mid[1] + span/2)
    ax_xy.set_aspect('equal', adjustable='box')
    ax_xy.set_xlabel('X [mm]')
    ax_xy.set_ylabel('Y [mm]')
    ax_xy.set_title('Horizontal body position (XY)')
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc='best', fontsize=9)
    fig.suptitle(f'Body pose reference: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    args = parser.parse_args()

    cfg = BaselineConfig()
    model = mujoco.MjModel.from_xml_path(str(XML))
    kin = RobotKinematics(cfg, model)

    test_home(cfg, kin)
    test_lateral_scaling(cfg, kin)
    test_body_correction(cfg, kin)
    history = test_six_gaits(cfg, kin)
    print('ALL POSE REFERENCE TESTS PASSED')

    if not args.no_plot:
        import matplotlib.pyplot as plt
        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, history, gait)
        plt.show()


if __name__ == '__main__':
    main()