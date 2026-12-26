# Run controller tests and full-loop benchmark:
# python -m master_thesis.baseline.tests.test_controller
#
# Run tests without benchmark:
# python -m master_thesis.baseline.tests.test_controller --no-benchmark
#
# Run on GPU:
# python -m master_thesis.baseline.tests.test_controller --device cuda:0

import argparse
import time

import mujoco
import numpy as np
import torch

from ..config import BaselineConfig, DEFAULT_SCENE_XML
from ..controller import BaselineController
from ..reference_frame import FrameTransform
from ..rotation_utils import quat_to_matrix
from ..planner.contact_scheduler import ContactScheduler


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


def nominal_step(controller, targets, **kwargs):
    """Offline nominal test with ideal zero-angle/gyro measurements."""
    gyro = torch.zeros_like(targets)

    return controller.step(
        targets,
        roll_pitch=gyro[:, :2],
        angular_velocity=gyro,
        **kwargs
    )


def test_six_gaits_and_stop(cfg, model):
    N = 6
    controller = BaselineController(cfg, model, N)
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)
    S = cfg.default_step_ticks
    stop_tick = 8*S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4*S + cfg.lipm_prediction_steps

    closing_seen = torch.zeros(N, dtype=torch.bool, device=cfg.device)
    step_count = torch.zeros(N, dtype=torch.long, device=cfg.device)
    max_eq = 0.0
    max_bound = 0.0

    for k in range(total_ticks):
        out = nominal_step(controller, targets if k < stop_tick else zero)
        assert bool(out['success'].all()), f'QP-IK failed at tick {k}'
        assert out['q_nom'].shape == (N, 17)
        assert out['joint_pos_ref'].shape == (N, 10)
        assert bool(torch.isfinite(out['q_nom']).all())

        check(out['joint_pos_ref'], out['q_nom'][:, 7:])
        # Returned references and committed states can be expressed
        # in different frames immediately after a completed step.
        old_frame = FrameTransform(
            out['frame_origin_world'], out['frame_yaw_world']
        )
        new_frame = controller.frame.world_transform()

        q_out_world = old_frame.configuration_to_old(out['q_nom'])
        q_current_world = new_frame.configuration_to_old(
            controller.ik.current()
        )
        check(q_current_world[:, :3], q_out_world[:, :3])
        check(quat_to_matrix(q_current_world[:, 3:7]),
              quat_to_matrix(q_out_world[:, 3:7]))
        check(q_current_world[:, 7:], q_out_world[:, 7:])

        check(new_frame.lipm_state_to_old(controller.mpc.current()),
              old_frame.lipm_state_to_old(out['mpc']['state_next']))

        check(new_frame.points_to_old(controller.planner.center_xy),
              old_frame.points_to_old(out['planner']['center_xy_ref']))
        check(controller.world_yaw(),
              old_frame.yaw_to_old(out['planner']['yaw_ref']))

        finished = out['step_finished']
        if bool(finished.any()):
            check(controller.planner.center_xy[finished],
                  torch.zeros_like(controller.planner.center_xy[finished]))
            check(controller.planner.yaw[finished],
                  torch.zeros_like(controller.planner.yaw[finished]))
        assert bool((out['tick'] == k).all())
        assert bool((controller.tick == k + 1).all())

        closing_seen |= out['planner']['phase']['closing_step']
        step_count += out['step_finished'].to(torch.long)
        max_eq = max(max_eq, float(out['ik']['equality_residual'].max()))
        max_bound = max(max_bound, float(out['ik']['bound_residual'].max()))

    final_phase = controller.planner.scheduler.current()
    assert bool((final_phase['mode'] == ContactScheduler.STAND).all())
    assert bool(final_phase['contact'].all())
    assert bool(closing_seen.all())
    assert max_eq <= cfg.qp_constraint_tol
    assert max_bound <= cfg.qp_constraint_tol

    print(f'PASS: {N*total_ticks} control ticks across six gaits and stop')
    print(f'  Completed steps: {step_count.tolist()}')
    print(f'  Max equality residual: {max_eq:.3e}')
    print(f'  Max joint-bound error: {max_bound:.3e}')


def test_step_finished(cfg, model):
    controller = BaselineController(cfg, model, 3)
    targets = tensor(cfg, [[0.04, 0.0, 0.0]] * 3)
    durations = torch.tensor([9, 10, 11], device=cfg.device, dtype=torch.long)

    for k in range(33):
        out = nominal_step(controller, targets, proposed_step_ticks=durations)
        assert bool(out['success'].all())

        expected = (k + 1) % durations == 0
        check(out['step_finished'], expected)
        check(out['planner']['phase']['step_ticks'], durations)
        check(out['planner']['phase']['local_tick'], k % durations)
        if bool(expected.any()):
            check(controller.planner.center_xy[expected],
                  torch.zeros_like(controller.planner.center_xy[expected]))
            check(controller.planner.yaw[expected],
                  torch.zeros_like(controller.planner.yaw[expected]))

    print('PASS: frame resets exactly at step boundaries for 9/10/11 ticks')


def test_partial_reset(cfg, model):
    controller = BaselineController(cfg, model, 2)
    targets = tensor(cfg, [[0.04, 0.0, 0.0], [0.0, 0.0, 0.60]])

    # Ensure both environments have already changed their frames.
    for _ in range(17):
        out = nominal_step(controller, targets)
        assert bool(out['success'].all())

    q_before = controller.ik.current()
    x_before = controller.mpc.current()
    center_before = controller.planner.center_xy.clone()
    yaw_before = controller.planner.yaw.clone()
    v_before = controller.command.current()
    tick_before = controller.tick.clone()
    origin_before = controller.frame.origin_world.clone()
    frame_yaw_before = controller.frame.yaw_world.clone()

    controller.reset(env_ids=[0])

    # Environment 0 returns to home while environment 1 remains unchanged.
    check(controller.ik.current()[0], controller.kinematics.q_home)
    check(controller.mpc.current()[0], controller.mpc.initial_state[0])
    check(controller.planner.center_xy[0], controller.planner.footstep.home_center_xy[0])
    check(controller.planner.yaw[0], tensor(cfg, 0.0))
    check(controller.command.current()[0], tensor(cfg, [0.0, 0.0, 0.0]))
    assert int(controller.tick[0]) == 0
    check(controller.frame.origin_world[0], tensor(cfg, [0.0, 0.0]))
    check(controller.frame.yaw_world[0], tensor(cfg, 0.0))

    check(controller.ik.current()[1], q_before[1])
    check(controller.mpc.current()[1], x_before[1])
    check(controller.planner.center_xy[1], center_before[1])
    check(controller.planner.yaw[1], yaw_before[1])
    check(controller.command.current()[1], v_before[1])
    check(controller.tick[1], tick_before[1])
    check(controller.frame.origin_world[1], origin_before[1])
    check(controller.frame.yaw_world[1], frame_yaw_before[1])
    print('PASS: independent controller reset')


def test_attitude_feedback(cfg, model):
    controller = BaselineController(cfg, model, 2)
    targets = tensor(cfg, [[0.0, 0.0, 0.0]] * 2)

    # Use small angles to avoid activating amplitude/rate limits.
    angles = tensor(cfg, [[0.004, -0.003], [-0.005, 0.002]])
    gyro = torch.zeros_like(targets)
    kp = tensor(cfg, [[0.5, 0.75], [1.25, 0.2]])
    kd = tensor(cfg, [[0.02, 0.03], [0.04, 0.01]])
    residual = tensor(cfg, [[0.001, -0.001], [0.002, 0.001]])

    out = controller.step(
        targets,
        roll_pitch=angles,
        angular_velocity=gyro,
        attitude_kp=kp,
        attitude_kd=kd,
        attitude_residual=residual
    )
    assert bool(out['success'].all())

    # Independent analytical expectation: zero gyro/filter at reset.
    expected = -kp * angles + residual
    check(out['roll_pitch_ref'], expected)

    # Recover Euler ZYX angles from the actual QP-IK orientation reference.
    R = out['pose']['body_rot_ref']
    actual = torch.stack([
        torch.atan2(R[:, 2, 1], R[:, 2, 2]),
        torch.asin(-R[:, 2, 0]),
    ], dim=-1)
    check(actual, expected)

    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    check(yaw, out['planner']['yaw_ref'])

    # Populate derivative filter state, then reset one environment.
    gyro = tensor(cfg, [[0.03, -0.02, 0.01],
                        [-0.01, 0.04, -0.02]])
    out = controller.step(
        targets,
        roll_pitch=angles,
        angular_velocity=gyro,
        attitude_kp=kp,
        attitude_kd=kd,
        attitude_residual=residual
    )
    assert bool(out['success'].all())

    ref_before = controller.attitude_pd.reference.clone()
    rate_before = controller.attitude_pd.filtered_rate.clone()

    controller.reset([0])

    check(controller.attitude_pd.reference[0],
          torch.zeros_like(ref_before[0]))
    check(controller.attitude_pd.filtered_rate[0],
          torch.zeros_like(rate_before[0]))

    check(controller.attitude_pd.reference[1], ref_before[1])
    check(controller.attitude_pd.filtered_rate[1], rate_before[1])

    print('PASS: attitude PD, RL corrections, QP-IK reference and independent reset')


def sync(cfg):
    if torch.device(cfg.device).type == 'cuda':
        torch.cuda.synchronize(cfg.device)


def benchmark(cfg, model, num_envs, iterations=50):
    controller = BaselineController(cfg, model, num_envs)
    ids = torch.arange(num_envs, device=cfg.device) % 6
    targets = gait_targets(cfg)[ids]

    # Optional CPU timing of each major module for bottleneck diagnosis.
    profile = torch.device(cfg.device).type == 'cpu'
    timings_by_module = {}

    def instrument(obj, method, label):
        original = getattr(obj, method)
        samples = []
        timings_by_module[label] = samples

        def timed(*args, **kwargs):
            t = time.perf_counter()
            result = original(*args, **kwargs)
            samples.append((time.perf_counter() - t) * 1000)
            return result
        setattr(obj, method, timed)

    # Warm up the control modules.
    for _ in range(10):
        out = nominal_step(controller, targets)
        assert bool(out['success'].all())

    if profile:
        instrument(controller.attitude_pd, 'step', 'Attitude PD')
        instrument(controller.planner, 'update', 'Planner')
        instrument(controller.mpc, 'update', 'LIPM-MPC')
        instrument(controller.pose_reference, 'compute', 'Pose reference')
        instrument(controller.ik, 'update', 'Weighted QP-IK')
        instrument(controller, '_rebase_completed_steps', 'Frame rebase')

    samples = []
    for _ in range(iterations):
        sync(cfg)
        start = time.perf_counter()
        out = nominal_step(controller, targets)
        sync(cfg)
        samples.append((time.perf_counter() - start) * 1000)
        assert bool(out['success'].all())

    print(f'BENCHMARK full controller, {num_envs} envs:')
    print(f'  Mean : {np.mean(samples):.4f} ms per batch/tick')
    print(f'  P95  : {np.percentile(samples, 95):.4f} ms')
    print(f'  P99  : {np.percentile(samples, 99):.4f} ms')
    if profile:
        print('  Approximate module mean times:')
        for name, values in timings_by_module.items():
            print(f'    {name:17s}: {np.mean(values):.4f} ms')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--benchmark-ticks', type=int, default=50)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)
    model = mujoco.MjModel.from_xml_path(str(XML))

    test_six_gaits_and_stop(cfg, model)
    test_step_finished(cfg, model)
    test_partial_reset(cfg, model)
    test_attitude_feedback(cfg, model)
    print('ALL CONTROLLER TESTS PASSED')

    if not args.no_benchmark:
        print(f'Device: {cfg.device}; Torch CPU threads: {torch.get_num_threads()}')
        benchmark(cfg, model, 1, args.benchmark_ticks)
        benchmark(cfg, model, 512, args.benchmark_ticks)


if __name__ == '__main__':
    main()