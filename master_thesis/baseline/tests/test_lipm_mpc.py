# Run tests, benchmark and display all six gaits:
# python -m master_thesis.baseline.tests.test_lipm_mpc
#
# Select one gait:
# python -m master_thesis.baseline.tests.test_lipm_mpc --gait yaw-left
#
# Run without plots:
# python -m master_thesis.baseline.tests.test_lipm_mpc --no-plot
#
# Run without benchmark:
# python -m master_thesis.baseline.tests.test_lipm_mpc --no-benchmark

import argparse
import time
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.motion_planner import MotionPlanner
from ..lipm_mpc import LIPMMPC


HOME = [[0.0, 0.065, 0.0], [0.0, -0.065, 0.0]]
GAITS = (
    'forward', 'backward', 'side-left',
    'side-right', 'yaw-left', 'yaw-right'
)


def tensor(cfg, values):
    return torch.tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected, atol=1e-9, rtol=1e-9):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def gait_targets(cfg):
    return tensor(cfg, [
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ])


def analytical_rollout(cfg, x0, U):
    """Independent scalar equations for constant jerk over each interval.

    x0: [batch, 3]
    U:  [batch, N]
    returns: [batch, N, 3]
    """
    T = cfg.control_dt
    p, v, a = x0.unbind(dim=-1)
    states = []

    for k in range(U.shape[1]):
        u = U[:, k]
        p_next = p + T*v + 0.5*T**2*a + T**3*u/6.0
        v_next = v + T*a + 0.5*T**2*u
        a_next = a + T*u
        p, v, a = p_next, v_next, a_next
        states.append(torch.stack([p, v, a], dim=-1))

    return torch.stack(states, dim=1)


def test_equilibrium(cfg):
    mpc = LIPMMPC(cfg)
    H = cfg.lipm_prediction_steps
    ref = torch.zeros((1, H + 1, 2), device=cfg.device, dtype=cfg.dtype)

    out = mpc.update(ref, ref, return_prediction=True)
    check(out['jerk'], torch.zeros_like(out['jerk']))
    check(out['state_preview'], torch.zeros_like(out['state_preview']))
    mpc.advance()
    check(mpc.current(), torch.zeros_like(mpc.current()))
    print('PASS: static LIPM equilibrium')


def test_direct_solution_and_fast_mode(cfg):
    N = cfg.lipm_prediction_steps
    M = 8
    rng = torch.Generator(device=cfg.device).manual_seed(42)
    x0 = torch.randn((M, 2, 3), generator=rng,
                     device=cfg.device, dtype=cfg.dtype) * 0.04
    z = torch.randn((M, N + 1, 2), generator=rng,
                    device=cfg.device, dtype=cfg.dtype) * 0.05
    v = torch.randn((M, N + 1, 2), generator=rng,
                    device=cfg.device, dtype=cfg.dtype) * 0.05

    # Construct the prediction matrices independently using unit jerk inputs.
    eye = torch.eye(N, device=cfg.device, dtype=cfg.dtype)
    zero_state = torch.zeros((N, 3), device=cfg.device, dtype=cfg.dtype)
    response = analytical_rollout(cfg, zero_state, eye)
    hg = cfg.lipm_com_height / cfg.gravity

    Gz = (response[:, :, 0] - hg * response[:, :, 2]).T
    Gv = response[:, :, 1].T

    # Free response when all future jerks are zero.
    x_flat = x0.reshape(M * 2, 3)
    free = analytical_rollout(
        cfg, x_flat,
        torch.zeros((M * 2, N), device=cfg.device, dtype=cfg.dtype)
    )
    z_free = free[:, :, 0] - hg * free[:, :, 2]
    v_free = free[:, :, 1]

    z_ref = z[:, 1:].transpose(1, 2).reshape(M * 2, N)
    v_ref = v[:, 1:].transpose(1, 2).reshape(M * 2, N)

    wz = cfg.lipm_zmp_weight ** 0.5
    wv = cfg.lipm_velocity_weight ** 0.5
    wu = cfg.lipm_jerk_weight ** 0.5

    # Independent augmented least-squares problem.
    D = torch.cat([wz * Gz, wv * Gv, wu * eye], dim=0)
    b = torch.cat([
        wz * (z_ref - z_free),
        wv * (v_ref - v_free),
        torch.zeros_like(z_ref),
    ], dim=1)

    expected_U = torch.linalg.lstsq(D, b.T).solution.T

    full = LIPMMPC(cfg, num_envs=M)
    fast = LIPMMPC(cfg, num_envs=M)
    full.x = x0.clone()
    fast.x = x0.clone()

    a = full.update(z, v, return_prediction=True)
    b = fast.update(z, v, return_prediction=False)
    actual_U = a['jerk_preview'].transpose(1, 2).reshape(M * 2, N)

    # Compare the precomputed gain with an independent solver.
    check(actual_U, expected_U, atol=1e-7, rtol=1e-8)

    expected_states = analytical_rollout(cfg, x_flat, expected_U)
    expected_states = expected_states.reshape(M, 2, N, 3).transpose(1, 2)
    check(a['state_preview'][:, 1:], expected_states, atol=1e-8, rtol=1e-8)

    check(a['state_next'], a['state_preview'][:, 1])
    check(a['jerk'], b['jerk'])
    check(a['state_next'], b['state_next'])

    expected_zmp = (
        a['state_preview'][:, :, :, 0]
        - hg * a['state_preview'][:, :, :, 2]
    )
    check(a['zmp_prediction'], expected_zmp)

    # State changes only after advancing one control tick.
    check(full.current(), x0)
    full.advance()
    fast.advance()
    check(full.current(), a['state_next'])
    check(fast.current(), full.current())

    max_error = (actual_U - expected_U).abs().max().item()
    print(f'PASS: independent least-squares solution; max jerk error = {max_error:.3e}')
    print('PASS: fast/full mode equivalence and state propagation')


def test_partial_reset(cfg):
    M = 2
    N = cfg.lipm_prediction_steps
    mpc = LIPMMPC(cfg, num_envs=M)
    z = torch.full((M, N + 1, 2), 0.02,
                   device=cfg.device, dtype=cfg.dtype)
    v = torch.zeros_like(z)

    mpc.update(z, v)
    mpc.advance()
    before = mpc.current()
    mpc.reset(env_ids=[0], com_xy=[[0.003, -0.002]])
    after = mpc.current()
    expected = tensor(cfg, [[0.003, 0.0, 0.0], [-0.002, 0.0, 0.0]])
    check(after[0], expected)
    check(after[1], before[1])
    print('PASS: independent MPC reset')


def test_six_gaits(cfg):
    M = 6
    H = cfg.lipm_prediction_steps
    S = cfg.default_step_ticks
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)

    cmd = VelocityCommand(cfg, M)
    planner = MotionPlanner(cfg, HOME, M)
    mpc = LIPMMPC(cfg, num_envs=M)

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 10 * S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4*S + H

    states = []
    jerks = []
    zmp_refs = []
    zmp_preds = []
    velocity_refs = []
    previous_next = None
    closing_seen = torch.zeros(M, dtype=torch.bool, device=cfg.device)

    for k in range(total_ticks):
        cmd.set_target(targets if start_tick <= k < stop_tick else zero)
        plan = planner.update(cmd, prediction_ticks=H)
        x = mpc.current()

        if previous_next is not None:
            check(x, previous_next)

        out = mpc.update(
            plan['zmp_preview'],
            plan['velocity_xy_preview']
        )
        previous_next = out['state_next'].clone()

        # Record all quantities consistently at the current tick k.
        states.append(x.cpu())
        jerks.append(out['jerk'].cpu())
        zmp_refs.append(plan['p_zmp_ref'].cpu())
        zmp_preds.append((x @ mpc.C_zmp).cpu())
        velocity_refs.append(plan['velocity_xy_preview'][:, 0].cpu())
        closing_seen |= plan['phase']['closing_step']

        mpc.advance()
        planner.advance()
        cmd.advance()

    assert bool(closing_seen.all())
    assert bool((planner.scheduler.current()['mode'] == ContactScheduler.STAND).all())

    history = {
        'state': torch.stack(states),
        'jerk': torch.stack(jerks),
        'zmp_ref': torch.stack(zmp_refs),
        'zmp_pred': torch.stack(zmp_preds),
        'velocity_ref': torch.stack(velocity_refs),
        'stop_tick': stop_tick,
    }

    for name in ('state', 'jerk', 'zmp_ref', 'zmp_pred', 'velocity_ref'):
        assert bool(torch.isfinite(history[name]).all())

    print('PASS: MotionPlanner + LIPM-MPC, six gaits and stop')
    return history


def benchmark(cfg, num_envs, iterations=200):
    N = cfg.lipm_prediction_steps
    mpc = LIPMMPC(cfg, num_envs=num_envs)
    z = torch.zeros((num_envs, N + 1, 2),
                    device=cfg.device, dtype=cfg.dtype)
    v = torch.zeros_like(z)

    for full in (False, True):
        for _ in range(20):
            mpc.update(z, v, return_prediction=full)
            mpc.advance()

        if torch.device(cfg.device).type == 'cuda':
            torch.cuda.synchronize(cfg.device)
        begin = time.perf_counter()

        for _ in range(iterations):
            mpc.update(z, v, return_prediction=full)
            mpc.advance()

        if torch.device(cfg.device).type == 'cuda':
            torch.cuda.synchronize(cfg.device)
        elapsed = time.perf_counter() - begin
        ms = 1000 * elapsed / iterations
        mode = 'Full' if full else 'Fast'
        print(f'BENCHMARK {mode:4s}: {num_envs:3d} envs, '
              f'{ms:.4f} ms per batch/tick, '
              f'{1000*ms/num_envs:.4f} us per env (amortized)')


def plot_gait(cfg, history, gait):
    import numpy as np
    import matplotlib.pyplot as plt

    i = GAITS.index(gait)
    state = history['state'][:, i].numpy()
    jerk = history['jerk'][:, i].numpy()
    zmp_ref = history['zmp_ref'][:, i].numpy()
    zmp_pred = history['zmp_pred'][:, i].numpy()
    velocity_ref = history['velocity_ref'][:, i].numpy()
    t = np.arange(len(state)) * cfg.control_dt
    stop_time = history['stop_tick'] * cfg.control_dt

    fig, axes = plt.subplots(
        4, 2, figsize=(15, 10), sharex=True,
        num=f'LIPM-MPC - {gait}', layout='constrained'
    )

    for j, name in enumerate(('X', 'Y')):
        # CoM position and ZMP.
        axes[0, j].plot(t, state[:, j, 0]*1000,
                        color='tab:blue', label='CoM position')
        axes[0, j].plot(t, zmp_ref[:, j]*1000,
                        'r--', label='ZMP reference')
        axes[0, j].plot(t, zmp_pred[:, j]*1000,
                        color='tab:green', label='LIPM ZMP')
        axes[0, j].set_ylabel('Position [mm]')
        axes[0, j].set_title(f'{name} direction')

        # CoM velocity and reference velocity.
        axes[1, j].plot(t, state[:, j, 1]*1000,
                        color='tab:blue', label='CoM velocity')
        axes[1, j].plot(t, velocity_ref[:, j]*1000,
                        'r--', label='Velocity reference')
        axes[1, j].set_ylabel('Velocity [mm/s]')

        axes[2, j].plot(t, state[:, j, 2],
                        color='tab:blue', label='CoM acceleration')
        axes[2, j].set_ylabel('Acceleration [m/s²]')

        axes[3, j].plot(t, jerk[:, j],
                        color='tab:purple', label='Optimal jerk')
        axes[3, j].set_ylabel('Jerk [m/s³]')
        axes[3, j].set_xlabel('Time [s]')

        for ax in axes[:, j]:
            ax.axvline(stop_time, color='black', linestyle=':', alpha=0.7)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=8)

    fig.suptitle(f'LIPM-MPC: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)
    test_equilibrium(cfg)
    test_direct_solution_and_fast_mode(cfg)
    test_partial_reset(cfg)
    history = test_six_gaits(cfg)
    print('ALL LIPM-MPC TESTS PASSED')

    if not args.no_benchmark:
        print(f'Device: {cfg.device}; Torch CPU threads: {torch.get_num_threads()}')
        benchmark(cfg, 1)
        benchmark(cfg, 512)

    if not args.no_plot:
        import matplotlib.pyplot as plt
        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, history, gait)
        plt.show()


if __name__ == '__main__':
    main()