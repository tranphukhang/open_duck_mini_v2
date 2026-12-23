# Run Integrated Weighted QP-IK tests, benchmark and six figures:
# python -m master_thesis.baseline.tests.test_weighted_qp_ik
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_weighted_qp_ik --no-plot
#
# Run without benchmark:
# python -m master_thesis.baseline.tests.test_weighted_qp_ik --no-benchmark

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import osqp
import torch
from scipy.sparse import csc_matrix
from scipy.spatial.transform import Rotation

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.motion_planner import MotionPlanner
from ..lipm_mpc import LIPMMPC
from ..kinematics import RobotKinematics
from ..pose_reference import PoseReference
from ..qp_ik.weighted_qp_ik import WeightedQPIK


ROOT = Path(__file__).resolve().parents[3]
XML = ROOT / 'xmls' / 'scene_flat_terrian_v7.xml'
GAITS = (
    'forward', 'backward', 'side-left',
    'side-right', 'yaw-left', 'yaw-right'
)
JOINT_LABELS = ('Hip yaw', 'Hip roll', 'Hip pitch', 'Knee', 'Ankle')


def tensor(cfg, values):
    return torch.as_tensor(values, device=cfg.device, dtype=cfg.dtype)


def gait_targets(cfg):
    return tensor(cfg, [
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ])


def oracle_problem(cfg, model, data, kin, q, prev, pose, contact):
    """Independent QP construction using MuJoCo and SciPy."""
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)

    dt = cfg.control_dt
    smooth = cfg.ik_velocity_smooth_weight
    H = np.eye(16) * smooth
    g = -smooth * prev.copy()
    C = np.zeros((10, 16))
    jp = np.zeros((3, 16))
    jr = np.zeros((3, 16))

    def add_task(J, target, weights):
        nonlocal H, g
        w = np.asarray(weights)
        H += J.T @ (w[:, None] * J)
        g -= J.T @ (w * target)

    # Body tasks, expressed in the planning frame.
    mujoco.mj_jacBody(model, data, jp, jr, kin.base_id)
    Rb = data.xmat[kin.base_id].reshape(3, 3)
    ep = pose['body_pos_ref'] - data.xpos[kin.base_id]
    eR = Rotation.from_matrix(pose['body_rot_ref'] @ Rb.T).as_rotvec()
    add_task(jp, ep/dt, cfg.ik_body_position_weights)
    add_task(jr, eR/dt, cfg.ik_body_orientation_weights)

    for i, site_id in enumerate(kin.site_ids):
        R = data.site_xmat[site_id].reshape(3, 3)
        pf = data.site_xpos[site_id]

        if contact[i]:
            # Line-contact equality constraints at the offset foot site.
            delta = cfg.contact_line_lateral_offset if i == 0 else -cfg.contact_line_lateral_offset
            p_line = pf + R[:, 1] * delta
            body_id = int(model.site_bodyid[site_id])
            mujoco.mj_jac(model, data, jp, jr, p_line, body_id)
            C[5*i:5*i+5] = np.vstack([jp, (R.T @ jr)[1:]])
        else:
            # Swing position in the planning frame; orientation in local foot frame.
            mujoco.mj_jacSite(model, data, jp, jr, site_id)
            ep = pose['feet_pos_ref'][i] - pf
            eR = Rotation.from_matrix(pose['feet_rot_ref'][i] @ R.T).as_rotvec()
            add_task(jp, ep/dt, cfg.ik_swing_position_weights)
            add_task(R.T @ jr, R.T @ eR/dt, cfg.ik_swing_orientation_weights)

    H = 0.5 * (H + H.T)
    ranges = model.jnt_range[kin.joint_ids]
    vmax = cfg.ik_max_joint_speed
    lo = np.maximum(-vmax, (ranges[:, 0] - q[7:])/dt)
    hi = np.minimum(+vmax, (ranges[:, 1] - q[7:])/dt)
    return H, g, C, lo, hi


class OSQPOracle:
    """Independent CPU QP solver, used only by the test."""
    def __init__(self):
        self.cache = {}

    @staticmethod
    def sparse_pattern(values, mask):
        i, j = np.where(mask)
        A = csc_matrix((np.ones(len(i)), (i, j)), shape=values.shape)
        rows = A.indices.copy()
        cols = np.repeat(np.arange(A.shape[1]), np.diff(A.indptr))
        A.data[:] = values[rows, cols]
        return A, rows, cols

    def solve(self, H, g, C, lo, hi):
        # Remove redundant equality rows using SVD.
        _, s, Vt = np.linalg.svd(C, full_matrices=False)
        rank = int(np.sum(s > max(C.shape)*np.finfo(float).eps*s[0]))
        Ceq = Vt[:rank]

        # Fixed sparse structure for each equality rank.
        A = np.vstack([Ceq, np.eye(16)[6:]])
        l = np.r_[np.zeros(rank), lo]
        u = np.r_[np.zeros(rank), hi]

        if rank not in self.cache:
            P, pr, pc = self.sparse_pattern(H, np.triu(np.ones((16, 16), bool)))
            mask = np.vstack([np.ones((rank, 16), bool), np.eye(16, dtype=bool)[6:]])
            As, ar, ac = self.sparse_pattern(A, mask)
            solver = osqp.OSQP()
            solver.setup(P=P, q=g, A=As, l=l, u=u,
                         eps_abs=1e-8, eps_rel=1e-8, max_iter=6000,
                         verbose=False, polishing=False, warm_starting=True)
            self.cache[rank] = solver, pr, pc, ar, ac
        else:
            solver, pr, pc, ar, ac = self.cache[rank]
            solver.update(Px=H[pr, pc], q=g, Ax=A[ar, ac], l=l, u=u)

        result = solver.solve(raise_error=False)
        if result.info.status_val not in (1, 2):
            raise RuntimeError(f'OSQP failed: {result.info.status}')
        return result.x.copy()


def test_six_gaits(cfg, model, kin):
    M = 6
    HORIZON = cfg.lipm_prediction_steps
    S = cfg.default_step_ticks
    targets = gait_targets(cfg)
    zero = torch.zeros_like(targets)
    home = kin.home()

    cmd = VelocityCommand(cfg, M)
    planner = MotionPlanner(cfg, home['feet_pos'][0], M,
                            home_yaw=home['feet_yaw'][0])
    mpc = LIPMMPC(cfg, home['com_pos'][0, :2], M)
    pose_builder = PoseReference(cfg, kin)
    ik = WeightedQPIK(cfg, kin, M)
    data = mujoco.MjData(model)
    oracles = [OSQPOracle() for _ in range(M)]

    start_tick = cfg.stand_ticks
    stop_tick = start_tick + 8*S + 3
    total_ticks = stop_tick + cfg.ramp_ticks + 4*S + HORIZON

    joints = []
    joint_velocity_errors = []
    joint_position_errors = []
    eq_history = []
    bound_history = []
    max_matrix_error = 0.0
    max_v_error = 0.0
    max_q_error = 0.0
    max_integration_error = 0.0
    max_eq = 0.0
    max_bound = 0.0
    benchmark_frame = None

    for k in range(total_ticks):
        cmd.set_target(targets if start_tick <= k < stop_tick else zero)
        plan = planner.update(cmd, HORIZON)
        motion = mpc.update(plan['zmp_preview'], plan['velocity_xy_preview'])
        pose = pose_builder.compute(
            motion['com_xy_ref'], plan['center_xy_ref'], plan['yaw_ref'],
            plan['feet_pos_ref'], plan['feet_yaw_ref']
        )
        contact = plan['phase']['contact']
        q = ik.current()
        prev = ik.prev_velocity.clone()

        if k == start_tick + 2*S + 5:
            benchmark_frame = (
                q.clone(), prev.clone(),
                {name: value.clone() for name, value in pose.items()},
                contact.clone()
            )

        problem = ik.build_problem(pose, contact)
        out = ik.update(pose, contact)
        assert bool(out['success'].all()), f'Hybrid QP failed at tick {k}'

        # Compare the independent and implementation QP matrices.
        qn = q.cpu().numpy()
        pn = prev.cpu().numpy()
        pose_np = {name: value.cpu().numpy() for name, value in pose.items()}
        cn = contact.cpu().numpy()
        pn_impl = {name: value.cpu().numpy() for name, value in problem.items()}
        actual_v = out['generalized_velocity'].cpu().numpy()
        actual_q = out['q_next'].cpu().numpy()
        v_errors = np.zeros(M)
        q_errors = np.zeros(M)

        for i in range(M):
            p_i = {name: value[i] for name, value in pose_np.items()}
            ref = oracle_problem(cfg, model, data, kin, qn[i], pn[i], p_i, cn[i])

            for name, expected in zip(('H', 'g', 'C', 'lower', 'upper'), ref):
                actual = pn_impl[name][i]
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)
                max_matrix_error = max(max_matrix_error, np.max(np.abs(actual-expected)))

            oracle_v = oracles[i].solve(*ref)
            max_v_error = max(max_v_error, float(np.max(np.abs(actual_v[i]-oracle_v))))
            v_errors[i] = np.max(np.abs(actual_v[i, 6:] - oracle_v[6:]))

            # Compare Torch integration with MuJoCo integration using identical v.
            integrated = qn[i].copy()
            mujoco.mj_integratePos(model, integrated, actual_v[i], cfg.control_dt)
            integrated[7:] = np.clip(integrated[7:],
                                     kin.joint_lower.cpu().numpy(),
                                     kin.joint_upper.cpu().numpy())
            max_integration_error = max(max_integration_error,
                                        float(np.max(np.abs(integrated-actual_q[i]))))
            np.testing.assert_allclose(actual_q[i], integrated, atol=1e-10, rtol=1e-10)

            # Compare next nominal configurations computed by the two solvers.
            expected_q = qn[i].copy()
            mujoco.mj_integratePos(model, expected_q, oracle_v, cfg.control_dt)
            expected_q[7:] = np.clip(expected_q[7:],
                                     kin.joint_lower.cpu().numpy(),
                                     kin.joint_upper.cpu().numpy())
            max_q_error = max(max_q_error, float(np.max(np.abs(actual_q[i]-expected_q))))
            q_errors[i] = np.max(np.abs(actual_q[i, 7:]-expected_q[7:]))

        max_eq = max(max_eq, float(out['equality_residual'].max()))
        max_bound = max(max_bound, float(out['bound_residual'].max()))
        assert bool((out['q_next'][:, 7:] >= kin.joint_lower - 1e-10).all())
        assert bool((out['q_next'][:, 7:] <= kin.joint_upper + 1e-10).all())

        joints.append(actual_q[:, 7:].copy())
        joint_velocity_errors.append(v_errors)
        joint_position_errors.append(q_errors)
        eq_history.append(out['equality_residual'].cpu().numpy().copy())
        bound_history.append(out['bound_residual'].cpu().numpy().copy())

        ik.advance()
        torch.testing.assert_close(ik.current(), out['q_next'])
        mpc.advance()
        planner.advance()
        cmd.advance()

    assert bool((planner.scheduler.current()['mode'] == ContactScheduler.STAND).all())
    assert max_v_error < 1e-3
    assert max_q_error < 2e-5
    assert max_eq <= cfg.qp_constraint_tol
    assert max_bound <= cfg.qp_constraint_tol

    print(f'PASS: {M*total_ticks} QPs of six gaits and stop')
    print(f'  Max QP matrix error    : {max_matrix_error:.3e}')
    print(f'  Max velocity error     : {max_v_error:.3e}')
    print(f'  Max q(k+1) error       : {max_q_error:.3e}')
    print(f'  Max integration error  : {max_integration_error:.3e}')
    print(f'  Max equality residual  : {max_eq:.3e}')
    print(f'  Max joint-bound error  : {max_bound:.3e}')

    return {
        'joints': np.stack(joints),
        'velocity_error': np.stack(joint_velocity_errors),
        'position_error': np.stack(joint_position_errors),
        'eq': np.stack(eq_history),
        'bound': np.stack(bound_history),
        'stop_tick': stop_tick,
    }, benchmark_frame


def test_failed_solution(cfg, kin):
    ik = WeightedQPIK(cfg, kin, 2)
    home = kin.home()

    # Place one nominal joint far outside its range deliberately.
    # The bounds cannot be satisfied within a single control interval.
    ik.q[0, 7] = kin.joint_upper[0] + 0.2
    before = ik.current()

    pose = {
        'body_pos_ref': home['body_pos'].expand(2, -1),
        'body_rot_ref': home['body_rot'].expand(2, -1, -1),
        'feet_pos_ref': home['feet_pos'].expand(2, -1, -1),
        'feet_rot_ref': home['feet_rot'].expand(2, -1, -1, -1),
    }
    out = ik.update(pose, [[True, True], [True, True]])
    assert not bool(out['success'][0])
    assert bool(out['success'][1])

    torch.testing.assert_close(out['q_next'][0], before[0])
    torch.testing.assert_close(out['generalized_velocity'][0], torch.zeros_like(out['generalized_velocity'][0]))
    ik.advance()
    ik.reset(env_ids=[0])
    torch.testing.assert_close(ik.current()[0], kin.q_home)
    torch.testing.assert_close(ik.current()[1], before[1])
    print('PASS: failed QP holds nominal configuration; independent reset')


def synchronize(cfg):
    if torch.device(cfg.device).type == 'cuda':
        torch.cuda.synchronize(cfg.device)


def benchmark(cfg, kin, frame, num_envs, iterations=100):
    ik = WeightedQPIK(cfg, kin, num_envs)
    q, prev, pose, contact = frame
    ids = torch.arange(num_envs, device=cfg.device) % len(q)
    q0, v0 = q[ids], prev[ids]
    pose = {name: value[ids] for name, value in pose.items()}
    contact = contact[ids]

    timings = []
    for i in range(iterations + 10):
        # All repetitions use identical input states, not drifting targets.
        ik.q = q0.clone()
        ik.prev_velocity = v0.clone()
        synchronize(cfg)
        start = time.perf_counter()
        out = ik.update(pose, contact)
        ik.advance()
        synchronize(cfg)
        elapsed = (time.perf_counter() - start) * 1000
        assert bool(out['success'].all())
        if i >= 10:
            timings.append(elapsed)

    print(f'BENCHMARK full Weighted QP-IK, {num_envs} envs:')
    print(f'  Mean : {np.mean(timings):.4f} ms per batch/tick')
    print(f'  P95  : {np.percentile(timings, 95):.4f} ms')
    print(f'  P99  : {np.percentile(timings, 99):.4f} ms')


def plot_gait(cfg, history, gait):
    import matplotlib.pyplot as plt

    i = GAITS.index(gait)
    q = np.rad2deg(history['joints'][:, i])
    t = (np.arange(len(q)) + 1) * cfg.control_dt
    stop_time = history['stop_tick'] * cfg.control_dt

    fig, axes = plt.subplots(
        4, 1, figsize=(13, 10), sharex=True,
        num=f'Weighted QP-IK - {gait}', layout='constrained'
    )

    for j, label in enumerate(JOINT_LABELS):
        axes[0].plot(t, q[:, j], label=label)
        axes[1].plot(t, q[:, j+5], label=label)
    axes[0].set_ylabel('Left joints [deg]')
    axes[1].set_ylabel('Right joints [deg]')

    axes[2].semilogy(
        t, np.maximum(history['velocity_error'][:, i], 1e-16),
        label='Joint velocity error vs OSQP'
    )
    axes[2].set_ylabel('Error [rad/s]')

    axes[3].semilogy(t, np.maximum(history['eq'][:, i], 1e-16),
                    label='Equality residual')
    axes[3].semilogy(t, np.maximum(history['bound'][:, i], 1e-16),
                    label='Bound residual')
    axes[3].axhline(cfg.qp_constraint_tol, color='red', linestyle=':', label='Tolerance')
    axes[3].set_ylabel('Residual')
    axes[3].set_xlabel('Time [s]')

    for ax in axes:
        ax.axvline(stop_time, color='gray', linestyle='--')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', ncol=3, fontsize=9)
    fig.suptitle(f'Weighted QP-IK: {gait}', fontsize=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--gait', choices=GAITS, default=None)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)
    model = mujoco.MjModel.from_xml_path(str(XML))
    kin = RobotKinematics(cfg, model)

    history, frame = test_six_gaits(cfg, model, kin)
    test_failed_solution(cfg, kin)
    print('ALL WEIGHTED QP-IK TESTS PASSED')

    if not args.no_benchmark:
        print(f'Device: {cfg.device}; Torch CPU threads: {torch.get_num_threads()}')
        benchmark(cfg, kin, frame, 1)
        benchmark(cfg, kin, frame, 512)

    if not args.no_plot:
        import matplotlib.pyplot as plt
        gaits = GAITS if args.gait is None else [args.gait]
        for gait in gaits:
            plot_gait(cfg, history, gait)
        plt.show()


if __name__ == '__main__':
    main()