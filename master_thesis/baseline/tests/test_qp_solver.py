# Run numerical tests and benchmark:
# python -m master_thesis.baseline.tests.test_qp_solver
#
# Run tests without benchmark:
# python -m master_thesis.baseline.tests.test_qp_solver --no-benchmark
#
# Run on GPU (when CUDA is available):
# python -m master_thesis.baseline.tests.test_qp_solver --device cuda:0

import argparse
import time

import numpy as np
import osqp
import torch
from scipy.sparse import csc_matrix

from ..config import BaselineConfig
from ..qp_ik.qp_solver import BatchedQPSolver


def test_analytical(cfg, solver):
    N = 4
    H = torch.eye(16, device=cfg.device, dtype=cfg.dtype).repeat(N, 1, 1)
    g = torch.zeros((N, 16), device=cfg.device, dtype=cfg.dtype)
    C = torch.zeros((N, 10, 16), device=cfg.device, dtype=cfg.dtype)
    lo = torch.full((N, 10), -5.0, device=cfg.device, dtype=cfg.dtype)
    hi = -lo

    # Case 0: unconstrained minimizer.
    g[0, 6] = -1.5

    # Case 1: coupled equality and active upper joint bound.
    # v0 + v6 = 0, unconstrained joint solution = 10, upper bound = 5.
    C[1, 0, 0] = 1.0
    C[1, 0, 6] = 1.0
    g[1, 6] = -20.0

    # Case 2: coupled equality and active lower joint bound.
    C[2, 0, 0] = 1.0
    C[2, 0, 6] = 1.0
    g[2, 6] = 20.0

    # Case 3: equality without an active joint bound.
    C[3, 0, 0] = 1.0
    g[3, 0] = -2.0
    g[3, 6] = -2.0

    expected = torch.zeros_like(g)
    expected[0, 6] = 1.5
    expected[1, 0] = -5.0
    expected[1, 6] = 5.0
    expected[2, 0] = 5.0
    expected[2, 6] = -5.0
    expected[3, 6] = 2.0

    out = solver.solve(H, g, C, lo, hi)
    assert bool(out['success'].all())
    torch.testing.assert_close(
        out['velocity'], expected, atol=1e-8, rtol=1e-8
    )
    assert int(out['iterations'][0]) == 1
    assert int(out['iterations'][3]) == 1
    assert int(out['iterations'][1]) > 1
    assert int(out['iterations'][2]) > 1
    print('PASS: analytical solutions, upper/lower bounds and coupled equalities')


def make_random_problems(cfg, num_cases=1000):
    """Random positive-definite QPs with V8 dimensions.

    16 variables, 5 or 10 equality rows and 10 bounded joints.
    Inactive equality rows are padded with zeros.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(num_cases, 16, 16))
    H = A.transpose(0, 2, 1) @ A / 16.0
    H += 0.05 * np.eye(16)[None]

    # Different magnitudes create a mix of inactive and active bounds.
    scale = rng.choice([0.1, 1.0, 4.0, 8.0], size=num_cases)
    g = rng.normal(size=(num_cases, 16)) * scale[:, None]

    C = rng.normal(size=(num_cases, 10, 16))
    C[::2, 5:, :] = 0.0

    # Finite joint bounds with zero as a feasible initial velocity.
    lo = -rng.uniform(0.05, 5.0, size=(num_cases, 10))
    hi = rng.uniform(0.05, 5.0, size=(num_cases, 10))

    return tuple(torch.as_tensor(x, device=cfg.device, dtype=cfg.dtype)
                 for x in (H, g, C, lo, hi))


def osqp_reference(H, g, C, lo, hi):
    """Independent CPU solution used only for numerical validation."""
    active_rows = np.max(np.abs(C), axis=1) > 0
    C = C[active_rows]
    m = len(C)

    # Floating-base velocities are unbounded; constrain only 10 joints.
    S = np.eye(16)[6:]
    A = np.vstack([C, S])
    lower = np.r_[np.zeros(m), lo]
    upper = np.r_[np.zeros(m), hi]

    solver = osqp.OSQP()
    solver.setup(
        P=csc_matrix(np.triu(H)), q=g,
        A=csc_matrix(A), l=lower, u=upper,
        verbose=False, eps_abs=1e-9, eps_rel=1e-9,
        max_iter=10000, polishing=False
    )
    sol = solver.solve(raise_error=False)

    if sol.info.status_val not in (1, 2):
        raise RuntimeError(f'OSQP failed: {sol.info.status}')
    return sol.x.copy()


def test_random_qps(cfg, solver, problems):
    H, g, C, lo, hi = problems
    N = len(g)
    outputs = []

    # Solve in batches, preserving the same numerical algorithm.
    for start in range(0, N, 512):
        stop = min(start + 512, N)
        outputs.append(solver.solve(
            H[start:stop], g[start:stop], C[start:stop],
            lo[start:stop], hi[start:stop]
        ))

    out = {
        key: torch.cat([o[key] for o in outputs], dim=0)
        for key in outputs[0]
    }
    good_count = int(out['success'].sum().item())
    assert good_count == N, f'Only {good_count}/{N} QPs solved successfully'

    Hn, gn, Cn, lon, hin = [x.cpu().numpy() for x in problems]
    ref = np.stack([
        osqp_reference(Hn[i], gn[i], Cn[i], lon[i], hin[i])
        for i in range(N)
    ])

    actual = out['velocity'].cpu().numpy()
    np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=1e-6)

    def cost(x):
        return (
            0.5 * np.einsum('ni,nij,nj->n', x, Hn, x)
            + np.einsum('ni,ni->n', gn, x)
        )

    actual_cost = cost(actual)
    reference_cost = cost(ref)
    np.testing.assert_allclose(actual_cost, reference_cost, atol=1e-6, rtol=1e-7)

    max_error = np.max(np.abs(actual - ref))
    max_cost_error = np.max(np.abs(actual_cost - reference_cost))
    max_eq = float(out['equality_residual'].max())
    max_bound = float(out['bound_residual'].max())
    iterations = out['iterations'].cpu().numpy()

    print(f'PASS: {good_count}/{N} random QPs match OSQP')
    print(f'  Max solution error      : {max_error:.3e}')
    print(f'  Max objective error     : {max_cost_error:.3e}')
    print(f'  Max equality residual   : {max_eq:.3e}')
    print(f'  Max bound residual      : {max_bound:.3e}')
    print(f'  Direct KKT only         : {np.sum(iterations == 1)}/{N}')
    print(f'  Mean solve count        : {np.mean(iterations):.2f}')
    print(f'  Max solve count         : {np.max(iterations)}')


def test_infeasible_bounds(cfg, solver):
    H = torch.eye(16, device=cfg.device, dtype=cfg.dtype).repeat(2, 1, 1)
    g = torch.zeros((2, 16), device=cfg.device, dtype=cfg.dtype)
    C = torch.zeros((2, 10, 16), device=cfg.device, dtype=cfg.dtype)
    lo = torch.full((2, 10), -5.0, device=cfg.device, dtype=cfg.dtype)
    hi = -lo

    # Environment 0 has contradictory lower/upper bounds.
    lo[0, 0] = 1.0
    hi[0, 0] = -1.0

    out = solver.solve(H, g, C, lo, hi)
    assert not bool(out['success'][0])
    assert bool(out['success'][1])
    print('PASS: invalid bounds rejected without affecting other environments')


def synchronize(cfg):
    if torch.device(cfg.device).type == 'cuda':
        torch.cuda.synchronize(cfg.device)


def benchmark(cfg, solver, problems, batch_size, iterations=100):
    N = len(problems[1])
    rng = np.random.default_rng(123)
    batches = [
        torch.as_tensor(rng.choice(N, size=batch_size, replace=False),
                        device=cfg.device, dtype=torch.long)
        for _ in range(10)
    ]

    # Data selection is outside the timed region.
    inputs = [tuple(x[ids] for x in problems) for ids in batches]

    for i in range(10):
        solver.solve(*inputs[i])
    synchronize(cfg)

    timings = []
    counts = []

    for i in range(iterations):
        args = inputs[i % len(inputs)]
        synchronize(cfg)
        start = time.perf_counter()
        out = solver.solve(*args)
        synchronize(cfg)
        timings.append((time.perf_counter() - start) * 1000)

        assert bool(out['success'].all())
        counts.append(out['iterations'].cpu().numpy())

    counts = np.concatenate(counts)
    mean = np.mean(timings)
    print(f'BENCHMARK {batch_size} envs:')
    print(f'  Mean : {mean:.4f} ms per batch/tick')
    print(f'  P95  : {np.percentile(timings, 95):.4f} ms')
    print(f'  P99  : {np.percentile(timings, 99):.4f} ms')
    print(f'  Per-env amortized: {1000*mean/batch_size:.4f} us')
    print(f'  Mean / max solve count: {counts.mean():.2f} / {counts.max()}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)
    solver = BatchedQPSolver(cfg)

    test_analytical(cfg, solver)
    problems = make_random_problems(cfg)
    test_random_qps(cfg, solver, problems)
    test_infeasible_bounds(cfg, solver)
    print('ALL QP SOLVER TESTS PASSED')

    if not args.no_benchmark:
        print(f'Device: {cfg.device}; Torch CPU threads: {torch.get_num_threads()}')
        benchmark(cfg, solver, problems, 1)
        benchmark(cfg, solver, problems, 512)


if __name__ == '__main__':
    main()