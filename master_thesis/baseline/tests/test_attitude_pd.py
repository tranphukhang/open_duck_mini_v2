# Run attitude PD tests:
# python -m master_thesis.baseline.tests.test_attitude_pd
#
# Run on GPU:
# python -m master_thesis.baseline.tests.test_attitude_pd --device cuda:0

import argparse
import math

import torch

from ..config import BaselineConfig
from ..attitude_pd import AttitudePD


def tensor(cfg, values):
    return torch.tensor(
        values, device=cfg.device, dtype=cfg.dtype
    )


def check(actual, expected, atol=1e-10, rtol=1e-10):
    torch.testing.assert_close(
        actual, expected, atol=atol, rtol=rtol
    )


def test_euler_rates(cfg):
    # Independent finite-difference check using a body-frame rotation.
    roll, pitch, yaw = 0.3, -0.2, 0.7
    wx, wy, wz = 0.4, -0.2, 0.5

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    Rx = tensor(cfg, [
        [1, 0, 0],
        [0, cr, -sr],
        [0, sr, cr],
    ])
    Ry = tensor(cfg, [
        [cp, 0, sp],
        [0, 1, 0],
        [-sp, 0, cp],
    ])
    Rz = tensor(cfg, [
        [cy, -sy, 0],
        [sy, cy, 0],
        [0, 0, 1],
    ])
    R = Rz @ Ry @ Rx

    skew = tensor(cfg, [
        [0, -wz, wy],
        [wz, 0, -wx],
        [-wy, wx, 0],
    ])

    def extract_rp(rotation):
        return torch.stack([
            torch.atan2(rotation[2, 1], rotation[2, 2]),
            torch.asin(-rotation[2, 0]),
        ])

    eps = 1e-5
    R_plus = R @ torch.linalg.matrix_exp(eps * skew)
    R_minus = R @ torch.linalg.matrix_exp(-eps * skew)

    expected = (
        extract_rp(R_plus) - extract_rp(R_minus)
    ) / (2.0 * eps)

    actual = AttitudePD.euler_rates(
        tensor(cfg, [[roll, pitch]]),
        tensor(cfg, [[wx, wy, wz]])
    )[0]

    check(actual, expected, atol=1e-8, rtol=1e-8)
    print('PASS: ZYX Euler rates from body-frame gyro')


def test_pd_filter_and_residual(cfg):
    pd = AttitudePD(cfg, 1)

    # Small signals ensure that neither limit is activated.
    angles = tensor(cfg, [[0.010, -0.006]])
    gyro = tensor(cfg, [[0.05, -0.03, 0.04]])
    kp = tensor(cfg, [[0.8, 0.5]])
    kd = tensor(cfg, [[0.02, 0.03]])
    residual = tensor(cfg, [[0.002, 0.001]])

    alpha = math.exp(
        -2.0 * math.pi * cfg.attitude_gyro_cutoff_hz
        * cfg.control_dt
    )
    rates = AttitudePD.euler_rates(angles, gyro)
    expected_filter = torch.zeros_like(angles)

    for _ in range(5):
        expected_filter = (
            alpha * expected_filter
            + (1.0 - alpha) * rates
        )
        expected_ref = (
            -kp * angles
            -kd * expected_filter
            +residual
        )
        result = pd.step(
            angles, gyro,
            kp=kp, kd=kd, residual=residual
        )

        check(pd.filtered_rate, expected_filter)
        check(result, expected_ref)

    print('PASS: PD sign, derivative filter, gain and residual')


def test_limits(cfg):
    pd = AttitudePD(cfg, 2)
    angles = tensor(cfg, [[0.6, -0.8], [-0.4, 0.3]])
    gyro = torch.zeros(
        (2, 3), dtype=cfg.dtype, device=cfg.device
    )

    max_ref = cfg.attitude_max_ref
    max_delta = cfg.attitude_max_ref_rate * cfg.control_dt
    previous = pd.reference.clone()

    # Saturate both amplitude and rate limits.
    ticks = math.ceil(max_ref / max_delta) + 2
    for _ in range(ticks):
        result = pd.step(
            angles, gyro,
            kp=(1.0, 1.0), kd=(0.0, 0.0)
        )

        assert bool((
            torch.linalg.vector_norm(result, dim=-1)
            <= max_ref + 1e-10
        ).all())

        assert bool((
            torch.linalg.vector_norm(result - previous, dim=-1)
            <= max_delta + 1e-10
        ).all())

        previous = result.clone()

    expected = (
        -angles / torch.linalg.vector_norm(
            angles, dim=-1, keepdim=True
        )
    ) * max_ref
    check(result, expected)

    # Reverse the requested reference abruptly.
    reverse = pd.step(
        -angles, gyro,
        kp=(1.0, 1.0), kd=(0.0, 0.0)
    )

    check(
        torch.linalg.vector_norm(reverse - result, dim=-1),
        torch.full(
            (2,), max_delta,
            device=cfg.device, dtype=cfg.dtype
        )
    )

    print('PASS: vector amplitude and rate limits')


def test_zero_rl_action(cfg):
    nominal = AttitudePD(cfg, 2)
    explicit = AttitudePD(cfg, 2)

    angles = tensor(cfg, [[0.02, -0.01], [-0.03, 0.01]])
    gyro = tensor(cfg, [[0.03, -0.02, 0.01],
                        [-0.01, 0.04, -0.02]])

    for _ in range(5):
        a = nominal.step(angles, gyro)
        b = explicit.step(
            angles, gyro,
            kp=cfg.attitude_kp,
            kd=cfg.attitude_kd,
            residual=torch.zeros_like(angles)
        )
        check(a, b)
        check(nominal.filtered_rate, explicit.filtered_rate)

    print('PASS: zero RL residual and nominal gains reproduce baseline')


def test_partial_reset(cfg):
    pd = AttitudePD(cfg, 2)

    angles = tensor(cfg, [[0.02, -0.01], [-0.03, 0.01]])
    gyro = tensor(cfg, [[0.03, -0.02, 0.01],
                        [-0.01, 0.04, -0.02]])

    for _ in range(5):
        pd.step(angles, gyro)

    rate_before = pd.filtered_rate.clone()
    ref_before = pd.reference.clone()

    pd.reset([0])

    check(pd.filtered_rate[0], torch.zeros_like(rate_before[0]))
    check(pd.reference[0], torch.zeros_like(ref_before[0]))

    check(pd.filtered_rate[1], rate_before[1])
    check(pd.reference[1], ref_before[1])

    pd.reset()
    check(pd.filtered_rate, torch.zeros_like(rate_before))
    check(pd.reference, torch.zeros_like(ref_before))

    print('PASS: independent and full reset')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)

    test_euler_rates(cfg)
    test_pd_filter_and_residual(cfg)
    test_limits(cfg)
    test_zero_rl_action(cfg)
    test_partial_reset(cfg)

    print('ALL ATTITUDE PD TESTS PASSED')


if __name__ == '__main__':
    main()
