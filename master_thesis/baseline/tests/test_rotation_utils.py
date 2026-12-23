# Run rotation utility tests:
# python -m master_thesis.baseline.tests.test_rotation_utils

import argparse
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..config import BaselineConfig
from ..rotation_utils import (
    quat_normalize,
    quat_conjugate,
    quat_multiply,
    quat_from_rotvec,
    quat_to_matrix,
    matrix_to_quat,
    rotation_vector,
    rotation_z,
    yaw_from_matrix,
)


def tensor(cfg, values):
    return torch.as_tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected, atol=1e-10, rtol=1e-10):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_special_angles(cfg):
    rotvec = tensor(cfg, [
        [0.0, 0.0, 0.0],
        [1e-12, 0.0, 0.0],
        [0.0, 1e-8, 0.0],
        [0.0, 0.0, math.pi/2],
        [math.pi - 1e-8, 0.0, 0.0],
        [0.0, math.pi, 0.0],
        [0.0, 0.0, -math.pi],
    ])

    q = quat_from_rotvec(rotvec)
    R = quat_to_matrix(q)
    expected = tensor(cfg, Rotation.from_rotvec(rotvec.cpu().numpy()).as_matrix())
    check(R, expected)

    # Exact pi rotations may have two equivalent rotation vectors.
    # Compare reconstructed matrices rather than vector signs.
    recovered = rotation_vector(R)
    reconstructed = quat_to_matrix(quat_from_rotvec(recovered))
    check(reconstructed, R)
    check(quat_to_matrix(matrix_to_quat(R)), R)

    assert bool(torch.isfinite(recovered).all())
    print('PASS: zero, small, 90-degree and near/exact 180-degree rotations')


def test_random_rotations(cfg):
    rng = np.random.default_rng(123)
    N = 1000
    axes = rng.normal(size=(N, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = rng.uniform(-math.pi, math.pi, size=(N, 1))
    rv = axes * angles

    r = tensor(cfg, rv)
    expected_R = tensor(cfg, Rotation.from_rotvec(rv).as_matrix())
    q = quat_from_rotvec(r)
    R = quat_to_matrix(q)

    check(R, expected_R)
    recovered = rotation_vector(R)
    expected_r = tensor(cfg, Rotation.from_matrix(rv_to_matrix(rv)).as_rotvec())
    check(recovered, expected_r)
    check(quat_to_matrix(matrix_to_quat(R)), expected_R)

    max_error = (R - expected_R).abs().max().item()
    print(f'PASS: {N} random rotations match SciPy; max matrix error = {max_error:.3e}')
    return q


def rv_to_matrix(rv):
    return Rotation.from_rotvec(rv).as_matrix()


def test_quaternion_operations(cfg, q):
    # Quaternion product must represent the product of rotation matrices.
    a = q[:500]
    b = q[500:]
    product = quat_multiply(a, b)
    expected = quat_to_matrix(a) @ quat_to_matrix(b)
    check(quat_to_matrix(product), expected)

    # A unit quaternion multiplied by its conjugate is identity.
    identity = torch.zeros_like(q)
    identity[..., 0] = 1.0
    check(quat_multiply(q, quat_conjugate(q)), identity)
    check(quat_normalize(3.0 * q), q)

    # QP-IK integrates body-local angular velocity by right multiplication.
    omega = tensor(cfg, [[0.2, -0.3, 0.4]]).expand(len(q), -1)
    delta = quat_from_rotvec(cfg.control_dt * omega)
    q_next = quat_normalize(quat_multiply(q, delta))
    expected_next_R = quat_to_matrix(q) @ quat_to_matrix(delta)
    check(quat_to_matrix(q_next), expected_next_R)
    print('PASS: quaternion product, inverse, normalization and local integration')


def test_yaw(cfg):
    yaw = torch.linspace(
        -math.pi, math.pi, 1000,
        device=cfg.device, dtype=cfg.dtype
    )
    R = rotation_z(yaw)
    recovered = yaw_from_matrix(R)

    # Compare modulo 2*pi to handle the angle wrapping boundary.
    check(torch.sin(recovered), torch.sin(yaw))
    check(torch.cos(recovered), torch.cos(yaw))
    print('PASS: yaw rotation and angle extraction')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    cfg = BaselineConfig(device=args.device)

    test_special_angles(cfg)
    q = test_random_rotations(cfg)
    test_quaternion_operations(cfg, q)
    test_yaw(cfg)
    print('ALL ROTATION UTILS TESTS PASSED')


if __name__ == '__main__':
    main()