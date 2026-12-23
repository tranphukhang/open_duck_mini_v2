# Run from the repository root:
# python -m master_thesis.baseline.tests.test_reference_frame
# Optional CUDA test:
# python -m master_thesis.baseline.tests.test_reference_frame --device cuda:0

import argparse
import torch

from ..config import BaselineConfig
from ..reference_frame import FrameTransform, ReferenceFrame
from ..rotation_utils import quat_from_rotvec, quat_to_matrix, rotation_z


ATOL = 1e-11


def tensor(cfg, values):
    return torch.as_tensor(values, device=cfg.device, dtype=cfg.dtype)


def check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=0.0)


def test_known_transform(cfg):
    # New origin (1, 2) and new X axis pointing along the old Y axis.
    tf = FrameTransform(
        tensor(cfg, [[1.0, 2.0]]),
        tensor(cfg, [torch.pi / 2.0])
    )

    p = tensor(cfg, [[2.0, 3.0, 0.25]])
    v = tensor(cfg, [[1.0, 2.0, 0.10]])

    check(tf.points_to_new(p), tensor(cfg, [[1.0, -1.0, 0.25]]))
    check(tf.vectors_to_new(v), tensor(cfg, [[2.0, -1.0, 0.10]]))

    check(tf.points_to_old(tf.points_to_new(p)), p)
    check(tf.vectors_to_old(tf.vectors_to_new(v)), v)
    check(tf.yaw_to_new(tensor(cfg, [torch.pi / 2.0])),
          tensor(cfg, [0.0]))

    print('PASS: known 90-degree translation/rotation')


def test_batched_round_trip(cfg):
    N, H = 16, 31
    torch.manual_seed(17)

    def rand(*shape):
        return torch.randn(*shape, device=cfg.device, dtype=cfg.dtype)

    origin = rand(N, 2)
    yaw = rand(N)
    tf = FrameTransform(origin, yaw)

    p = rand(N, H, 2, 3)  # two feet, multiple prediction ticks
    v = rand(N, H, 2, 3)
    headings = rand(N, H, 2)

    check(tf.points_to_old(tf.points_to_new(p)), p)
    check(tf.vectors_to_old(tf.vectors_to_new(v)), v)
    check(tf.yaw_to_old(tf.yaw_to_new(headings)), headings)
    check(tf.points_to_new(p)[..., 2], p[..., 2])

    # Independent matrix check of a predicted 2D position.
    R_new_old = rotation_z(-yaw)[:, :2, :2]
    expected = torch.einsum(
        'nij,nhtj->nhti', R_new_old,
        p[..., :2] - origin[:, None, None, :]
    )
    check(tf.points_to_new(p)[..., :2], expected)

    print('PASS: batched points, vectors, yaw and preview shapes')


def test_orientation_and_robot_state(cfg):
    N = 16
    torch.manual_seed(21)

    def rand(*shape):
        return torch.randn(*shape, device=cfg.device, dtype=cfg.dtype)

    yaw = rand(N)
    tf = FrameTransform(rand(N, 2), yaw)

    base_q = quat_from_rotvec(rand(N, 3))
    q = torch.cat([rand(N, 3), base_q, rand(N, 10)], dim=-1)
    v = rand(N, 16)

    q_new = tf.configuration_to_new(q)
    v_new = tf.generalized_velocity_to_new(v)

    # A change of planning coordinates must never change joint angles.
    assert torch.equal(q_new[:, 7:], q[:, 7:])
    # MuJoCo base angular velocity is already in the base frame.
    assert torch.equal(v_new[:, 3:], v[:, 3:])

    expected_rotation = rotation_z(-yaw) @ quat_to_matrix(base_q)
    check(quat_to_matrix(q_new[:, 3:7]), expected_rotation)
    check(tf.rotations_to_new(quat_to_matrix(base_q)), expected_rotation)
    check(tf.rotations_to_old(expected_rotation), quat_to_matrix(base_q))

    recovered_q = tf.configuration_to_old(q_new)
    check(recovered_q[:, :3], q[:, :3])
    check(quat_to_matrix(recovered_q[:, 3:7]), quat_to_matrix(base_q))
    assert torch.equal(recovered_q[:, 7:], q[:, 7:])
    check(tf.generalized_velocity_to_old(v_new), v)

    # Test orientations of both feet in a preview sequence.
    foot_R = quat_to_matrix(quat_from_rotvec(rand(N, 5, 2, 3)))
    check(tf.rotations_to_old(tf.rotations_to_new(foot_R)), foot_R)

    print('PASS: quaternion, rotations, q and generalized velocity')


def test_lipm_state(cfg):
    tf = FrameTransform(
        tensor(cfg, [[1.0, 2.0]]),
        tensor(cfg, [torch.pi / 2.0])
    )

    # Rows X/Y, columns position/velocity/acceleration.
    x = tensor(cfg, [[[2.0, 0.5, 1.0],
                      [3.0, 0.2, -0.4]]])
    x_expected = tensor(cfg, [[[1.0, 0.2, -0.4],
                               [-1.0, -0.5, -1.0]]])

    x_new = tf.lipm_state_to_new(x)
    check(x_new, x_expected)
    check(tf.lipm_state_to_old(x_new), x)

    print('PASS: full LIPM state; no artificial velocity reset')


def test_cumulative_rebase_and_partial_reset(cfg):
    frame = ReferenceFrame(cfg, num_envs=3)

    # Three points expressed initially in original world coordinates.
    p_world = tensor(cfg, [[3.0, 2.0, 0.3],
                           [0.5, 1.0, 0.3],
                           [-1.0, 4.0, 0.3]])
    p_local = p_world.clone()

    ids = torch.tensor([0, 2], device=cfg.device)

    first = frame.rebase(
        tensor(cfg, [[1.0, 2.0], [-0.5, 1.2]]),
        tensor(cfg, [0.6, -0.8]),
        env_ids=ids
    )
    p_local[ids] = first.points_to_new(p_local[ids])
    check(frame.world_transform().points_to_old(p_local), p_world)

    # Rebase just one environment, relative to its already moved frame.
    ids2 = torch.tensor([2], device=cfg.device)
    second = frame.rebase(
        tensor(cfg, [[0.2, -0.3]]),
        tensor(cfg, [0.4]),
        env_ids=ids2
    )
    p_local[ids2] = second.points_to_new(p_local[ids2])
    check(frame.world_transform().points_to_old(p_local), p_world)

    # The untouched environment must stay in world.
    check(frame.origin_world[1], tensor(cfg, [0.0, 0.0]))
    check(frame.yaw_world[1], tensor(cfg, 0.0))
    check(p_local[1], p_world[1])
    check(frame.yaw_world[2], tensor(cfg, -0.4))

    origin_before = frame.origin_world.clone()
    yaw_before = frame.yaw_world.clone()

    # Partial episode reset: only the selected frame becomes identity.
    frame.reset(env_ids=ids2)
    check(frame.origin_world[2], tensor(cfg, [0.0, 0.0]))
    check(frame.yaw_world[2], tensor(cfg, 0.0))
    check(frame.origin_world[:2], origin_before[:2])
    check(frame.yaw_world[:2], yaw_before[:2])

    print('PASS: cumulative SE(2) transformations and partial reset')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    cfg = BaselineConfig(device=args.device)

    test_known_transform(cfg)
    test_batched_round_trip(cfg)
    test_orientation_and_robot_state(cfg)
    test_lipm_state(cfg)
    test_cumulative_rebase_and_partial_reset(cfg)

    print('ALL REFERENCE FRAME TESTS PASSED')


if __name__ == '__main__':
    main()