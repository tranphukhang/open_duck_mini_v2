# Run FK/Jacobian tests, benchmark and plots:
# python -m master_thesis.baseline.tests.test_kinematics
#
# Run without plots:
# python -m master_thesis.baseline.tests.test_kinematics --no-plot
#
# Run without benchmark:
# python -m master_thesis.baseline.tests.test_kinematics --no-benchmark
#
# Run on GPU (when CUDA is available):
# python -m master_thesis.baseline.tests.test_kinematics --device cuda:0

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..config import BaselineConfig
from ..kinematics import RobotKinematics


ROOT = Path(__file__).resolve().parents[3]
XML = ROOT / 'xmls' / 'scene_flat_terrian_v7.xml'


def tensor(cfg, values):
    return torch.as_tensor(values, device=cfg.device, dtype=cfg.dtype)


def random_configurations(cfg, kin, num_random=100):
    rng = np.random.default_rng(42)
    q_home = kin.q_home.cpu().numpy()
    q = np.repeat(q_home[None, :], num_random + 1, axis=0)

    # Configuration 0 is exactly the model's home keyframe.
    # The other configurations vary base pose and all ten joint angles.
    q[1:, :2] = rng.uniform(-0.15, 0.15, size=(num_random, 2))
    q[1:, 2] = rng.uniform(0.22, 0.35, size=num_random)

    roll = rng.uniform(-0.4, 0.4, size=num_random)
    pitch = rng.uniform(-0.4, 0.4, size=num_random)
    yaw = rng.uniform(-np.pi, np.pi, size=num_random)

    # Quaternion for Rz(yaw) Ry(pitch) Rx(roll), in wxyz order.
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    q[1:, 3:7] = np.stack([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ], axis=-1)

    lo = kin.joint_lower.cpu().numpy()
    hi = kin.joint_upper.cpu().numpy()
    q[1:, 7:] = rng.uniform(lo, hi, size=(num_random, 10))
    return tensor(cfg, q)


def contact_centers(cfg, fk):
    # Center of the contact line is shifted along local foot Y.
    delta = tensor(cfg, [cfg.zmp_lateral_offset, -cfg.zmp_lateral_offset])
    return fk['feet_pos'] + fk['feet_rot'][..., :, 1] * delta[None, :, None]


def mujoco_reference(model, kin, q, cfg):
    """Independent FK and Jacobian reference from MuJoCo."""
    data = mujoco.MjData(model)
    reference = {
        name: [] for name in (
            'body_pos', 'body_rot', 'feet_pos', 'feet_rot',
            'joint_pos', 'joint_axis', 'link_pos', 'link_rot', 'com_pos',
            'contact_pos', 'J_body', 'J_feet', 'J_contact'
        )
    }
    delta = np.array([cfg.zmp_lateral_offset, -cfg.zmp_lateral_offset])

    for qi in q.cpu().numpy():
        data.qpos[:] = qi

        # Position-stage computations only: no physics stepping.
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        p_feet = data.site_xpos[kin.site_ids].copy()
        R_feet = data.site_xmat[kin.site_ids].reshape(2, 3, 3).copy()
        p_contact = p_feet + R_feet[:, :, 1] * delta[:, None]

        reference['body_pos'].append(data.xpos[kin.base_id].copy())
        reference['body_rot'].append(data.xmat[kin.base_id].reshape(3, 3).copy())
        reference['feet_pos'].append(p_feet)
        reference['feet_rot'].append(R_feet)
        reference['joint_pos'].append(data.xanchor[kin.joint_ids].copy())
        reference['joint_axis'].append(data.xaxis[kin.joint_ids].copy())
        reference['link_pos'].append(data.xpos[kin.link_ids].copy())
        reference['link_rot'].append(data.xmat[kin.link_ids].reshape(11, 3, 3).copy())
        reference['com_pos'].append(data.subtree_com[kin.base_id].copy())
        reference['contact_pos'].append(p_contact)

        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))

        # Floating-base body origin Jacobian.
        mujoco.mj_jacBody(model, data, Jp, Jr, kin.base_id)
        reference['J_body'].append(np.vstack([Jp, Jr]).copy())

        # Foot-site Jacobians and contact-line-center Jacobians.
        feet_J = []
        contact_J = []

        for i, site_id in enumerate(kin.site_ids):
            Jp.fill(0.0)
            Jr.fill(0.0)
            mujoco.mj_jacSite(model, data, Jp, Jr, site_id)
            feet_J.append(np.vstack([Jp, Jr]).copy())

            Jp.fill(0.0)
            Jr.fill(0.0)
            body_id = int(model.site_bodyid[site_id])
            mujoco.mj_jac(model, data, Jp, Jr, p_contact[i], body_id)
            contact_J.append(np.vstack([Jp, Jr]).copy())

        reference['J_feet'].append(np.stack(feet_J))
        reference['J_contact'].append(np.stack(contact_J))

    return {name: tensor(cfg, np.stack(values))
            for name, values in reference.items()}


def compare(name, actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    err = (actual - expected).abs().reshape(actual.shape[0], -1).amax(dim=1)
    print(f'PASS: {name:15s} max error = {err.max().item():.3e}')
    return err.cpu().numpy()


def test_kinematics(cfg, model, kin):
    q = random_configurations(cfg, kin, num_random=100)
    print(f'Checking {q.shape[0]} configurations: home + 100 random')

    fk = kin.forward(q)
    jac = kin.jacobians(fk)
    p_contact = contact_centers(cfg, fk)
    J_contact = kin.point_jacobians(fk, p_contact, kin.foot_ancestors)

    ref = mujoco_reference(model, kin, q, cfg)
    errors = {}

    print('\n--- Forward kinematics ---')
    for name in (
        'body_pos', 'body_rot', 'feet_pos', 'feet_rot',
        'joint_pos', 'joint_axis', 'link_pos', 'link_rot', 'com_pos'
    ):
        errors[name] = compare(name, fk[name], ref[name])
    errors['contact_pos'] = compare('contact_pos', p_contact, ref['contact_pos'])

    print('\n--- Geometric Jacobians ---')
    errors['J_body'] = compare('J_body', jac['J_body'], ref['J_body'])
    errors['J_feet'] = compare('J_feet', jac['J_feet'], ref['J_feet'])
    errors['J_contact'] = compare('J_contact', J_contact, ref['J_contact'])

    print('\nALL KINEMATICS TESTS PASSED')
    return q, fk, ref, errors


def benchmark(cfg, kin, num_envs, iterations=100):
    q = kin.q_home[None, :].expand(num_envs, -1).clone()

    for with_jacobian in (False, True):
        for _ in range(20):
            fk = kin.forward(q)
            if with_jacobian:
                kin.jacobians(fk)

        if torch.device(cfg.device).type == 'cuda':
            torch.cuda.synchronize(cfg.device)
        start = time.perf_counter()

        for _ in range(iterations):
            fk = kin.forward(q)
            if with_jacobian:
                kin.jacobians(fk)

        if torch.device(cfg.device).type == 'cuda':
            torch.cuda.synchronize(cfg.device)
        elapsed = time.perf_counter() - start

        ms = elapsed * 1000 / iterations
        label = 'FK + Jacobian' if with_jacobian else 'FK only'
        print(f'BENCHMARK {label:13s}: {num_envs:3d} envs, '
              f'{ms:.4f} ms per batch/tick, '
              f'{1000*ms/num_envs:.4f} us per env (amortized)')


def plot_skeleton(kin, q, fk, ref):
    import matplotlib.pyplot as plt

    # Choose a reasonably near-home random joint configuration for comparison.
    distance = torch.linalg.vector_norm(q[1:, 7:] - kin.q_home[7:], dim=1)
    sample_id = int(distance.argmin().item()) + 1

    fig = plt.figure('Forward kinematics comparison', figsize=(13, 7),
                     layout='constrained')
    colors = ['tab:blue', 'tab:orange']

    for plot_id, k in enumerate((0, sample_id)):
        ax = fig.add_subplot(1, 2, plot_id + 1, projection='3d')
        links = fk['link_pos'][k].cpu().numpy() * 1000
        feet = fk['feet_pos'][k].cpu().numpy() * 1000
        expected_links = ref['link_pos'][k].cpu().numpy() * 1000
        expected_feet = ref['feet_pos'][k].cpu().numpy() * 1000
        com = fk['com_pos'][k].cpu().numpy() * 1000

        for j, parent in enumerate(kin.parent_indices):
            child = j + 1
            pair = links[[parent, child]]
            ax.plot(pair[:, 0], pair[:, 1], pair[:, 2],
                    '-o', color=colors[int(j >= 5)], linewidth=2, markersize=4)

        # Connect the ankle origins to the two foot sites.
        for j, ankle in enumerate(kin.site_link_indices.tolist()):
            pair = np.vstack([links[ankle], feet[j]])
            ax.plot(pair[:, 0], pair[:, 1], pair[:, 2],
                    '-o', color=colors[j], linewidth=2, markersize=4)

        points = np.vstack([expected_links, expected_feet])
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   facecolors='none', edgecolors='black', s=50,
                   label='MuJoCo reference')
        ax.scatter(*com, color='tab:red', marker='*', s=100, label='CoM')

        # Equal physical scaling for the 3D axes.
        all_points = np.vstack([points, com])
        lo = all_points.min(axis=0)
        hi = all_points.max(axis=0)
        mid = (lo + hi) / 2
        span = max(float((hi - lo).max()) + 40, 250.0)

        ax.set_xlim(mid[0] - span/2, mid[0] + span/2)
        ax.set_ylim(mid[1] - span/2, mid[1] + span/2)
        ax.set_zlim(mid[2] - span/2, mid[2] + span/2)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel('X [mm]')
        ax.set_ylabel('Y [mm]')
        ax.set_zlabel('Z [mm]')
        ax.set_title('Home configuration' if k == 0 else f'Random configuration {k}')
        ax.view_init(elev=18, azim=35)
        ax.legend(loc='upper right')


def plot_errors(errors):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True,
        num='FK and Jacobian validation errors', layout='constrained'
    )

    groups = [
        ('body_pos', 'feet_pos', 'com_pos', 'contact_pos'),
        ('body_rot', 'feet_rot', 'joint_axis'),
        ('J_body', 'J_feet', 'J_contact'),
    ]
    titles = [
        'Position error [m]',
        'Rotation matrix / axis error',
        'Maximum Jacobian element error',
    ]

    for ax, names, title in zip(axes, groups, titles):
        for name in names:
            # Positive display floor for zero numerical error on a log axis.
            ax.semilogy(np.maximum(errors[name], 1e-18), label=name)
        ax.set_ylabel(title)
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(loc='best', ncol=2)

    axes[-1].set_xlabel('Configuration index')
    fig.suptitle('Torch versus MuJoCo: numerical comparison')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    cfg = BaselineConfig(device=args.device)
    model = mujoco.MjModel.from_xml_path(str(XML))
    kin = RobotKinematics(cfg, model)

    with torch.no_grad():
        q, fk, ref, errors = test_kinematics(cfg, model, kin)

        if not args.no_benchmark:
            print(f'\nDevice: {cfg.device}; Torch CPU threads: {torch.get_num_threads()}')
            benchmark(cfg, kin, 1)
            benchmark(cfg, kin, 512)

    if not args.no_plot:
        import matplotlib.pyplot as plt
        plot_skeleton(kin, q, fk, ref)
        plot_errors(errors)
        plt.show()


if __name__ == '__main__':
    main()