"""MJLab integration test, not a training or stability benchmark.
Run: python -m capture_point.rl_mjlab.test_stage8a_integration --device cuda:0
"""
from __future__ import annotations

import argparse
import torch

from .env import ModelBasedEnv, validate_policy_env
from .env_cfg import get_env_cfg, OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM
from .adaptive_action import nominal_raw_action
from ..model_based.velocity_preview import VelocityPreview

ATOL = 2e-6


def close(a, b):
    torch.testing.assert_close(a, b, atol=ATOL, rtol=ATOL)


def make_env(device, *, manual):
    cfg = get_env_cfg(num_envs=2, manual_commands=manual, terrain_mode='flat')
    if not manual:
        # Test-only settings: exercise command resampling and episode reset
        # in a short run without changing env_cfg.py or the training ranges.
        cfg.commands['twist'].resampling_time_range = (0.12, 0.18)
        cfg.commands['twist'].ranges.lin_vel_x = (-0.04, 0.06)
        cfg.episode_length_s = 0.6
    return ModelBasedEnv(cfg=cfg, device=device)


def install_mpc_probe(controller):
    # Observe the actual argument passed to the real MPC; do not replace
    # its algorithm or bypass dynamics.
    captured = []
    original = controller.mpc.step

    def probe(com_state, zmp_ref, vel_ref):
        captured.append(vel_ref.detach().clone())
        return original(com_state, zmp_ref, vel_ref)

    controller.mpc.step = probe
    return captured, original


@torch.no_grad()
def test_manual(device):
    env = make_env(device, manual=True)
    try:
        env.reset(seed=42)
        ctl = env.model_based_manager.controller
        captured, original = install_mpc_probe(ctl)
        try:
            base = env.velocity_command
            cmd = base.new_tensor([0.02, 0.0])
            env.step_model_based(cmd)
            close(env.velocity_command, cmd.expand(2, 2))
            close(captured[-1], cmd.view(1, 1, 2).expand(2, ctl.cfg.horizon, 2))
            assert ctl.scheduler.tick.tolist() == [1, 1]
            print('PASS 1: legacy manual tensor interface')

            start = torch.zeros_like(base)
            target = base.new_tensor([[0.06, 0.0], [-0.04, 0.0]])
            elapsed = base.new_tensor([0.02, 0.04])
            duration = base.new_tensor([0.48, 0.32])
            preview = VelocityPreview.from_ramp(start, target, elapsed, duration)
            expected = preview.mpc_reference(ctl.cfg.dt, ctl.cfg.horizon)
            env.step_model_based(preview)
            close(env.velocity_command, preview.velocity_at(0.0))
            close(captured[-1], expected)
            assert not torch.allclose(expected[:, 0], expected[:, -1])
            assert ctl.scheduler.tick.tolist() == [2, 2]
            assert bool(env.model_based_manager.output.valid.all())
            print('PASS 2: batched manual preview reaches real MPC')

            env.reset(env_ids=torch.tensor([0], device=env.device, dtype=torch.long))
            assert ctl.scheduler.tick.tolist() == [0, 2]
            preview = VelocityPreview.constant(base.new_tensor([[0.0, 0.0], [-0.02, 0.0]]))
            env.step_model_based(preview)
            assert ctl.scheduler.tick.tolist() == [1, 3]
            close(captured[-1], preview.mpc_reference(ctl.cfg.dt, ctl.cfg.horizon))
            print('PASS 3: manual partial reset preserves other environment clock')
        finally:
            ctl.mpc.step = original
    finally:
        env.close()


@torch.no_grad()
def test_automatic(device):
    env = make_env(device, manual=False)
    try:
        obs, _ = env.reset(seed=43)
        validate_policy_env(env)
        ctl = env.model_based_manager.controller
        term = env.command_manager.get_term('twist')
        captured, original = install_mpc_probe(ctl)
        seen_ramp = False
        seen_resample = False
        seen_reset = False
        previous_target = term.target_velocity_w.clone()
        try:
            for _ in range(70):
                assert obs['policy'].shape == (2, OBS_DIM)
                assert obs['critic'].shape == (2, CRITIC_OBS_DIM)
                assert bool(torch.isfinite(obs['policy']).all())
                assert bool(torch.isfinite(obs['critic']).all())
                preview = term.get_velocity_preview()
                close(preview.velocity_at(0.0), term.vel_command_w[:, :2])
                close(env.velocity_command, preview.velocity_at(0.0))
                # DCM XY (2) followed by world-frame command X (1).
                close(obs['policy'][:, 2:3], env.velocity_command[:, :1])
                expected = preview.mpc_reference(ctl.cfg.dt, ctl.cfg.horizon)
                seen_ramp |= not torch.allclose(expected[:, 0], expected[:, -1])
                ticks = ctl.scheduler.tick.clone()
                action = nominal_raw_action(env.velocity_command)
                assert action.shape == (2, ACTION_DIM)
                captured.clear()
                obs, rewards, terminated, time_outs, _ = env.step(action)
                assert len(captured) == 1, 'Expected exactly one MPC call per policy step'
                close(captured[0], expected)
                assert bool(torch.isfinite(rewards).all())
                done = terminated | time_outs
                expected_ticks = torch.where(done, 0, ticks + 1)
                assert torch.equal(ctl.scheduler.tick, expected_ticks), 'Clock/reset mismatch'
                seen_reset |= bool(done.any())
                target_changed = (term.target_velocity_w != previous_target).any(dim=1)
                seen_resample |= bool((target_changed & ~done).any())
                previous_target = term.target_velocity_w.clone()
            assert seen_ramp, 'No varying preview exercised'
            assert seen_resample, 'No within-episode command resampling observed'
            assert seen_reset, 'No automatic episode reset observed'
            print('PASS 4: automatic command and actor observation are consistent')
            print('PASS 5: actual MPC receives future velocity horizon every tick')
            print('PASS 6: resampling, episode resets and clock synchronization')
            print(f'PASS 7: finite rewards/observations; actor={OBS_DIM}, critic={CRITIC_OBS_DIM}, action={ACTION_DIM}')
        finally:
            ctl.mpc.step = original
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--case', choices=('manual', 'automatic', 'all'), default='all')
    args = parser.parse_args()
    if args.case in ('manual', 'all'):
        test_manual(args.device)
    if args.case in ('automatic', 'all'):
        test_automatic(args.device)
    print('Stage 8A: ALL SELECTED CHECKS PASSED')


if __name__ == '__main__':
    main()
