from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner
from torch.utils.tensorboard import SummaryWriter

from .diagnostics import DiagnosticVecEnv
from mjlab.utils.torch import configure_torch_backends

from .env import ModelBasedEnv, validate_policy_env
from .env_cfg import (
    get_env_cfg, CONTROL_DT, VX_RANGE, OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM,
    CP_GAIN_MIN, CP_GAIN_MAX, CP_GAIN_NOMINAL,
    SWING_HEIGHT_MIN, SWING_HEIGHT_MAX, SWING_HEIGHT_NOMINAL,
)
from .agent_cfg import get_ppo_cfg, SEED, MAX_ITERATIONS


DEVICE = "cuda:0"
DEFAULT_NUM_ENVS = 512
DEFAULT_LOG_ROOT = "logs/rsl_rl"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Model-Based + Adaptive CP/Swing PPO.")
    parser.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-root", type=Path, default=Path(DEFAULT_LOG_ROOT))
    args = parser.parse_args()
    if args.num_envs < 1 or args.max_iterations < 1:
        parser.error("num-envs and max-iterations must be positive.")
    if args.resume is not None:
        args.resume = args.resume.expanduser().resolve()
        if not args.resume.is_file():
            parser.error(f"Checkpoint not found: {args.resume}")
    if not torch.cuda.is_available():
        parser.error("CUDA is not available.")
    return args


def main():
    args = parse_args()
    torch.cuda.set_device(torch.device(DEVICE))
    configure_torch_backends()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = get_env_cfg(num_envs=args.num_envs)
    cfg.seed = args.seed
    agent = get_ppo_cfg()
    agent.seed = args.seed
    agent.max_iterations = args.max_iterations
    samples = args.num_envs * agent.num_steps_per_env
    batches = agent.algorithm.num_mini_batches
    if samples < batches or samples % batches:
        raise ValueError("Rollout size must be divisible by number of mini-batches.")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    log_dir = args.log_root.expanduser().resolve() / agent.experiment_name / f"{timestamp}_{agent.run_name}"
    log_dir.mkdir(parents=True, exist_ok=False)

    print(f"Device: {DEVICE} | GPU: {torch.cuda.get_device_name(DEVICE)}")
    print(f"Envs: {args.num_envs} | dt: {CONTROL_DT} | vx range: {VX_RANGE}")
    print(f"Actor observations: {OBS_DIM}")
    print(f"Critic observations: {CRITIC_OBS_DIM}")
    print(f"Actions: {ACTION_DIM} | Gaussian -> tanh -> linear mapping")
    print("Rate penalty: squared change of applied CP gains (no height rate penalty)")
    print(f"Initial Gaussian STD: {agent.actor.distribution_cfg['init_std']} | Entropy coefficient: {agent.algorithm.entropy_coef}")
    print(f"CP gain: baseline/reset={CP_GAIN_NOMINAL}, min={CP_GAIN_MIN}, max={CP_GAIN_MAX}")
    print(f"Swing height (m): baseline/reset={SWING_HEIGHT_NOMINAL}, min={SWING_HEIGHT_MIN}, max={SWING_HEIGHT_MAX}")
    print("Height update: planned DSP -> SSP; held throughout SSP")
    print(f"Rollout: {agent.num_steps_per_env}")
    print(f"Samples/iter: {samples} | Batch: {samples // batches}")
    print(f"Seed: {args.seed} | Target iterations: {args.max_iterations}")
    print(f"Logs: {log_dir}")

    env = runner = wrapped = diagnostic_writer = None
    try:
        env = ModelBasedEnv(cfg, device=DEVICE)
        validate_policy_env(env)
        wrapped = DiagnosticVecEnv(env, clip_actions=agent.clip_actions)
        obs = wrapped.get_observations()
        for name in ("policy", "privileged"):
            if not torch.isfinite(obs[name]).all():
                raise RuntimeError(f"Initial observation '{name}' contains NaN/Inf.")
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), log_dir=str(log_dir), device=DEVICE)
        runner.add_git_repo_to_log(__file__)
        if args.resume is not None:
            # Strict checkpoint loading: old 10D residual policies are incompatible.
            infos = runner.load(str(args.resume), map_location=DEVICE)
            interrupted = isinstance(infos, dict) and infos.get("interrupted", False)
            if interrupted:
                print("[WARN] Resuming a possibly incomplete iteration.")
            else:
                runner.current_learning_iteration += 1
            print(f"Loaded: {args.resume}")
            print(f"Start iteration: {runner.current_learning_iteration}")
        remaining = args.max_iterations - runner.current_learning_iteration
        if remaining <= 0:
            print("No remaining training iterations.")
            return
        # Same TensorBoard run, separate event file to avoid altering the
        # RSL-RL logger. The rollout index starts at the actual resume iteration.
        diagnostic_writer = SummaryWriter(log_dir=str(log_dir), filename_suffix=".adaptive")
        wrapped.enable_training(
            actor=runner.alg.get_policy(),
            writer=diagnostic_writer,
            steps_per_iteration=agent.num_steps_per_env,
            start_iteration=runner.current_learning_iteration,
        )
        print("Adaptive diagnostics: Actor / Action / Adaptive / CapturePoint")
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
        print("Final checkpoint:", log_dir / f"model_{runner.current_learning_iteration}.pt")
    except KeyboardInterrupt:
        print("Training interrupted.")
        if runner is not None:
            path = log_dir / f"model_interrupted_{runner.current_learning_iteration}.pt"
            try:
                runner.save(str(path), infos={"interrupted": True})
                print(f"Interrupt checkpoint: {path}")
            except Exception as exc:
                print(f"Could not save interrupt checkpoint: {exc}")
    finally:
        if wrapped is not None:
            wrapped.finish_diagnostics()
        if diagnostic_writer is not None:
            diagnostic_writer.close()
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
