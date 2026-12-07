from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner

from .diagnostics import DiagnosticVecEnv
from .adaptive_action import nominal_raw_action
from mjlab.utils.torch import configure_torch_backends

from .env import ModelBasedEnv, validate_policy_env
from .env_cfg import get_env_cfg, CONTROL_DT, ACTION_DIM, VX_RANGE
from .agent_cfg import get_ppo_cfg, SEED, EXPERIMENT_NAME


DEVICE = "cuda:0"
NUM_ENVS = 1
DEFAULT_VX = 0.06
DEFAULT_DURATION = 20.0
DEFAULT_LOG_ROOT = "logs/rsl_rl"
DEFAULT_EVAL_ROOT = "logs/adaptive_eval"
DEFAULT_MODE = "adaptive_rl"
PLAY_MODES = ("model_based", "adaptive_rl")


class PlayPolicy:
    def __init__(self, mode, actor=None):
        if mode not in PLAY_MODES or (mode == "adaptive_rl" and actor is None):
            raise ValueError("Invalid play policy.")
        self.mode = mode
        self.actor = actor

    @torch.no_grad()
    def __call__(self, obs):
        if self.mode == "model_based":
            return nominal_raw_action(obs["policy"])
        return self.actor(obs, stochastic_output=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Open Duck Mini V6 + BAM M5 adaptive controller.")
    parser.add_argument("--mode", choices=PLAY_MODES, default=DEFAULT_MODE)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--vx", type=float, default=DEFAULT_VX)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--log-root", type=Path, default=Path(DEFAULT_LOG_ROOT))
    parser.add_argument("--force-scale", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="New directory for CSV and plots; default: logs/adaptive_eval/<timestamp>_<mode>")
    parser.add_argument("--no-trace", action="store_true", help="Disable evaluation CSV and plots")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if not VX_RANGE[0] <= args.vx <= VX_RANGE[1]:
        parser.error(f"vx must be in {VX_RANGE} m/s.")
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error("duration must be finite and >= 0.")
    if args.headless and args.duration == 0:
        parser.error("Headless mode requires duration > 0.")
    if not math.isfinite(args.force_scale) or args.force_scale <= 0:
        parser.error("force-scale must be finite and > 0.")
    if not torch.cuda.is_available():
        parser.error("CUDA is not available.")
    return args


def find_checkpoint(checkpoint, log_root):
    if checkpoint != "latest":
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = log_root.expanduser().resolve() / EXPERIMENT_NAME
    candidates = [
        p for p in root.glob("*/model_*.pt")
        if p.is_file() and p.stem.removeprefix("model_").isdigit()
    ]
    if not candidates:
        raise FileNotFoundError(f"No completed PPO checkpoint under {root}.")
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, int(p.stem.removeprefix("model_"))))


def get_evaluation_cfg(vx, seed, enable_visualization):
    cfg = get_env_cfg(num_envs=NUM_ENVS)
    cfg.seed = seed
    cfg.commands["twist"].ranges.lin_vel_x = (vx, vx)
    if enable_visualization:
        from .walk_visualizer import get_contact_wrench_cfg
        cfg.scene.sensors = (*cfg.scene.sensors, get_contact_wrench_cfg())
    return cfg


def load_actor(wrapped, checkpoint):
    runner = MjlabOnPolicyRunner(wrapped, asdict(get_ppo_cfg()), log_dir=None, device=DEVICE)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
    actor = runner.get_inference_policy(device=DEVICE)
    actor.eval().requires_grad_(False)
    print("Actor loaded; deterministic policy; learning OFF.")
    return actor


@torch.no_grad()
def run_headless(wrapped, policy, num_steps):
    env = wrapped.unwrapped
    obs = wrapped.get_observations()
    total_reward = torch.zeros(NUM_ENVS, device=DEVICE)
    parameter_min = torch.full((3,), float("inf"), device=DEVICE)
    parameter_max = torch.full((3,), -float("inf"), device=DEVICE)
    parameter_sum = torch.zeros(3, device=DEVICE)
    finite = torch.ones((), dtype=torch.bool, device=DEVICE)
    failure_count = timeout_count = reset_count = swing_count = 0
    for k in range(num_steps):
        action = policy(obs)
        if not torch.isfinite(action).all():
            raise FloatingPointError(f"Non-finite action at step {k + 1}.")
        obs, reward, dones, _ = wrapped.step(action)
        total_reward += reward
        # Output belongs to the just-executed tick, even after auto-reset.
        output = env.model_based_manager.output
        parameters = torch.cat((output.cp_gain, output.swing_height[:, None]), dim=1)
        parameter_min = torch.minimum(parameter_min, parameters.amin(dim=0))
        parameter_max = torch.maximum(parameter_max, parameters.amax(dim=0))
        parameter_sum += parameters.sum(dim=0)
        swing_count += int(output.swing_started.sum().item())
        finite &= torch.isfinite(obs["policy"]).all()
        finite &= torch.isfinite(obs["privileged"]).all()
        finite &= torch.isfinite(reward).all()
        if dones.any():
            tm = env.termination_manager
            reset_count += int(dones.sum().item())
            failure_count += int(tm.terminated.sum().item())
            timeout_count += int(tm.time_outs.sum().item())
            reasons = [name for name in tm.active_terms if tm.get_term(name)[0].item()]
            print(f"[RESET] Step {k + 1}, time={(k + 1) * CONTROL_DT:.3f} s, reasons={reasons}")
    if not finite.item():
        raise FloatingPointError("Non-finite action, observation or reward during evaluation.")
    print("\n===== HEADLESS EVALUATION SUMMARY =====")
    print(f"Mode: {policy.mode} | Control steps: {num_steps}")
    print(f"Simulation time: {num_steps * CONTROL_DT:.3f} s")
    print(f"Accumulated reward: {total_reward.tolist()}")
    print(f"Episode resets: {reset_count}")
    print(f"Failure terminations: {failure_count}")
    print(f"Episode timeouts: {timeout_count}")
    print(f"Swing height update events: {swing_count}")
    pmean = parameter_sum / (num_steps * NUM_ENVS)
    for i, name in enumerate(("Kx", "Ky", "Swing height (m)")):
        print(f"{name}: min={parameter_min[i].item():.6f}, mean={pmean[i].item():.6f}, max={parameter_max[i].item():.6f}")
    print(f"Final Model-Based validity: {env.model_based_manager.output.valid.tolist()}")
    print(f"Final velocity command: {env.velocity_command.tolist()}")
    print("HEADLESS EVALUATION COMPLETED.")


def main():
    args = parse_args()
    torch.cuda.set_device(torch.device(DEVICE))
    configure_torch_backends()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    checkpoint = find_checkpoint(args.checkpoint, args.log_root) if args.mode == "adaptive_rl" else None
    num_steps = None if args.duration == 0 else math.ceil(args.duration / CONTROL_DT)
    cfg = get_evaluation_cfg(args.vx, args.seed, not args.headless)
    print(f"Mode: {args.mode} | vx: {args.vx} | duration: {args.duration} | seed: {args.seed}")
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        output_dir = Path(DEFAULT_EVAL_ROOT) / f"{stamp}_{args.mode}"
    output_dir = output_dir.expanduser().resolve()
    print(f"Checkpoint: {checkpoint} | Headless: {args.headless}")
    print(f"Evaluation trace: {'OFF' if args.no_trace else output_dir}")
    env = wrapped = None
    try:
        env = ModelBasedEnv(cfg, device=DEVICE)
        validate_policy_env(env)
        wrapped = DiagnosticVecEnv(env, clip_actions=get_ppo_cfg().clip_actions)
        actor = load_actor(wrapped, checkpoint) if checkpoint is not None else None
        policy = PlayPolicy(args.mode, actor)
        if not args.no_trace:
            wrapped.enable_evaluation(output_dir, args.mode)
        if args.headless:
            run_headless(wrapped, policy, num_steps)
        else:
            from .walk_visualizer import WalkVisualizer
            viewer = WalkVisualizer(wrapped, policy, force_scale=args.force_scale)
            viewer.run(num_steps=num_steps)
            print(f"Viewer steps: {viewer.get_status().step_count}")
            print(f"Automatic resets: {viewer.auto_reset_count} | Manual resets: {viewer.manual_reset_count}")
    except KeyboardInterrupt:
        print("Evaluation interrupted.")
    finally:
        if wrapped is not None:
            wrapped.finish_diagnostics()
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
