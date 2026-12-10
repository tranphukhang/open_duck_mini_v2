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
from .terrain_cfg import TERRAIN_MODES
from .terrain_curriculum import (
    TerrainCurriculumClock, FLAT_WARMUP_ITERATIONS,
    MIXED_FULL_ITERATION, MAX_ROUGH_PROBABILITY,
)

from .env_cfg import (
    get_env_cfg,
    CONTROL_DT,
    VX_RANGE,
    OBS_DIM,
    CRITIC_OBS_DIM,
    ACTION_DIM,
    CP_GAIN_MIN,
    CP_GAIN_MAX,
    CP_GAIN_NOMINAL,
    SWING_HEIGHT_MIN,
    SWING_HEIGHT_MAX,
    SWING_HEIGHT_NOMINAL,
)

from .agent_cfg import (
    get_ppo_cfg,
    SEED,
    MAX_ITERATIONS,
)


DEVICE = "cuda:0"
DEFAULT_NUM_ENVS = 512
DEFAULT_LOG_ROOT = "logs/rsl_rl"


class TerrainCurriculumVecEnv(DiagnosticVecEnv):
    """Keep curriculum state outside the read-only adaptive diagnostics."""

    def __init__(self, env, clip_actions=None):
        self.terrain_clock = None
        self.terrain_writer = None
        super().__init__(env, clip_actions=clip_actions)

    def enable_terrain_curriculum(self, writer, steps_per_iteration,
                                  start_iteration, resume=False):
        if self.terrain_clock is not None:
            raise RuntimeError("Terrain curriculum is already enabled")
        self.terrain_clock = TerrainCurriculumClock(
            int(start_iteration), int(steps_per_iteration),
        )
        self.terrain_writer = writer
        self.unwrapped.terrain_rough_probability = self.terrain_clock.probability
        # The parent wrapper already reset all rows at probability zero.
        # On resume, start fresh episodes at the restored probability before
        # runner.learn obtains its first observations. Never teleport live rows.
        if resume:
            self.reset()
        print(f"Terrain curriculum: iteration {start_iteration}, "
              f"rough probability={self.terrain_clock.probability:.4f}")

    @torch.no_grad()
    def step(self, actions):
        clock = self.terrain_clock
        if clock is None:
            return super().step(actions)

        probability = clock.probability
        self.unwrapped.terrain_rough_probability = probability
        result = super().step(actions)
        completed = clock.advance()
        if completed is not None:
            terrain = self.unwrapped.scene.terrain
            ratio = (terrain.terrain_types == 1).float().mean().item()
            self.terrain_writer.add_scalar(
                "Curriculum/rough_probability", probability, completed,
            )
            self.terrain_writer.add_scalar(
                "Curriculum/rough_env_ratio", ratio, completed,
            )
            self.terrain_writer.flush()
            # Any later reset at the rollout boundary uses the new schedule.
            self.unwrapped.terrain_rough_probability = clock.probability
        return result


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train Model-Based + Adaptive CP/Swing PPO."
    )

    parser.add_argument(
        "--num-envs",
        type=int,
        default=DEFAULT_NUM_ENVS,
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--resume",
        type=Path,
    )

    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path(DEFAULT_LOG_ROOT),
    )

    parser.add_argument(
        "--terrain",
        choices=TERRAIN_MODES,
        default="flat",
    )

    parser.add_argument(
        "--terrain-curriculum", action="store_true",
        help="Increase rough reset probability in mixed terrain training.",
    )

    args = parser.parse_args()

    if args.terrain_curriculum and args.terrain != "mixed":
        parser.error("--terrain-curriculum requires --terrain mixed")

    if args.num_envs < 1 or args.max_iterations < 1:
        parser.error(
            "num-envs and max-iterations must be positive."
        )

    if args.resume is not None:

        args.resume = args.resume.expanduser().resolve()

        if not args.resume.is_file():
            parser.error(
                f"Checkpoint not found: {args.resume}"
            )

    if not torch.cuda.is_available():
        parser.error("CUDA is not available.")

    return args


def main():

    args = parse_args()

    torch.cuda.set_device(torch.device(DEVICE))

    configure_torch_backends()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------
    # Environment and agent configuration
    # --------------------------------------------------

    cfg = get_env_cfg(
        num_envs=args.num_envs,
        terrain_mode=args.terrain,
        terrain_curriculum=args.terrain_curriculum,
    )

    cfg.seed = args.seed

    agent = get_ppo_cfg()

    agent.seed = args.seed
    agent.max_iterations = args.max_iterations

    samples = (
        args.num_envs
        * agent.num_steps_per_env
    )

    batches = agent.algorithm.num_mini_batches

    if samples < batches or samples % batches:
        raise ValueError(
            "Rollout size must be divisible "
            "by number of mini-batches."
        )

    # --------------------------------------------------
    # Logging directory
    # --------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    log_dir = (
        args.log_root.expanduser().resolve()
        / agent.experiment_name
        / f"{timestamp}_{agent.run_name}"
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------
    # Training information
    # --------------------------------------------------

    print(
        f"Device: {DEVICE} | "
        f"GPU: {torch.cuda.get_device_name(DEVICE)}"
    )

    print(
        f"Envs: {args.num_envs} | "
        f"dt: {CONTROL_DT} | "
        f"vx range: {VX_RANGE}"
    )

    print(f"Terrain: {args.terrain}")
    if args.terrain_curriculum:
        print(f"Terrain curriculum: flat warmup={FLAT_WARMUP_ITERATIONS}, "
              f"full mixed={MIXED_FULL_ITERATION}, "
              f"max rough probability={MAX_ROUGH_PROBABILITY:g}")
    print(f"Actor observations: {OBS_DIM}")
    print(f"Critic observations: {CRITIC_OBS_DIM}")

    print("Observation mode: Asymmetric Actor-Critic")

    print(
        f"Actor hidden layers: "
        f"{agent.actor.hidden_dims}"
    )

    print(
        f"Critic hidden layers: "
        f"{agent.critic.hidden_dims}"
    )

    print(
        f"Actions: {ACTION_DIM} | "
        "Gaussian -> tanh -> linear mapping"
    )

    print(
        "Rate penalty: squared change of requested actions "
        "(all 3 actions after tanh)"
    )

    print(
        f"Initial Gaussian STD: "
        f"{agent.actor.distribution_cfg['init_std']} | "
        f"Entropy coefficient: "
        f"{agent.algorithm.entropy_coef}"
    )

    print(
        f"CP gain: baseline/reset={CP_GAIN_NOMINAL}, "
        f"min={CP_GAIN_MIN}, max={CP_GAIN_MAX}"
    )

    print(
        f"Swing height (m): "
        f"baseline/reset={SWING_HEIGHT_NOMINAL}, "
        f"min={SWING_HEIGHT_MIN}, "
        f"max={SWING_HEIGHT_MAX}"
    )

    print(
        "Height update: first half of planned SSP "
        "(0 <= swing phase < 0.5); "
        "held during second half of SSP and DSP"
    )

    print(
        f"Rollout: {agent.num_steps_per_env}"
    )

    print(
        f"Samples/iter: {samples} | "
        f"Batch: {samples // batches}"
    )

    print(
        f"Seed: {args.seed} | "
        f"Target iterations: {args.max_iterations}"
    )

    print(f"Logs: {log_dir}")

    # --------------------------------------------------
    # Create environment and PPO runner
    # --------------------------------------------------

    env = None
    runner = None
    wrapped = None
    diagnostic_writer = None

    try:

        env = ModelBasedEnv(
            cfg,
            device=DEVICE,
        )

        validate_policy_env(env)

        wrapper_cls = (TerrainCurriculumVecEnv if args.terrain_curriculum
                       else DiagnosticVecEnv)
        wrapped = wrapper_cls(
            env,
            clip_actions=agent.clip_actions,
        )

        # --------------------------------------------------
        # Validate initial observation
        # --------------------------------------------------

        obs = wrapped.get_observations()

        for name, dim in (("policy", OBS_DIM), ("critic", CRITIC_OBS_DIM)):
            group_obs = obs[name]
            expected_shape = (args.num_envs, dim)
            if group_obs.shape != expected_shape:
                raise RuntimeError(
                    f"Invalid {name} observation shape: expected {expected_shape}, got {tuple(group_obs.shape)}"
                )
            if not torch.isfinite(group_obs).all():
                raise RuntimeError(f"Initial {name} observation contains NaN/Inf.")
            print(f"Initial {name} observation: {tuple(group_obs.shape)}")

        if not torch.equal(obs["policy"], obs["critic"][:, :OBS_DIM]):
            raise RuntimeError("Actor and Critic common observations differ.")
        runner = MjlabOnPolicyRunner(
            wrapped,
            asdict(agent),
            log_dir=str(log_dir),
            device=DEVICE,
        )

        runner.add_git_repo_to_log(__file__)

        # --------------------------------------------------
        # Resume training
        # --------------------------------------------------

        if args.resume is not None:

            # Checkpoint must match the current asymmetric
            # observation and network architecture.

            infos = runner.load(
                str(args.resume),
                map_location=DEVICE,
            )

            interrupted = (
                isinstance(infos, dict)
                and infos.get("interrupted", False)
            )

            if interrupted:

                print(
                    "[WARN] Resuming a possibly "
                    "incomplete iteration."
                )

            else:

                runner.current_learning_iteration += 1

            print(f"Loaded: {args.resume}")

            print(
                f"Start iteration: "
                f"{runner.current_learning_iteration}"
            )

        remaining = (
            args.max_iterations
            - runner.current_learning_iteration
        )

        if remaining <= 0:
            print("No remaining training iterations.")
            return

        # --------------------------------------------------
        # Adaptive diagnostics
        # --------------------------------------------------

        diagnostic_writer = SummaryWriter(
            log_dir=str(log_dir),
            filename_suffix=".adaptive",
        )

        wrapped.enable_training(
            actor=runner.alg.get_policy(),
            writer=diagnostic_writer,
            steps_per_iteration=agent.num_steps_per_env,
            start_iteration=runner.current_learning_iteration,
        )

        print(
            "Adaptive diagnostics: "
            "Actor / Action / Adaptive / CapturePoint"
        )

        # --------------------------------------------------
        # PPO training
        # --------------------------------------------------

        if args.terrain_curriculum:
            wrapped.enable_terrain_curriculum(
                writer=diagnostic_writer,
                steps_per_iteration=agent.num_steps_per_env,
                start_iteration=runner.current_learning_iteration,
                resume=args.resume is not None,
            )

        runner.learn(
            num_learning_iterations=remaining,
            init_at_random_ep_len=False,
        )

        print(
            "Final checkpoint:",
            log_dir
            / f"model_{runner.current_learning_iteration}.pt",
        )

    except KeyboardInterrupt:

        print("Training interrupted.")

        if runner is not None:

            path = (
                log_dir
                / f"model_interrupted_"
                  f"{runner.current_learning_iteration}.pt"
            )

            try:

                runner.save(
                    str(path),
                    infos={"interrupted": True},
                )

                print(
                    f"Interrupt checkpoint: {path}"
                )

            except Exception as exc:

                print(
                    f"Could not save interrupt checkpoint: "
                    f"{exc}"
                )

    finally:

        if wrapped is not None:
            wrapped.finish_diagnostics()

        if diagnostic_writer is not None:
            diagnostic_writer.close()

        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
