from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.rl import (
    MjlabOnPolicyRunner,
    RslRlVecEnvWrapper,
)

from mjlab.utils.torch import (
    configure_torch_backends,
)

from .env import ModelBasedEnv

from .env_cfg import (
    get_env_cfg,
    CONTROL_DT,
    ACTION_SCALE,
)

from .agent_cfg import (
    get_ppo_cfg,
    SEED,
    MAX_ITERATIONS,
)


# ============================================================
# 1. TRAINING DEFAULTS
# ============================================================

DEVICE = "cuda:0"

DEFAULT_NUM_ENVS = 256

DEFAULT_LOG_ROOT = "logs/rsl_rl"


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Train Open Duck Mini V2 using "
            "Model-Based + Residual PPO."
        ),
    )

    parser.add_argument(
        "--num-envs",
        type=int,
        default=DEFAULT_NUM_ENVS,
        help="Number of parallel simulation environments.",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help="Target total number of PPO iterations.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed.",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a saved PPO checkpoint.",
    )

    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path(DEFAULT_LOG_ROOT),
        help="Root directory for training logs.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 2.1. VALIDATE ARGUMENTS
    # --------------------------------------------------------

    if args.num_envs <= 0:

        parser.error(
            "--num-envs must be greater than zero."
        )

    if args.max_iterations <= 0:

        parser.error(
            "--max-iterations must be greater than zero."
        )

    if args.resume is not None:

        args.resume = (
            args.resume.expanduser().resolve()
        )

        if not args.resume.is_file():

            parser.error(
                f"Checkpoint not found: {args.resume}"
            )

    if not torch.cuda.is_available():

        parser.error(
            "CUDA is not available. "
            "Please check your CUDA installation."
        )

    return args


# ============================================================
# 3. TRAINING DIRECTORY
# ============================================================

def create_log_dir(
    log_root: Path,
    experiment_name: str,
    run_name: str,
) -> Path:

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    log_dir = (
        log_root.expanduser().resolve()
        / experiment_name
        / f"{timestamp}_{run_name}"
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return log_dir


# ============================================================
# 4. VALIDATE ENVIRONMENT
# ============================================================

def validate_environment(
    env: ModelBasedEnv,
) -> None:

    actor_dim = (
        env.observation_manager.group_obs_dim.get(
            "actor"
        )
    )

    critic_dim = (
        env.observation_manager.group_obs_dim.get(
            "critic"
        )
    )

    action_dim = (
        env.action_manager.total_action_dim
    )

    if actor_dim != (40,):

        raise RuntimeError(
            f"Expected actor observation dimension 40, "
            f"got {actor_dim}."
        )

    if critic_dim != (40,):

        raise RuntimeError(
            f"Expected critic observation dimension 40, "
            f"got {critic_dim}."
        )

    if action_dim != 10:

        raise RuntimeError(
            f"Expected action dimension 10, "
            f"got {action_dim}."
        )

    if env.manual_commands:

        raise RuntimeError(
            "Training requires automatic velocity commands."
        )

    if not env.cfg.auto_reset:

        raise RuntimeError(
            "Training requires automatic environment reset."
        )


# ============================================================
# 5. PRINT TRAINING INFORMATION
# ============================================================

def print_training_info(
    args: argparse.Namespace,
    agent_cfg,
    log_dir: Path,
) -> None:

    samples_per_iteration = (
        args.num_envs
        * agent_cfg.num_steps_per_env
    )

    num_mini_batches = (
        agent_cfg.algorithm.num_mini_batches
    )

    mini_batch_size = (
        samples_per_iteration // num_mini_batches
    )

    optimizer_steps = (
        agent_cfg.algorithm.num_learning_epochs
        * num_mini_batches
    )

    print("\n" + "=" * 65)

    print("OPEN DUCK MINI V2 - MODEL-BASED + RESIDUAL PPO")

    print("=" * 65)

    print(f"Device                 : {DEVICE}")

    print(
        f"GPU                    : "
        f"{torch.cuda.get_device_name(DEVICE)}"
    )

    print(f"Number of environments : {args.num_envs}")

    print(f"Random seed            : {args.seed}")

    print(f"Control timestep       : {CONTROL_DT:.4f} s")

    print(f"Actor observation      : 40")

    print(f"Critic observation     : 40")

    print(f"Action dimension       : 10")

    print(f"Action scale           : {ACTION_SCALE}")

    print(f"Action clipping        : None")

    print(
        f"Actor hidden layers    : "
        f"{agent_cfg.actor.hidden_dims}"
    )

    print(
        f"Critic hidden layers   : "
        f"{agent_cfg.critic.hidden_dims}"
    )

    print(
        f"Learning rate          : "
        f"{agent_cfg.algorithm.learning_rate}"
    )

    print(
        f"Steps per environment  : "
        f"{agent_cfg.num_steps_per_env}"
    )

    print(
        f"Samples per iteration  : "
        f"{samples_per_iteration}"
    )

    print(f"Mini-batch size        : {mini_batch_size}")

    print(f"Optimizer steps / iter : {optimizer_steps}")

    print(
        f"Maximum iterations     : "
        f"{args.max_iterations}"
    )

    print(
        f"Save interval          : "
        f"{agent_cfg.save_interval}"
    )

    print(f"Log directory          : {log_dir}")

    print("=" * 65 + "\n")


# ============================================================
# 6. MAIN TRAINING FUNCTION
# ============================================================

def main() -> None:

    args = parse_args()

    # --------------------------------------------------------
    # 6.1. CONFIGURE TORCH AND CUDA
    # --------------------------------------------------------

    torch.cuda.set_device(
        torch.device(DEVICE)
    )

    configure_torch_backends()

    torch.manual_seed(args.seed)

    torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------------
    # 6.2. ENVIRONMENT CONFIGURATION
    # --------------------------------------------------------

    env_cfg = get_env_cfg(
        num_envs=args.num_envs,
        manual_commands=False,
    )

    env_cfg.seed = args.seed

    # --------------------------------------------------------
    # 6.3. PPO CONFIGURATION
    # --------------------------------------------------------

    agent_cfg = get_ppo_cfg()

    agent_cfg.seed = args.seed

    agent_cfg.max_iterations = (
        args.max_iterations
    )

    agent_cfg.logger = "tensorboard"

    agent_cfg.upload_model = False

    agent_cfg.clip_actions = None

    # --------------------------------------------------------
    # 6.4. VALIDATE PPO BATCH SIZE
    # --------------------------------------------------------

    samples_per_iteration = (
        args.num_envs
        * agent_cfg.num_steps_per_env
    )

    num_mini_batches = (
        agent_cfg.algorithm.num_mini_batches
    )

    if (
        samples_per_iteration < num_mini_batches
        or samples_per_iteration % num_mini_batches != 0
    ):

        raise ValueError(
            "Invalid PPO batch size. "
            "The number of collected samples must be "
            "divisible by the number of mini-batches."
        )

    # --------------------------------------------------------
    # 6.5. CREATE LOG DIRECTORY
    # --------------------------------------------------------

    log_dir = create_log_dir(
        log_root=args.log_root,
        experiment_name=agent_cfg.experiment_name,
        run_name=agent_cfg.run_name,
    )

    print_training_info(
        args=args,
        agent_cfg=agent_cfg,
        log_dir=log_dir,
    )

    env = None

    runner = None

    # ========================================================
    # 7. INITIALIZE TRAINING PIPELINE
    # ========================================================

    try:

        # ----------------------------------------------------
        # 7.1. CREATE MODEL-BASED + RESIDUAL RL ENVIRONMENT
        # ----------------------------------------------------

        env = ModelBasedEnv(
            cfg=env_cfg,
            device=DEVICE,
        )

        validate_environment(env)

        # ----------------------------------------------------
        # 7.2. WRAP ENVIRONMENT FOR RSL-RL
        # ----------------------------------------------------

        wrapped_env = RslRlVecEnvWrapper(
            env,
            clip_actions=agent_cfg.clip_actions,
        )

        # The wrapper automatically resets the environment.

        obs = wrapped_env.get_observations()

        if not torch.isfinite(obs["actor"]).all():

            raise RuntimeError(
                "Initial actor observation contains NaN/Inf."
            )

        if not torch.isfinite(obs["critic"]).all():

            raise RuntimeError(
                "Initial critic observation contains NaN/Inf."
            )

        # ----------------------------------------------------
        # 7.3. CREATE PPO RUNNER
        # ----------------------------------------------------

        runner = MjlabOnPolicyRunner(
            wrapped_env,
            asdict(agent_cfg),
            log_dir=str(log_dir),
            device=DEVICE,
        )

        runner.add_git_repo_to_log(__file__)

        # ----------------------------------------------------
        # 7.4. RESUME FROM CHECKPOINT
        # ----------------------------------------------------

        if args.resume is not None:

            infos = runner.load(
                str(args.resume),
                map_location=DEVICE,
            )

            saved_iteration = (
                runner.current_learning_iteration
            )

            interrupted = (
                isinstance(infos, dict)
                and infos.get("interrupted", False)
            )

            if interrupted:

                # An interrupted checkpoint may contain
                # an incomplete PPO iteration.
                # Resume conservatively from its saved index.

                runner.current_learning_iteration = (
                    saved_iteration
                )

                print(
                    "[WARN] Resuming an interrupted checkpoint."
                )

            else:

                # RSL-RL stores the last completed
                # zero-based iteration index.

                runner.current_learning_iteration = (
                    saved_iteration + 1
                )

            print(
                f"[INFO] Loaded checkpoint: {args.resume}"
            )

            print(
                f"[INFO] Saved iteration: "
                f"{saved_iteration}"
            )

            print(
                f"[INFO] Environment common step counter: "
                f"{env.common_step_counter}"
            )

        # ----------------------------------------------------
        # 7.5. DETERMINE REMAINING ITERATIONS
        # ----------------------------------------------------

        start_iteration = (
            runner.current_learning_iteration
        )

        remaining_iterations = (
            args.max_iterations
            - start_iteration
        )

        if remaining_iterations <= 0:

            print(
                "[INFO] No remaining training iterations."
            )

            return

        print(
            f"[INFO] Start iteration: "
            f"{start_iteration}"
        )

        print(
            f"[INFO] Remaining iterations: "
            f"{remaining_iterations}"
        )

        # ====================================================
        # 8. PPO TRAINING
        # ====================================================

        print("\n[INFO] Starting PPO training...\n")

        runner.learn(
            num_learning_iterations=remaining_iterations,

            # Keep the Model-Based scheduler and
            # episode time synchronized.

            init_at_random_ep_len=False,
        )

        print("\n[INFO] Training completed.")

        final_checkpoint = (
            log_dir
            / f"model_{runner.current_learning_iteration}.pt"
        )

        print(
            f"[INFO] Final checkpoint: "
            f"{final_checkpoint}"
        )

        print(
            f"[INFO] Training logs: {log_dir}"
        )

    # ========================================================
    # 9. HANDLE MANUAL INTERRUPTION
    # ========================================================

    except KeyboardInterrupt:

        print(
            "\n[WARN] Training interrupted by Ctrl+C."
        )

        if runner is not None:

            checkpoint_path = (
                log_dir
                / (
                    "model_interrupted_"
                    f"{runner.current_learning_iteration}.pt"
                )
            )

            try:

                runner.save(
                    str(checkpoint_path),
                    infos={
                        "interrupted": True,
                    },
                )

                print(
                    f"[INFO] Interrupt checkpoint saved: "
                    f"{checkpoint_path}"
                )

            except Exception as exc:

                print(
                    f"[ERROR] Could not save checkpoint: "
                    f"{exc}"
                )

    # ========================================================
    # 10. RELEASE ENVIRONMENT
    # ========================================================

    finally:

        if env is not None:

            env.close()

        print("[INFO] Environment closed.")


if __name__ == "__main__":

    main()