from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.rl import (
    MjlabOnPolicyRunner,
    RslRlVecEnvWrapper,
)

from mjlab.utils.torch import configure_torch_backends

from .env import ModelBasedEnv

from .env_cfg import (
    get_env_cfg,
    CONTROL_DT,
    ACTION_SCALE,
    VX_RANGE,
)

from .agent_cfg import (
    get_ppo_cfg,
    SEED,
    EXPERIMENT_NAME,
)

from .walk_visualizer import (
    WalkVisualizer,
    get_contact_wrench_cfg,
)


# ============================================================
# 1. PLAY CONFIGURATION
# ============================================================

DEVICE = "cuda:0"

NUM_ENVS = 1

DEFAULT_VX = 0.06

DEFAULT_DURATION = 20.0

DEFAULT_LOG_ROOT = "logs/rsl_rl"

DEFAULT_MODE = "residual_rl"

PLAY_MODES = (
    "model_based",
    "residual_rl",
)


# ============================================================
# 2. PLAY POLICY
# ============================================================

class PlayPolicy:
    """Model-Based or deterministic Residual RL policy."""

    def __init__(
        self,
        mode: str,
        actor=None,
    ) -> None:

        if mode not in PLAY_MODES:

            raise ValueError(
                f"Invalid mode: {mode}"
            )

        if mode == "residual_rl" and actor is None:

            raise ValueError(
                "Residual RL requires a loaded actor."
            )

        self.mode = mode

        self.actor = actor

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:

        # Model-Based only:
        # q_cmd = q_MB

        if self.mode == "model_based":

            return torch.zeros(
                (obs["actor"].shape[0], 10),
                dtype=torch.float32,
                device=obs["actor"].device,
            )

        # Deterministic Residual RL:
        # q_cmd = q_MB + alpha * actor_mean

        return self.actor(
            obs,
            stochastic_output=False,
        )


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Open Duck Mini V2 - "
            "Model-Based and Residual RL evaluation."
        ),
    )

    parser.add_argument(
        "--mode",
        choices=PLAY_MODES,
        default=DEFAULT_MODE,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        help="Checkpoint path or 'latest'.",
    )

    parser.add_argument(
        "--vx",
        type=float,
        default=DEFAULT_VX,
        help="Desired forward velocity [m/s].",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help="Simulation duration [s]. 0 = unlimited.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path(DEFAULT_LOG_ROOT),
        help="Root directory containing PPO checkpoints.",
    )

    parser.add_argument(
        "--force-scale",
        type=float,
        default=1.0,
        help="Contact force visualization scale.",
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without MuJoCo viewer.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 3.1. VALIDATE VELOCITY COMMAND
    # --------------------------------------------------------

    if not VX_RANGE[0] <= args.vx <= VX_RANGE[1]:

        parser.error(
            f"--vx must be in "
            f"[{VX_RANGE[0]}, {VX_RANGE[1]}] m/s."
        )

    # --------------------------------------------------------
    # 3.2. VALIDATE SIMULATION DURATION
    # --------------------------------------------------------

    if (
        not math.isfinite(args.duration)
        or args.duration < 0.0
    ):

        parser.error(
            "--duration must be finite and >= 0."
        )

    # --------------------------------------------------------
    # 3.3. VALIDATE VISUALIZATION SCALE
    # --------------------------------------------------------

    if (
        not math.isfinite(args.force_scale)
        or args.force_scale <= 0.0
    ):

        parser.error(
            "--force-scale must be finite and > 0."
        )

    if args.headless and args.duration == 0.0:

        parser.error(
            "Headless mode requires --duration > 0."
        )

    # --------------------------------------------------------
    # 3.4. VALIDATE CUDA
    # --------------------------------------------------------

    if not torch.cuda.is_available():

        parser.error(
            "CUDA is not available."
        )

    return args


# ============================================================
# 4. CHECKPOINT SELECTION
# ============================================================

def find_checkpoint(
    checkpoint: str,
    log_root: Path,
) -> Path:

    # Explicit checkpoint.

    if checkpoint != "latest":

        path = (
            Path(checkpoint)
            .expanduser()
            .resolve()
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        return path

    # Automatically select the latest completed checkpoint.

    search_dir = (
        log_root.expanduser().resolve()
        / EXPERIMENT_NAME
    )

    candidates = [
        path
        for path in search_dir.glob("*/model_*.pt")
        if (
            path.is_file()
            and path.stem.removeprefix("model_").isdigit()
        )
    ]

    if not candidates:

        raise FileNotFoundError(
            f"No PPO checkpoint found under {search_dir}."
        )

    return max(
        candidates,

        key=lambda path: (
            path.stat().st_mtime_ns,
            int(
                path.stem.removeprefix(
                    "model_"
                )
            ),
        ),
    )


# ============================================================
# 5. EVALUATION ENVIRONMENT CONFIGURATION
# ============================================================

def get_evaluation_cfg(
    vx: float,
    seed: int,
    enable_visualization: bool,
):

    # Use the same environment as training.

    cfg = get_env_cfg(
        num_envs=NUM_ENVS,
        manual_commands=False,
    )

    cfg.seed = seed

    # --------------------------------------------------------
    # 5.1. FIXED VELOCITY COMMAND
    # --------------------------------------------------------

    twist = cfg.commands["twist"]

    twist.ranges.lin_vel_x = (vx, vx)

    twist.ranges.lin_vel_y = (0.0, 0.0)

    twist.ranges.ang_vel_z = (0.0, 0.0)

    # --------------------------------------------------------
    # 5.2. WORLD-FRAME VELOCITY COMMAND
    # --------------------------------------------------------

    twist.rel_world_envs = 1.0

    twist.rel_forward_envs = 0.0

    twist.rel_standing_envs = 0.0

    twist.rel_heading_envs = 0.0

    twist.heading_command = False

    twist.init_velocity_prob = 0.0

    twist.debug_vis = False

    # Keep adaptive quintic velocity interpolation.

    cfg.curriculum = {}

    # --------------------------------------------------------
    # 5.3. VISUALIZATION CONTACT SENSOR
    # --------------------------------------------------------

    # Add the contact wrench sensor only when opening
    # the MuJoCo viewer.
    #
    # The sensor is not used by the actor, critic
    # or reward function.

    if enable_visualization:

        cfg.scene.sensors = (
            *cfg.scene.sensors,
            get_contact_wrench_cfg(),
        )

    return cfg


# ============================================================
# 6. LOAD ACTOR
# ============================================================

def load_actor(
    wrapped_env,
    checkpoint: Path,
):

    agent_cfg = get_ppo_cfg()

    agent_cfg.clip_actions = None

    agent_cfg.logger = "tensorboard"

    agent_cfg.upload_model = False

    runner = MjlabOnPolicyRunner(
        wrapped_env,

        asdict(agent_cfg),

        log_dir=None,

        device=DEVICE,
    )

    # Load the actor weights, observation normalization
    # statistics and Gaussian distribution parameters.

    runner.load(
        str(checkpoint),

        load_cfg={
            "actor": True,
        },

        strict=True,

        map_location=DEVICE,
    )

    actor = runner.get_inference_policy(
        device=DEVICE,
    )

    actor.eval()

    actor.requires_grad_(False)

    print("[INFO] Actor loaded successfully.")

    print("[INFO] Deterministic policy: ON.")

    print("[INFO] Learning updates: OFF.")

    return actor


# ============================================================
# 7. VALIDATE ENVIRONMENT
# ============================================================

def validate_environment(
    env: ModelBasedEnv,
) -> None:

    actor_dim = (
        env.observation_manager
        .group_obs_dim["actor"]
    )

    critic_dim = (
        env.observation_manager
        .group_obs_dim["critic"]
    )

    action_dim = (
        env.action_manager.total_action_dim
    )

    if (
        actor_dim != (40,)
        or critic_dim != (40,)
        or action_dim != 10
    ):

        raise RuntimeError(
            "Invalid environment dimensions: "
            f"actor={actor_dim}, "
            f"critic={critic_dim}, "
            f"action={action_dim}."
        )

    if env.manual_commands:

        raise RuntimeError(
            "Play requires SmoothVelocityCommand."
        )


# ============================================================
# 8. HEADLESS EVALUATION
# ============================================================

@torch.no_grad()
def run_headless(
    wrapped_env,
    policy: PlayPolicy,
    num_steps: int,
) -> None:

    env = wrapped_env.unwrapped

    manager = env.model_based_manager

    action_term = env.action_manager.get_term(
        "residual_action"
    )

    obs = wrapped_env.get_observations()

    total_reward = torch.zeros(
        NUM_ENVS,
        device=DEVICE,
    )

    total_dones = torch.zeros(
        NUM_ENVS,
        dtype=torch.long,
        device=DEVICE,
    )

    total_failures = 0

    total_timeouts = 0

    max_residual = torch.zeros(
        (),
        device=DEVICE,
    )

    print("\n[INFO] Starting headless evaluation.")

    for k in range(num_steps):

        # ----------------------------------------------------
        # 8.1. CURRENT MODEL-BASED REFERENCE
        # ----------------------------------------------------

        q_mb = manager.q_mb.clone()

        # ----------------------------------------------------
        # 8.2. COMPUTE RESIDUAL ACTION
        # ----------------------------------------------------

        action = policy(obs)

        if action.shape != (NUM_ENVS, 10):

            raise RuntimeError(
                f"Invalid action shape: "
                f"{action.shape}"
            )

        if not torch.isfinite(action).all():

            raise RuntimeError(
                f"Non-finite action at step {k}."
            )

        expected_delta_q = (
            ACTION_SCALE * action
        )

        expected_q_cmd = (
            q_mb + expected_delta_q
        )

        # ----------------------------------------------------
        # 8.3. EXECUTE CONTROL STEP
        # ----------------------------------------------------

        obs, reward, dones, extras = (
            wrapped_env.step(action)
        )

        # ----------------------------------------------------
        # 8.4. VALIDATE JOINT COMMAND
        # ----------------------------------------------------

        active = ~dones.bool()

        if active.any():

            torch.testing.assert_close(
                action_term.delta_q[active],
                expected_delta_q[active],
            )

            torch.testing.assert_close(
                action_term.q_cmd[active],
                expected_q_cmd[active],
            )

        # ----------------------------------------------------
        # 8.5. VALIDATE OBSERVATION AND REWARD
        # ----------------------------------------------------

        if not torch.isfinite(obs["actor"]).all():

            raise RuntimeError(
                f"Non-finite actor observation at step {k}."
            )

        if not torch.isfinite(obs["critic"]).all():

            raise RuntimeError(
                f"Non-finite critic observation at step {k}."
            )

        if not torch.isfinite(reward).all():

            raise RuntimeError(
                f"Non-finite reward at step {k}."
            )

        # ----------------------------------------------------
        # 8.6. ACCUMULATE STATISTICS
        # ----------------------------------------------------

        total_reward += reward

        total_dones += dones

        max_residual = torch.maximum(
            max_residual,
            expected_delta_q.abs().max(),
        )

        # Separate failure termination from timeout.

        if dones.any():

            tm = env.termination_manager

            failures = int(
                tm.terminated.sum().item()
            )

            timeouts = int(
                tm.time_outs.sum().item()
            )

            total_failures += failures

            total_timeouts += timeouts

            reasons = [
                name
                for name in tm.active_terms
                if bool(tm.get_term(name)[0].item())
            ]

            print(
                f"[RESET] Step {k + 1}/{num_steps}, "
                f"time={(k + 1) * CONTROL_DT:.3f} s, "
                f"reasons={reasons}"
            )

    # --------------------------------------------------------
    # 8.7. EVALUATION SUMMARY
    # --------------------------------------------------------

    print("\n===== HEADLESS EVALUATION SUMMARY =====")

    print(f"Mode: {policy.mode}")

    print(f"Control steps: {num_steps}")

    print(
        f"Simulation time: "
        f"{num_steps * CONTROL_DT:.3f} s"
    )

    print(
        f"Accumulated reward: "
        f"{total_reward.tolist()}"
    )

    print(
        f"Episode resets: "
        f"{total_dones.tolist()}"
    )

    print(
        f"Failure terminations: "
        f"{total_failures}"
    )

    print(
        f"Episode timeouts: "
        f"{total_timeouts}"
    )

    print(
        f"Maximum residual correction: "
        f"{max_residual.item():.6f} rad"
    )

    print(
        f"Maximum residual correction: "
        f"{torch.rad2deg(max_residual).item():.4f} deg"
    )

    print(
        f"Final Model-Based validity: "
        f"{manager.output.valid.tolist()}"
    )

    print(
        f"Final velocity command: "
        f"{env.velocity_command.tolist()}"
    )

    print("\nHEADLESS EVALUATION COMPLETED.")


# ============================================================
# 9. MAIN FUNCTION
# ============================================================

def main() -> None:

    args = parse_args()

    # --------------------------------------------------------
    # 9.1. CONFIGURE CUDA AND RANDOM SEED
    # --------------------------------------------------------

    torch.cuda.set_device(
        torch.device(DEVICE)
    )

    configure_torch_backends()

    torch.manual_seed(args.seed)

    torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------------
    # 9.2. SELECT CHECKPOINT
    # --------------------------------------------------------

    checkpoint = None

    if args.mode == "residual_rl":

        checkpoint = find_checkpoint(
            checkpoint=args.checkpoint,
            log_root=args.log_root,
        )

    # --------------------------------------------------------
    # 9.3. SIMULATION DURATION
    # --------------------------------------------------------

    num_steps = (
        None
        if args.duration == 0.0
        else math.ceil(
            args.duration / CONTROL_DT
        )
    )

    # --------------------------------------------------------
    # 9.4. PRINT EVALUATION INFORMATION
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("OPEN DUCK MINI V2 - WALKING EVALUATION")

    print("=" * 65)

    print(f"Mode              : {args.mode}")

    print(f"Device            : {DEVICE}")

    print(f"Number of envs    : {NUM_ENVS}")

    print(f"Random seed       : {args.seed}")

    print(f"Target vx         : {args.vx:.3f} m/s")

    print("Target vy         : 0.000 m/s")

    print(f"Control timestep  : {CONTROL_DT:.4f} s")

    print(f"Action scale      : {ACTION_SCALE}")

    print("Action clipping   : None")

    print(f"Duration          : {args.duration} s")

    print(f"Control steps     : {num_steps}")

    print(f"Headless          : {args.headless}")

    print(f"Checkpoint        : {checkpoint}")

    print(
        "Walk visualization: "
        f"{'OFF' if args.headless else 'ON'}"
    )

    print("CSV logging       : OFF")

    print("=" * 65 + "\n")

    # --------------------------------------------------------
    # 9.5. CREATE ENVIRONMENT
    # --------------------------------------------------------

    cfg = get_evaluation_cfg(
        vx=args.vx,

        seed=args.seed,

        enable_visualization=not args.headless,
    )

    env = None

    try:

        env = ModelBasedEnv(
            cfg=cfg,
            device=DEVICE,
        )

        validate_environment(env)

        wrapped_env = RslRlVecEnvWrapper(
            env,
            clip_actions=None,
        )

        # ----------------------------------------------------
        # 9.6. CREATE POLICY
        # ----------------------------------------------------

        actor = None

        if args.mode == "residual_rl":

            actor = load_actor(
                wrapped_env=wrapped_env,

                checkpoint=checkpoint,
            )

        policy = PlayPolicy(
            mode=args.mode,
            actor=actor,
        )

        # ----------------------------------------------------
        # 9.7. HEADLESS EVALUATION
        # ----------------------------------------------------

        if args.headless:

            assert num_steps is not None

            run_headless(
                wrapped_env=wrapped_env,

                policy=policy,

                num_steps=num_steps,
            )

            return

        # ----------------------------------------------------
        # 9.8. MUJOCO WALK VISUALIZER
        # ----------------------------------------------------

        print(
            "[INFO] Starting walking visualizer."
        )

        print(
            "[INFO] Space: Pause / Resume"
        )

        print(
            "[INFO] Enter: Reset environment"
        )

        viewer = WalkVisualizer(
            env=wrapped_env,

            policy=policy,

            force_scale=args.force_scale,
        )

        viewer.run(
            num_steps=num_steps,
        )

        # ----------------------------------------------------
        # 9.9. VIEWER SUMMARY
        # ----------------------------------------------------

        status = viewer.get_status()

        print("\n===== VIEWER SUMMARY =====")

        print(
            f"Viewer step counter: "
            f"{status.step_count}"
        )

        print(
            f"Automatic resets: "
            f"{viewer.auto_reset_count}"
        )

        print(
            f"Manual resets: "
            f"{viewer.manual_reset_count}"
        )

        print("[INFO] Viewer closed.")

    except KeyboardInterrupt:

        print(
            "\n[INFO] Evaluation interrupted."
        )

    finally:

        if env is not None:

            env.close()

        print(
            "[INFO] Environment closed."
        )


if __name__ == "__main__":

    main()