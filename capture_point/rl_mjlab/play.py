from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import mujoco
import torch

from mjlab.rl import (
    MjlabOnPolicyRunner,
    RslRlVecEnvWrapper,
)

from mjlab.utils.torch import (
    configure_torch_backends,
)

from mjlab.viewer import NativeMujocoViewer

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


# ============================================================
# 1. PLAY DEFAULTS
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
# 2. MUJOCO CONTACT VIEWER
# ============================================================

class ContactViewer(NativeMujocoViewer):
    """MuJoCo viewer with contact visualization."""

    def __init__(
        self,
        env,
        policy,
        force_scale: float = 1.0,
    ) -> None:

        super().__init__(
            env,
            policy,
        )

        self.force_scale = force_scale

    def setup(self) -> None:

        super().setup()

        assert self.viewer is not None

        assert self.mjm is not None

        with self.viewer.lock():

            flags = self.viewer.opt.flags

            # Display contact points.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
            ] = 1

            # Display contact forces.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
            ] = 1

            # Display the resultant contact force.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT
            ] = 0

            # Visualization scale only.

            self.mjm.vis.map.force *= (
                self.force_scale
            )

        self.viewer.sync(
            state_only=False,
        )

        print("[INFO] Contact points: ON")

        print("[INFO] Contact forces: ON")

        print(
            f"[INFO] Force visualization scale: "
            f"{self.force_scale}"
        )


# ============================================================
# 3. PLAY POLICY
# ============================================================

class PlayPolicy:
    """Unified policy for Model-Based and Residual RL."""

    def __init__(
        self,
        mode: str,
        actor=None,
    ) -> None:

        if mode not in PLAY_MODES:

            raise ValueError(
                f"Invalid play mode: {mode}"
            )

        if mode == "residual_rl" and actor is None:

            raise ValueError(
                "Residual RL requires a loaded actor."
            )

        self.mode = mode

        self.actor = actor

    @torch.no_grad()
    def __call__(
        self,
        obs,
    ) -> torch.Tensor:

        # ----------------------------------------------------
        # 3.1. MODEL-BASED ONLY
        # ----------------------------------------------------

        if self.mode == "model_based":

            return torch.zeros(
                (obs["actor"].shape[0], 10),
                dtype=torch.float32,
                device=obs["actor"].device,
            )

        # ----------------------------------------------------
        # 3.2. DETERMINISTIC RESIDUAL RL
        # ----------------------------------------------------

        return self.actor(
            obs,
            stochastic_output=False,
        )


# ============================================================
# 4. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Play Open Duck Mini V2 using "
            "Model-Based or Residual PPO."
        ),
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=PLAY_MODES,
        default=DEFAULT_MODE,
        help="Walking controller mode.",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        help=(
            "Checkpoint path or 'latest'. "
            "Not required in Model-Based mode."
        ),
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
        help=(
            "Simulation duration [s]. "
            "Use 0 to run until the viewer closes."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed.",
    )

    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path(DEFAULT_LOG_ROOT),
        help="Root directory for training logs.",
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
        help="Run without the MuJoCo viewer.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 4.1. VALIDATE ARGUMENTS
    # --------------------------------------------------------

    if not (
        VX_RANGE[0]
        <= args.vx
        <= VX_RANGE[1]
    ):

        parser.error(
            f"--vx must be in "
            f"[{VX_RANGE[0]}, {VX_RANGE[1]}] m/s."
        )

    if (
        not math.isfinite(args.duration)
        or args.duration < 0.0
    ):

        parser.error(
            "--duration must be finite and >= 0."
        )

    if (
        not math.isfinite(args.force_scale)
        or args.force_scale <= 0.0
    ):

        parser.error(
            "--force-scale must be finite and > 0."
        )

    if (
        args.headless
        and args.duration == 0.0
    ):

        parser.error(
            "Headless mode requires --duration > 0."
        )

    if not torch.cuda.is_available():

        parser.error(
            "CUDA is not available."
        )

    return args


# ============================================================
# 5. FIND CHECKPOINT
# ============================================================

def find_checkpoint(
    checkpoint: str,
    log_root: Path,
) -> Path:

    # --------------------------------------------------------
    # 5.1. EXPLICIT CHECKPOINT
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 5.2. LATEST COMPLETED CHECKPOINT
    # --------------------------------------------------------

    search_dir = (
        log_root.expanduser().resolve()
        / EXPERIMENT_NAME
    )

    candidates = [

        path

        for path in search_dir.glob(
            "*/model_*.pt"
        )

        if (
            path.is_file()
            and path.stem.removeprefix(
                "model_"
            ).isdigit()
        )
    ]

    if not candidates:

        raise FileNotFoundError(
            f"No completed PPO checkpoint found "
            f"under {search_dir}."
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
# 6. EVALUATION CONFIGURATION
# ============================================================

def get_evaluation_cfg(
    vx: float,
    seed: int,
):

    # Use the same environment as training.

    cfg = get_env_cfg(
        num_envs=NUM_ENVS,
        manual_commands=False,
    )

    cfg.seed = seed

    # --------------------------------------------------------
    # 6.1. FIX THE VELOCITY TARGET
    # --------------------------------------------------------

    twist = cfg.commands["twist"]

    twist.ranges.lin_vel_x = (
        vx,
        vx,
    )

    twist.ranges.lin_vel_y = (
        0.0,
        0.0,
    )

    twist.ranges.ang_vel_z = (
        0.0,
        0.0,
    )

    # --------------------------------------------------------
    # 6.2. WORLD-FRAME VELOCITY COMMAND
    # --------------------------------------------------------

    twist.rel_world_envs = 1.0

    twist.rel_forward_envs = 0.0

    twist.rel_standing_envs = 0.0

    twist.rel_heading_envs = 0.0

    twist.heading_command = False

    twist.init_velocity_prob = 0.0

    # Retain adaptive quintic velocity interpolation.

    twist.debug_vis = False

    # Disable curriculum updates during evaluation.

    cfg.curriculum = {}

    return cfg


# ============================================================
# 7. LOAD ACTOR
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

    # Load only the Actor state.
    #
    # Includes:
    # - MLP weights and biases.
    # - Observation normalization statistics.
    # - Gaussian distribution parameters.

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

    print(
        "[INFO] Actor loaded successfully."
    )

    print(
        "[INFO] Deterministic policy: ON."
    )

    print(
        "[INFO] Learning updates: OFF."
    )

    return actor


# ============================================================
# 8. VALIDATE ENVIRONMENT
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
            "Play requires the automatic "
            "SmoothVelocityCommand."
        )


# ============================================================
# 9. HEADLESS EVALUATION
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

    max_residual = torch.zeros(
        (),
        device=DEVICE,
    )

    print("\n[INFO] Starting headless evaluation.")

    for k in range(num_steps):

        # ----------------------------------------------------
        # 9.1. READ CURRENT MODEL-BASED REFERENCE
        # ----------------------------------------------------

        q_mb = manager.q_mb.clone()

        # ----------------------------------------------------
        # 9.2. COMPUTE RESIDUAL ACTION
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
        # 9.3. EXECUTE CONTROL STEP
        # ----------------------------------------------------

        obs, reward, dones, extras = (
            wrapped_env.step(action)
        )

        # ----------------------------------------------------
        # 9.4. VALIDATE APPLIED JOINT COMMANDS
        # ----------------------------------------------------

        # Reset environments contain newly initialized
        # action buffers, so exclude them from this check.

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

        if not torch.isfinite(
            obs["actor"]
        ).all():

            raise RuntimeError(
                f"Non-finite actor observation "
                f"at step {k}."
            )

        if not torch.isfinite(
            obs["critic"]
        ).all():

            raise RuntimeError(
                f"Non-finite critic observation "
                f"at step {k}."
            )

        if not torch.isfinite(reward).all():

            raise RuntimeError(
                f"Non-finite reward at step {k}."
            )

        # ----------------------------------------------------
        # 9.5. ACCUMULATE EVALUATION STATISTICS
        # ----------------------------------------------------

        total_reward += reward

        total_dones += dones

        max_residual = torch.maximum(
            max_residual,
            expected_delta_q.abs().max(),
        )

    # --------------------------------------------------------
    # 9.6. EVALUATION SUMMARY
    # --------------------------------------------------------

    print("\n===== HEADLESS EVALUATION SUMMARY =====")

    print(
        f"Mode: {policy.mode}"
    )

    print(
        f"Control steps: {num_steps}"
    )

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

    print(
        "\nHEADLESS EVALUATION COMPLETED."
    )


# ============================================================
# 10. MAIN PLAY FUNCTION
# ============================================================

def main() -> None:

    args = parse_args()

    # --------------------------------------------------------
    # 10.1. CONFIGURE TORCH AND CUDA
    # --------------------------------------------------------

    torch.cuda.set_device(
        torch.device(DEVICE)
    )

    configure_torch_backends()

    torch.manual_seed(
        args.seed
    )

    torch.cuda.manual_seed_all(
        args.seed
    )

    # --------------------------------------------------------
    # 10.2. CHECKPOINT SELECTION
    # --------------------------------------------------------

    checkpoint = None

    if args.mode == "residual_rl":

        checkpoint = find_checkpoint(
            checkpoint=args.checkpoint,
            log_root=args.log_root,
        )

    # --------------------------------------------------------
    # 10.3. SIMULATION DURATION
    # --------------------------------------------------------

    num_steps = (

        None

        if args.duration == 0.0

        else math.ceil(
            args.duration / CONTROL_DT
        )
    )

    # --------------------------------------------------------
    # 10.4. PRINT INFORMATION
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

    print(
        f"Control timestep  : {CONTROL_DT:.4f} s"
    )

    print(f"Action scale      : {ACTION_SCALE}")

    print("Action clipping   : None")

    print(f"Duration          : {args.duration} s")

    print(f"Control steps     : {num_steps}")

    print(f"Headless          : {args.headless}")

    print(f"Checkpoint        : {checkpoint}")

    print("=" * 65 + "\n")

    # --------------------------------------------------------
    # 10.5. CREATE EVALUATION ENVIRONMENT
    # --------------------------------------------------------

    cfg = get_evaluation_cfg(
        vx=args.vx,
        seed=args.seed,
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
        # 10.6. CREATE PLAY POLICY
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
        # 10.7. HEADLESS MODE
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
        # 10.8. MUJOCO VIEWER
        # ----------------------------------------------------

        print(
            "[INFO] Starting MuJoCo viewer."
        )

        print(
            "[INFO] Space: Pause / Resume"
        )

        print(
            "[INFO] Enter: Reset environment"
        )

        viewer = ContactViewer(
            env=wrapped_env,
            policy=policy,
            force_scale=args.force_scale,
        )

        viewer.run(
            num_steps=num_steps,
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