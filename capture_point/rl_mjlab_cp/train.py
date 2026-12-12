from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from torch.utils.tensorboard import SummaryWriter

from mjlab.utils.torch import configure_torch_backends

from .env import ModelBasedEnv, validate_policy_env
from .terrain_cfg import TERRAIN_MODES
from .terrain_curriculum import (
    TerrainCurriculumClock, rough_probability, FLAT_WARMUP_ITERATIONS,
    MIXED_FULL_ITERATION, MAX_ROUGH_PROBABILITY,
)

from .reward_curriculum import apply_reward_weights
from .rewards import cp_constraint_violations
from .adaptive_action import (
    STEP_TICKS_NOMINAL, STEP_CONTROL_DT, bound_action, map_parameters,
)

from .env_cfg import (
    JOINT_NAMES,
    get_env_cfg,
    CONTROL_DT,
    ENABLE_RANDOM_PUSH,
    RANDOM_PUSH_CFG,
    TRACKING_VEL_STD_X,
    TRACKING_VEL_STD_Y,
    CP_VIOLATION_SCALE,
    REWARD_WEIGHTS,
    VX_RANGE,
    OBS_DIM,
    CRITIC_OBS_DIM,
    ACTION_DIM,
    CP_GAIN_MIN,
    CP_GAIN_MAX,
    CP_GAIN_NOMINAL,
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

# Training terrain is configured here, not through CLI flags.
TRAIN_TERRAIN_MODE = "flat"
TRAIN_TERRAIN_CURRICULUM = False


class GainRolloutStats:
    """Streaming population moments on-device, with no extra Actor forward.

    Groups: executed gains on valid ticks; executed gains on CP-eligible
    ticks; deterministic (Gaussian mean mapped through tanh) gains on
    the same eligible ticks. All statistics pool environments and time.
    """

    GROUPS = ("GainApplied", "GainEligible", "GainDeterministicEligible")
    EDGE_TOL = 0.05  # near-bound band, fraction of physical gain interval

    def __init__(self, device):
        self.count = torch.zeros(3, device=device)
        # Rows: sum, sum of squares, near lower, near upper.
        self.moments = torch.zeros((3, 4, 2), device=device)
        self.minimum = torch.full((3, 2), float("inf"), device=device)
        self.maximum = torch.full((3, 2), -float("inf"), device=device)
        self.exploration_sq = torch.zeros(2, device=device)
        self.lo = torch.tensor(CP_GAIN_MIN, device=device, dtype=torch.float32)
        self.hi = torch.tensor(CP_GAIN_MAX, device=device, dtype=torch.float32)

    @torch.no_grad()
    def update(self, applied, deterministic, valid, eligible):
        valid = valid.bool()
        eligible = eligible.bool() & valid
        # Exclude nonfinite rows independently of normal controller validity.
        valid = valid & torch.isfinite(applied).all(dim=1)
        eligible = eligible & valid & torch.isfinite(deterministic).all(dim=1)
        margin = self.EDGE_TOL * (self.hi - self.lo)
        for i, (gain, mask) in enumerate(((applied, valid), (applied, eligible),
                                           (deterministic, eligible))):
            m = mask[:, None]
            safe = torch.where(m, gain, 0.0)
            self.count[i] += mask.float().sum()
            self.moments[i] += torch.stack((
                safe.sum(dim=0), safe.square().sum(dim=0),
                (m & (gain <= self.lo + margin)).float().sum(dim=0),
                (m & (gain >= self.hi - margin)).float().sum(dim=0),
            ))
            self.minimum[i] = torch.minimum(self.minimum[i],
                torch.where(m, gain, float("inf")).amin(dim=0))
            self.maximum[i] = torch.maximum(self.maximum[i],
                torch.where(m, gain, -float("inf")).amax(dim=0))
        delta = torch.where(eligible[:, None], applied - deterministic, 0.0)
        self.exploration_sq += delta.square().sum(dim=0)

    def logs(self):
        # One packed device-to-host transfer per rollout for these metrics.
        values = torch.cat((self.count.flatten(), self.moments.flatten(),
                            self.minimum.flatten(), self.maximum.flatten(),
                            self.exploration_sq)).cpu().tolist()
        counts = values[:3]
        out = {}
        for i, prefix in enumerate(self.GROUPS):
            n = counts[i]
            out[f"{prefix}/sample_count"] = n
            if n <= 0:
                continue
            for j, axis in enumerate(("x", "y")):
                idx = 3 + i * 8 + j
                mean = values[idx] / n
                variance = max(0.0, values[idx + 2] / n - mean ** 2)
                out[f"{prefix}/mean_{axis}"] = mean
                out[f"{prefix}/std_{axis}"] = variance ** 0.5
                out[f"{prefix}/min_{axis}"] = values[27 + i * 2 + j]
                out[f"{prefix}/max_{axis}"] = values[33 + i * 2 + j]
                out[f"{prefix}/near_lower_ratio_{axis}"] = values[idx + 4] / n
                out[f"{prefix}/near_upper_ratio_{axis}"] = values[idx + 6] / n
        if counts[1] > 0:
            for j, axis in enumerate(("x", "y")):
                out[f"GainExplorationEligible/rms_{axis}"] = (
                    max(0.0, values[39 + j] / counts[1])) ** 0.5
        if counts[0] > 0:
            out["GainEligible/fraction_of_valid_ticks"] = counts[1] / counts[0]
        return out

    def reset(self):
        self.count.zero_()
        self.moments.zero_()
        self.minimum.fill_(float("inf"))
        self.maximum.fill_(-float("inf"))
        self.exploration_sq.zero_()


class TrainingVecEnv(RslRlVecEnvWrapper):
    """One clock for all curricula; compact rollout-level training metrics.

    RewardManager's MJLab 1.6.1 _step_reward retains the executed, weighted
    reward rates even after partial auto-reset. Read those rates to recover
    the original penalties without evaluating physics or the Actor again.
    """

    def __init__(self, env, clip_actions=None):
        self.clock = None
        self.writer = None
        self.weights = None
        self.sums = None
        self.gain_stats = None
        self.diagnostic_actor = None
        super().__init__(env, clip_actions=clip_actions)

    def _apply_schedule(self):
        self.weights = apply_reward_weights(
            self.unwrapped.reward_manager, self.clock.iteration)
        if TRAIN_TERRAIN_CURRICULUM:
            self.unwrapped.terrain_rough_probability = self.clock.probability

    def enable_curricula(self, writer, steps_per_iteration, start_iteration,
                         resume=False, actor=None):
        if self.clock is not None:
            raise RuntimeError("Training curricula already enabled")
        self.clock = TerrainCurriculumClock(
            int(start_iteration), int(steps_per_iteration))
        self.writer = writer
        if actor is None:
            raise ValueError("Gain diagnostics require the PPO actor")
        self.diagnostic_actor = actor
        self.gain_stats = GainRolloutStats(self.device)
        manager = self.unwrapped.reward_manager
        self.action_idx = manager.active_terms.index("action_rate_l2")
        self.torque_idx = manager.active_terms.index("joint_torques_l2")
        self.ang_vel_idx = manager.active_terms.index("base_ang_vel_l2")
        if not hasattr(manager, "_step_reward"):
            raise RuntimeError("Expected MJLab 1.6.1 RewardManager._step_reward")
        self.step_limit = torch.as_tensor(
            self.unwrapped.model_based_manager.config.step_limit,
            device=self.device, dtype=torch.float32)
        self.sums = torch.zeros(13, device=self.device, dtype=torch.float32)
        self._apply_schedule()
        # Restore schedule before initial resumed episodes and observations.
        if resume:
            self.reset()
        print(f"Curricula: iteration {self.clock.iteration}, weights={self.weights}")

    @torch.no_grad()
    def step(self, actions):
        if self.clock is None:
            return super().step(actions)
        env = self.unwrapped
        # PPO.act has already populated output_mean for this exact action.
        # Map it before physics and auto-reset; never call Actor again.
        mean = self.diagnostic_actor.output_mean.detach()
        if mean.shape != actions.shape:
            raise RuntimeError("Actor mean/action shape mismatch")
        deterministic_gain = map_parameters(bound_action(mean)).to(self.device)
        result = super().step(actions)
        output = env.model_based_manager.output
        if output is None:
            raise RuntimeError("Missing executed Model-Based output")
        rates = env.reward_manager._step_reward
        action_l2 = rates[:, self.action_idx] / self.weights["action_rate_l2"]
        torque_l2 = rates[:, self.torque_idx] / self.weights["joint_torques_l2"]
        ang_vel_l2 = rates[:, self.ang_vel_idx] / REWARD_WEIGHTS["base_ang_vel_l2"]
        cp, width_violation, cp_excess = cp_constraint_violations(output)
        # Both means include zero-violation eligible ticks. CP magnitude is
        # the Euclidean norm of excess correction (not RMS over axes).
        width_mm = width_violation * 1000.0
        cp_excess_mm = torch.linalg.vector_norm(cp_excess, dim=1) * 1000.0
        # Ignore sub-micrometre numerical differences in event counts only.
        width_violated = cp & (width_violation > 1e-6)
        cp_violated = cp & (cp_excess.abs() > 1e-6).any(dim=1)
        saturated = (output.cp_limited.abs() >= self.step_limit - 1e-6).any(dim=1)
        valid = output.valid.bool()
        self.gain_stats.update(output.cp_gain, deterministic_gain, valid, cp)
        self.sums += torch.stack((
            output.cp_gain[:, 0].sum(), output.cp_gain[:, 1].sum(),
            (cp & saturated).float().sum(), cp.float().sum(),
            action_l2.sum(), torque_l2.sum(), ang_vel_l2.sum(),
            width_mm.sum(), width_violated.float().sum(),
            cp_excess_mm.sum(), cp_violated.float().sum(),
            (valid & ((output.swing_height - SWING_HEIGHT_NOMINAL).abs() > 1e-6)).float().sum(),
            (valid & (output.step_ticks != STEP_TICKS_NOMINAL)).float().sum(),
        ))
        completed = self.clock.advance()
        if completed is not None:
            self._log_rollout(completed)
            self.sums.zero_()
            self.gain_stats.reset()
            self._apply_schedule()
        return result

    def _log_rollout(self, iteration):
        a = self.sums.cpu().tolist()
        n = self.num_envs * self.clock.steps_per_iteration
        # Keep the normal PPO / Episode_Reward logs provided by the runner.
        logs = {
            "Adaptive/mean_gain_x": a[0] / n,
            "Adaptive/mean_gain_y": a[1] / n,
            "Action/rate_l2": a[4] / n,
            "Adaptive/base_ang_vel_rms_rad_s": max(0.0, a[6] / (3 * n)) ** 0.5,
            "Actuator/torque_rms_nm": max(0.0, a[5] / (n * len(JOINT_NAMES))) ** 0.5,
            "Curriculum/action_rate_weight": self.weights["action_rate_l2"],
            "Curriculum/joint_torque_weight": self.weights["joint_torques_l2"],
            "Fixed/swing_height_mismatch_ratio": a[11] / n,
            "Fixed/step_ticks_mismatch_ratio": a[12] / n,
        }
        for name, numerator in (
            ("CapturePoint/saturation_ratio", a[2]),
            ("Adaptive/width_violation_mean_mm", a[7]),
            ("Adaptive/width_violation_ratio", a[8]),
            ("Adaptive/cp_step_limit_violation_mean_mm", a[9]),
            ("Adaptive/cp_step_limit_violation_ratio", a[10]),
        ):
            if a[3] > 0:
                logs[name] = numerator / a[3]
        if TRAIN_TERRAIN_MODE == "mixed":
            # The clock has advanced; use the iteration just completed.
            logs["Curriculum/rough_probability"] = (
                rough_probability(iteration) if TRAIN_TERRAIN_CURRICULUM else 0.5)
            logs["Curriculum/rough_env_ratio"] = (
                self.unwrapped.scene.terrain.terrain_types == 1).float().mean().item()
        logs.update(self.gain_stats.logs())
        for name, value in logs.items():
            self.writer.add_scalar(name, value, iteration)
        self.writer.flush()


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train Model-Based + Adaptive CP PPO (2 actions)."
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

    args = parser.parse_args()

    if TRAIN_TERRAIN_MODE not in TERRAIN_MODES:
        parser.error("Invalid TRAIN_TERRAIN_MODE in train.py")
    if TRAIN_TERRAIN_CURRICULUM and TRAIN_TERRAIN_MODE != "mixed":
        parser.error("TRAIN_TERRAIN_CURRICULUM requires mixed terrain")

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
        terrain_mode=TRAIN_TERRAIN_MODE,
        terrain_curriculum=TRAIN_TERRAIN_CURRICULUM,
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

    print(f"Terrain: {TRAIN_TERRAIN_MODE}")
    if TRAIN_TERRAIN_CURRICULUM:
        print(f"Terrain curriculum: flat warmup={FLAT_WARMUP_ITERATIONS}, "
              f"full mixed={MIXED_FULL_ITERATION}, "
              f"max rough probability={MAX_ROUGH_PROBABILITY:g}")
    print(f"Actor observations: {OBS_DIM}")
    print(f"Critic observations: {CRITIC_OBS_DIM}")

    print("Observation mode: Asymmetric Actor-Critic")
    print(f"Velocity tracking sigma (m/s): X={TRACKING_VEL_STD_X}, Y={TRACKING_VEL_STD_Y}")
    print(f"Body angular velocity XYZ L2 weight={REWARD_WEIGHTS['base_ang_vel_l2']}")
    print(f"CP constraint violation scale (m): {CP_VIOLATION_SCALE}; "
          f"width weight={REWARD_WEIGHTS['step_width_violation_l2']}, "
          f"step limit weight={REWARD_WEIGHTS['cp_step_limit_violation_l2']}")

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
        "Gaussian -> tanh -> linear CP gain mapping"
    )

    print(
        "Rate penalty: squared change of requested actions "
        "(both CP gain actions after tanh)"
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

    print(f"Fixed swing height (m): {SWING_HEIGHT_NOMINAL}")
    print(f"Fixed step duration (s): {STEP_TICKS_NOMINAL * STEP_CONTROL_DT}")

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
            push_cfg=RANDOM_PUSH_CFG if ENABLE_RANDOM_PUSH else None,
        )

        validate_policy_env(env)

        wrapped = TrainingVecEnv(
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

        wrapped.enable_curricula(
            writer=diagnostic_writer,
            steps_per_iteration=agent.num_steps_per_env,
            start_iteration=runner.current_learning_iteration,
            resume=args.resume is not None,
            actor=runner.alg.get_policy(),
        )

        print("Compact training diagnostics enabled.")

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

        if diagnostic_writer is not None:
            diagnostic_writer.close()

        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
