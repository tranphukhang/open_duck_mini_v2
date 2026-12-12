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
from .adaptive_action import STEP_TICKS_MIN, STEP_TICKS_NOMINAL, STEP_TICKS_MAX

from .env_cfg import (
    JOINT_NAMES,
    get_env_cfg,
    CONTROL_DT,
    TRACKING_VEL_STD_X,
    TRACKING_VEL_STD_Y,
    CP_VIOLATION_SCALE,
    FEET_AIR_TIME_MIN,
    FEET_AIR_TIME_MAX,
    REWARD_WEIGHTS,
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

# Training terrain is configured here, not through CLI flags.
TRAIN_TERRAIN_MODE = "flat"
TRAIN_TERRAIN_CURRICULUM = False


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
        super().__init__(env, clip_actions=clip_actions)

    def _apply_schedule(self):
        self.weights = apply_reward_weights(
            self.unwrapped.reward_manager, self.clock.iteration)
        if TRAIN_TERRAIN_CURRICULUM:
            self.unwrapped.terrain_rough_probability = self.clock.probability

    def enable_curricula(self, writer, steps_per_iteration, start_iteration,
                         resume=False):
        if self.clock is not None:
            raise RuntimeError("Training curricula already enabled")
        self.clock = TerrainCurriculumClock(
            int(start_iteration), int(steps_per_iteration))
        self.writer = writer
        manager = self.unwrapped.reward_manager
        self.action_idx = manager.active_terms.index("action_rate_l2")
        self.torque_idx = manager.active_terms.index("joint_torques_l2")
        self.ang_vel_idx = manager.active_terms.index("base_ang_vel_l2")
        if not hasattr(manager, "_step_reward"):
            raise RuntimeError("Expected MJLab 1.6.1 RewardManager._step_reward")
        self.step_limit = torch.as_tensor(
            self.unwrapped.model_based_manager.config.step_limit,
            device=self.device, dtype=torch.float32)
        self.sums = torch.zeros(24, device=self.device, dtype=torch.float32)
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
        mixed = TRAIN_TERRAIN_MODE == "mixed"
        # Snapshot terrain BEFORE auto-reset so the executed tick is classified
        # by its original terrain, not by the next episode's terrain.
        if mixed:
            rough = env.scene.terrain.terrain_types == 1
        else:
            rough = torch.full((env.num_envs,), TRAIN_TERRAIN_MODE == "rough",
                               device=self.device, dtype=torch.bool)
        result = super().step(actions)
        output = env.model_based_manager.output
        if output is None:
            raise RuntimeError("Missing executed Model-Based output")
        rates = env.reward_manager._step_reward
        action_l2 = rates[:, self.action_idx] / self.weights["action_rate_l2"]
        torque_l2 = rates[:, self.torque_idx] / self.weights["joint_torques_l2"]
        ang_vel_l2 = rates[:, self.ang_vel_idx] / REWARD_WEIGHTS["base_ang_vel_l2"]
        air = env.air_time_tracker  # executed reward tick, before next observation
        eligible = output.swing_height_update_allowed.bool() & output.valid.bool()
        h = output.swing_height * 1000.0
        flat_h = eligible & ~rough
        rough_h = eligible & rough
        cp, width_violation, cp_excess = cp_constraint_violations(output)
        # Both means include zero-violation eligible ticks. CP magnitude is
        # the Euclidean norm of excess correction (not RMS over axes).
        width_mm = width_violation * 1000.0
        cp_excess_mm = torch.linalg.vector_norm(cp_excess, dim=1) * 1000.0
        # Ignore sub-micrometre numerical differences in event counts only.
        width_violated = cp & (width_violation > 1e-6)
        cp_violated = cp & (cp_excess.abs() > 1e-6).any(dim=1)
        saturated = (output.cp_limited.abs() >= self.step_limit - 1e-6).any(dim=1)
        # Count each valid committed step once; do not bias the mean
        # towards longer steps just because they occupy more ticks.
        timing = output.step_timing_update_allowed.bool() & output.valid.bool()
        step_ms = output.step_ticks.float() * env.step_dt * 1000.0
        # All statistics use the executed tick, including done rows. For height
        # and CP statistics omit invalid controller outputs and inactive ticks.
        self.sums += torch.stack((
            output.cp_gain[:, 0].sum(), output.cp_gain[:, 1].sum(),
            torch.where(flat_h, h, 0.0).sum(), flat_h.float().sum(),
            torch.where(rough_h, h, 0.0).sum(), rough_h.float().sum(),
            (cp & saturated).float().sum(), cp.float().sum(),
            action_l2.sum(), torque_l2.sum(),
            torch.where(eligible, h, 0.0).sum(), eligible.float().sum(),
            torch.where(timing, step_ms, 0.0).sum(), timing.float().sum(),
            (timing & (output.step_ticks == STEP_TICKS_MIN)).float().sum(),
            (timing & (output.step_ticks == STEP_TICKS_MAX)).float().sum(),
            width_mm.sum(), width_violated.float().sum(),
            cp_excess_mm.sum(), cp_violated.float().sum(),
            (air.last_air_s * 1000.0).sum(),
            (air.last_ref_s * 1000.0).sum(),
            air.last_landed.float().sum(), ang_vel_l2.sum(),
        ))
        completed = self.clock.advance()
        if completed is not None:
            self._log_rollout(completed)
            self.sums.zero_()
            self._apply_schedule()
        return result

    def _log_rollout(self, iteration):
        a = self.sums.cpu().tolist()
        n = self.num_envs * self.clock.steps_per_iteration
        # Keep the normal PPO / Episode_Reward logs provided by the runner.
        logs = {
            "Adaptive/mean_gain_x": a[0] / n,
            "Adaptive/mean_gain_y": a[1] / n,
            "Action/rate_l2": a[8] / n,
            "Adaptive/feet_air_touchdown_count": a[22],
            "Adaptive/base_ang_vel_rms_rad_s": max(0.0, a[23] / (3 * n)) ** 0.5,
            "Adaptive/step_timing_update_ratio": a[13] / n,
            "Actuator/torque_rms_nm": max(0.0, a[9] / (n * len(JOINT_NAMES))) ** 0.5,
            "Curriculum/action_rate_weight": self.weights["action_rate_l2"],
            "Curriculum/joint_torque_weight": self.weights["joint_torques_l2"],
        }
        for name, numerator, denominator in (
            ("Adaptive/swing_height_mm", a[10], a[11]),
            ("Adaptive/swing_height_flat_mm", a[2], a[3]),
            ("Adaptive/swing_height_rough_mm", a[4], a[5]),
            ("CapturePoint/saturation_ratio", a[6], a[7]),
            ("Adaptive/step_duration_ms", a[12], a[13]),
            ("Adaptive/step_min_ratio", a[14], a[13]),
            ("Adaptive/step_max_ratio", a[15], a[13]),
            ("Adaptive/width_violation_mean_mm", a[16], a[7]),
            ("Adaptive/width_violation_ratio", a[17], a[7]),
            ("Adaptive/cp_step_limit_violation_mean_mm", a[18], a[7]),
            ("Adaptive/cp_step_limit_violation_ratio", a[19], a[7]),
            ("Adaptive/feet_air_time_ms", a[20], a[22]),
            ("Adaptive/feet_air_time_ref_ms", a[21], a[22]),
        ):
            if denominator > 0:
                logs[name] = numerator / denominator
        if TRAIN_TERRAIN_MODE == "mixed":
            # The clock has advanced; use the iteration just completed.
            logs["Curriculum/rough_probability"] = (
                rough_probability(iteration) if TRAIN_TERRAIN_CURRICULUM else 0.5)
            logs["Curriculum/rough_env_ratio"] = (
                self.unwrapped.scene.terrain.terrain_types == 1).float().mean().item()
        for name, value in logs.items():
            self.writer.add_scalar(name, value, iteration)
        self.writer.flush()


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train Model-Based + Adaptive CP/Swing/Timing PPO."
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
    print(f"Adaptive feet air time (s): min={FEET_AIR_TIME_MIN}, max={FEET_AIR_TIME_MAX}; "
          f"weight={REWARD_WEIGHTS['adaptive_feet_air_time']}")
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
        "Gaussian -> tanh -> linear mapping (timing rounded to ticks)"
    )

    print(
        "Rate penalty: squared change of requested actions "
        "(all 4 actions after tanh)"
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
        f"Step timing (ticks): min={STEP_TICKS_MIN}, nominal={STEP_TICKS_NOMINAL}, "
        f"max={STEP_TICKS_MAX}; update only at the new step boundary"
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
