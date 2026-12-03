from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


# ============================================================
# 1. ACTOR AND CRITIC NETWORK PARAMETERS
# ============================================================

ACTOR_HIDDEN_DIMS = (32, 32)

CRITIC_HIDDEN_DIMS = (64, 32)

ACTIVATION = "elu"

OBS_NORMALIZATION = True

INITIAL_NOISE_STD = 0.3


# ============================================================
# 2. PPO HYPERPARAMETERS
# ============================================================

LEARNING_RATE = 3.0e-4

LEARNING_RATE_SCHEDULE = "adaptive"

GAMMA = 0.99

GAE_LAMBDA = 0.95

CLIP_PARAM = 0.2

ENTROPY_COEF = 0.01

VALUE_LOSS_COEF = 1.0

USE_CLIPPED_VALUE_LOSS = True

NUM_LEARNING_EPOCHS = 5

NUM_MINI_BATCHES = 4

MAX_GRAD_NORM = 1.0

DESIRED_KL = 0.01


# ============================================================
# 3. TRAINING PARAMETERS
# ============================================================

SEED = 42

NUM_STEPS_PER_ENV = 96

MAX_ITERATIONS = 600

SAVE_INTERVAL = 50

EXPERIMENT_NAME = "open_duck_mini_v2_residual_rl"

RUN_NAME = "model_based_residual_ppo"


# ============================================================
# 4. ACTOR CONFIGURATION
# ============================================================

def get_actor_cfg() -> RslRlModelCfg:

    return RslRlModelCfg(
        class_name="MLPModel",

        hidden_dims=ACTOR_HIDDEN_DIMS,

        activation=ACTIVATION,

        obs_normalization=OBS_NORMALIZATION,

        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": INITIAL_NOISE_STD,
            "std_type": "scalar",
            "learn_std": True,
        },
    )


# ============================================================
# 5. CRITIC CONFIGURATION
# ============================================================

def get_critic_cfg() -> RslRlModelCfg:

    return RslRlModelCfg(
        class_name="MLPModel",

        hidden_dims=CRITIC_HIDDEN_DIMS,

        activation=ACTIVATION,

        obs_normalization=OBS_NORMALIZATION,

        distribution_cfg=None,
    )


# ============================================================
# 6. PPO ALGORITHM CONFIGURATION
# ============================================================

def get_algorithm_cfg() -> RslRlPpoAlgorithmCfg:

    return RslRlPpoAlgorithmCfg(
        class_name="PPO",

        optimizer="adam",

        learning_rate=LEARNING_RATE,

        schedule=LEARNING_RATE_SCHEDULE,

        gamma=GAMMA,

        lam=GAE_LAMBDA,

        clip_param=CLIP_PARAM,

        entropy_coef=ENTROPY_COEF,

        value_loss_coef=VALUE_LOSS_COEF,

        use_clipped_value_loss=USE_CLIPPED_VALUE_LOSS,

        num_learning_epochs=NUM_LEARNING_EPOCHS,

        num_mini_batches=NUM_MINI_BATCHES,

        max_grad_norm=MAX_GRAD_NORM,

        desired_kl=DESIRED_KL,

        normalize_advantage_per_mini_batch=False,
    )


# ============================================================
# 7. PPO RUNNER CONFIGURATION
# ============================================================

def get_ppo_cfg() -> RslRlOnPolicyRunnerCfg:

    return RslRlOnPolicyRunnerCfg(
        seed=SEED,

        actor=get_actor_cfg(),

        critic=get_critic_cfg(),

        algorithm=get_algorithm_cfg(),

        num_steps_per_env=NUM_STEPS_PER_ENV,

        max_iterations=MAX_ITERATIONS,

        save_interval=SAVE_INTERVAL,

        obs_groups={
            "actor": ("actor",),
            "critic": ("critic",),
        },

        # Do not clip the residual policy actions.

        clip_actions=None,

        experiment_name=EXPERIMENT_NAME,

        run_name=RUN_NAME,

        logger="tensorboard",

        upload_model=False,
    )