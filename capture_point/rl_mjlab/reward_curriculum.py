"""Reward schedule, indexed by absolute PPO rollout iteration (zero-based)."""
from __future__ import annotations

REWARD_STAGES = (
    (0,    -0.002, -0.00005),
    (100,  -0.003, -0.00010),
    (200,  -0.004, -0.00015),
    (1500, -0.006, -0.00020),
    (2000, -0.008, -0.00025),
)


def reward_weights(iteration: int) -> dict[str, float]:
    if iteration < 0:
        raise ValueError("PPO iteration must be nonnegative")
    if REWARD_STAGES[0][0] != 0 or any(
        a[0] >= b[0] for a, b in zip(REWARD_STAGES, REWARD_STAGES[1:])
    ):
        raise ValueError("Reward stages must start at zero and increase")
    _, action, torque = next(row for row in reversed(REWARD_STAGES)
                             if iteration >= row[0])
    if action >= 0 or torque >= 0:
        raise ValueError("Expected strictly negative penalty weights")
    return {"action_rate_l2": action, "joint_torques_l2": torque}


def apply_reward_weights(manager, iteration: int) -> dict[str, float]:
    weights = reward_weights(iteration)
    for name, value in weights.items():
        manager.get_term_cfg(name).weight = value
    return weights
