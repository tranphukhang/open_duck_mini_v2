from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..env import ModelBasedEnv


# ============================================================
# 1. INVALID MODEL-BASED TERMINATION
# ============================================================

def invalid_model_based(
    env: ModelBasedEnv,
) -> torch.Tensor:
    """Terminate environments with invalid Model-Based outputs.

    Output:
        Boolean tensor of shape (num_envs,).

        True:
            Invalid Model-Based output.

        False:
            Valid Model-Based output.
    """

    output = env.model_based_manager.output

    # No controller output is available before
    # the first Model-Based control computation.

    if output is None:

        return torch.zeros(
            env.num_envs,
            dtype=torch.bool,
            device=env.device,
        )

    # WalkController already checks:
    #
    # - Ground-truth state validity.
    # - Velocity command validity.
    # - IK numerical validity.
    # - Finite final joint position targets.

    return ~output.valid