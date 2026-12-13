"""Shared, translation-invariant CP observation (Torch only, CPU or CUDA)."""
from __future__ import annotations

import torch


def support_relative_com_xy(com_relative_to_feet: torch.Tensor,
                            planned_contact: torch.Tensor) -> torch.Tensor:
    """Return CoM XY relative to scheduled support at the prepared time t_k.

    com_relative_to_feet: (B, 2, 3), actual CoM minus actual foot site [L,R].
    planned_contact: (B, 2), controller.contact (the current contact schedule).
    SSP: use the planned supporting foot. DSP: mean of the two measured feet.
    Axes stay world-parallel. The controller guarantees at least one planned
    supporting foot. The denominator clamp mirrors its DCM anchoring code.
    This is a relative position, NOT a position tracking error.
    """
    weights = planned_contact.to(dtype=com_relative_to_feet.dtype)
    return ((com_relative_to_feet[..., :2] * weights[..., None]).sum(dim=1)
            / weights.sum(dim=1, keepdim=True).clamp_min(1.0))
