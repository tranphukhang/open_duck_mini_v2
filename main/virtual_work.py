"""Ground-on-robot wrench mapping. L/R; [force,moment]; SI.
J is evaluated at E, axes W, with generalized velocity [v_W,omega_W,dq].
"""
from dataclasses import dataclass
import numpy as np
from .robot_geometry import wrench_F_to_E_world

@dataclass(frozen=True)
class WrenchMapping:
    wrench_E_world: np.ndarray
    generalized_contact: np.ndarray   # +J^T w, 16 rows
    joint_contact: np.ndarray         # +J_j^T w, 10 rows
    joint_compensation: np.ndarray    # -J_j^T w, 10 rows


def map_contact_wrenches(state, wrench_F, active=None):
    """Inputs at F in F axes (NOT world). Reject nonzero inactive wrench.
    active is the commanded support mask, not necessarily measured contact.
    """
    w = np.asarray(wrench_F, dtype=float)
    J = np.asarray(state.J_foot, dtype=float)
    if w.shape != (2,6) or J.shape != (2,6,16) or not np.isfinite(w).all() or not np.isfinite(J).all():
        raise ValueError('Expected finite (2,6) wrench and (2,6,16) Jacobian')
    mask = np.ones(2,dtype=bool) if active is None else np.asarray(active,dtype=bool)
    if mask.shape != (2,) or np.any(np.abs(w[~mask]) > 1e-9):
        raise ValueError('Inactive foot wrench must be zero')
    wE = np.stack([wrench_F_to_E_world(w[i],state.contact_pos[i],state.contact_rot[i],state.feet_pos[i]) for i in range(2)])
    g = np.einsum('fij,fi->j',J,wE)
    return WrenchMapping(wE,g,g[6:].copy(),-g[6:].copy())


def world_wrench_at_F_to_local(state, wrench_world):
    """Convert axes only; input already at the SAME F origins as state."""
    w = np.asarray(wrench_world,dtype=float)
    if w.shape != (2,6) or not np.isfinite(w).all(): raise ValueError('Invalid wrench')
    R = np.asarray(state.contact_rot)
    return np.concatenate((np.einsum('fji,fj->fi',R,w[:,:3]),np.einsum('fji,fj->fi',R,w[:,3:])),axis=1)
