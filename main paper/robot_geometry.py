"""Stage 1: shared foot geometry, SI units, no controller or physics stepping.

E is rigidly attached to the ankle; F is the nominal line midpoint on the floor. The rectangle and two-point patch are geometric approximations,
not a modification of the MuJoCo collision mesh.
"""
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / 'xmls' / 'scene_flat_terrian_v7.xml'
BASELINE_SCENE_PATH = REPO_ROOT / 'xmls' / 'scene_flat_terrian_v6.xml'
FOOT_SITE_NAMES = ('L6_new', 'R6_new')
OLD_SITE_NAMES = ('L6_old', 'R6_old')
FOOT_GEOM_NAMES = ('left_foot_collision', 'right_foot_collision')
ANKLE_BODY_NAMES = ('L5_ankle', 'R5_ankle')
# Work feasibility report, p. 3; order: left, right.
SITE_POS_LOCAL = np.array([[.0390098, -.012165, .0078964],
                           [.0390324,  .012165, .0079004]])
SITE_QUAT_LOCAL = np.array([[ .454519, .541675, -.541675, -.454519],
                            [-.454519, .541675,  .541675, -.454519]])
SITE_QUAT_LOCAL /= np.linalg.norm(SITE_QUAT_LOCAL, axis=1, keepdims=True)
HOME_LIFT = .0029116
HOME_STEP_WIDTH = .130377
RECT_HALF_LENGTH = .052165
RECT_HALF_WIDTH = .00775
LINE_HALF_LENGTH = .036
LINE_LATERAL_OFFSET = np.array([.00175, -.00175])


def contact_frame(p_E, R_WE, floor_z=0.0, *, foot):
    """Return p_F in W and R_WF (columns are the F axes in W)."""
    p_E = np.asarray(p_E, dtype=float).reshape(3)
    R_WE = np.asarray(R_WE, dtype=float).reshape(3, 3)
    if not np.isfinite(p_E).all() or not np.isfinite(R_WE).all():
        raise ValueError('Non-finite foot pose')
    x = R_WE[:, 0].copy()
    x[2] = 0.
    norm = np.linalg.norm(x)
    if norm < 1e-8:
        raise ValueError('Toe direction cannot be projected onto the floor')
    x /= norm
    z = np.array([0., 0., 1.])
    y = np.cross(z, x)
    p_F = p_E.copy()
    p_F[2] = floor_z
    p_F += LINE_LATERAL_OFFSET[foot] * y
    return p_F, np.column_stack((x, y, z))


def rectangle_local():
    """Nominal, unpadded support rectangle in F; CCW vertices."""
    a, b = RECT_HALF_LENGTH, RECT_HALF_WIDTH
    return np.array([[-a, -b, 0.], [a, -b, 0.], [a, b, 0.], [-a, b, 0.]])


def line_points_local(foot):
    """Effective heel/toe contact points in F; foot=0 (L), 1 (R)."""
    if foot not in (0, 1):
        raise ValueError('foot must be 0 or 1')
    a = LINE_HALF_LENGTH
    return np.array([[-a, 0., 0.], [a, 0., 0.]])


def points_world(points_F, p_F, R_WF):
    return np.asarray(points_F) @ np.asarray(R_WF).T + np.asarray(p_F)


def wrench_F_to_E_world(wrench_F, p_F, R_WF, p_E):
    """[force, moment] in F at F -> in W at E. No sign reversal."""
    w = np.asarray(wrench_F, dtype=float).reshape(6)
    f = R_WF @ w[:3]
    m = R_WF @ w[3:] + np.cross(np.asarray(p_F)-np.asarray(p_E), f)
    return np.r_[f, m]
