"""A/B test: V7 bal05 native point MPC vs exact6_active line-contact MPC.
Standalone script; place beside main copy/, capture_point/, xmls/.
No source edits; only swaps MPC object in the candidate child process.
Default: 4 closed-loop runs (2 modes x 20/60 mm/s, 6 s), native plots/CSV.
  python test_exact6_active.py --check
  python test_exact6_active.py --gui
  python test_exact6_active.py
  python test_exact6_active.py --duration 16 --compact
  python test_exact6_active.py --reanalyze PATH_TO_EXISTING_RESULTS
Solver/coordinate conversion reused from supplied compare_line_v7.py at a638b09.
"""
import os, sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from datetime import datetime
import importlib.util, argparse, csv, json, hashlib
import math, statistics as st, subprocess, traceback
from collections import Counter
from importlib.metadata import version
import numpy as np
from scipy import sparse

REV = "a638b09383c6ba262106c7acb1177a90e3980433"
MODES = (
    "point",
    "wrench",
    "exact",
    "wrench_active",
    "point_active",
    "point_matched",
    "exact_active",
    "wrench5_active",
    "exact6_active",
)
REDUCED_MX = {"wrench5_active", "exact6_active"}


def attach(root, folder="main copy"):
    """Load the working tree as a Python package even though the folder has a space."""
    global api, geo, cc, dyn, WalkingController, PlanningConfig, JOINT_NAMES, ActuatorInterface, tester
    root = Path(root).resolve()
    path = root / folder
    if not (path / "srbd_mpc.py").is_file():
        raise FileNotFoundError(f"Need {path}/srbd_mpc.py")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(
        "duck_line", path / "__init__.py", submodule_search_locations=[str(path)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    from duck_line import (
        srbd_mpc as api,
        robot_geometry as geo,
        contact_constraints as cc,
        srbd_model as dyn,
        test_walking_controller as tester,
    )
    from duck_line.walking_controller import WalkingController
    from duck_line.config import PlanningConfig
    from duck_line.robot_kinematics import JOINT_NAMES
    from capture_point.model_based.actuator_interface import ActuatorInterface

    p = PlanningConfig()
    s = api.SRBDConfig()
    expected = (500.0, 15.0, 350.0, 8.0, 5.0, 3.0, 4.0, 1.0, 2.0, 0.012, 0.015, 0.015, 0.0)
    if (
        (
            p.dt,
            p.srbd_dt,
            p.lipm_dt,
            p.horizon_ticks,
            p.srbd_steps,
            p.dsp,
            p.ssp,
            p.swing_height,
            p.q_zmp,
            p.q_vel,
            p.r_jerk,
        )
        != (0.02, 0.02, 0.02, 40, 10, 0.04, 0.16, 0.008, 1.0, 0.08, 1.5e-7)
        or s.q != expected
        or s.r_force != 0.00015
    ):
        raise ValueError("Use the original bal05 main copy at " + REV)
    if (
        s.mu,
        s.point_cap,
        s.foot_cap,
        s.eps_abs,
        s.eps_rel,
        s.max_iter,
        s.constraint_tol,
        s.discretization,
        s.split_transitions,
    ) != (0.6, 15.0, 30.0, 1e-6, 1e-6, 10000, 0.0001, "euler", False):
        raise ValueError("Unexpected contact/solver settings")
    for i, b in enumerate((0.00175, -0.00175)):
        np.testing.assert_allclose(
            geo.line_points_local(i), [[-0.036, b, 0], [0.036, b, 0]], atol=1e-14, rtol=0
        )


def local_model(i, c, mode):
    """Map decision components to a physical wrench and prescribe its cost and constraints.
    Units of solver coordinates are N. Wrench coordinates are f and M/a.
    In exact mode d = fx_toe - fx_heel is an additional scalar per foot.
    """
    a = geo.LINE_HALF_LENGTH
    b = geo.LINE_LATERAL_OFFSET[i]
    beta = b / a
    if mode in REDUCED_MX:
        # The axial moment is completely determined by the normal force.
        # Eliminate the equality analytically without translating the F origin.
        T, R, C, l, h = local_model(i, c, "wrench" if mode == "wrench5_active" else "exact")
        E = np.delete(np.eye(T.shape[1]), 3, axis=1)
        E[3, 2] = beta
        if not np.allclose(C[0] @ E, 0.0) or l[0] != h[0] or l[0] != 0.0:
            raise ValueError("First row should be the Mx equality")
        return T @ E, E.T @ R @ E, C[1:] @ E, l[1:], h[1:]
    mu = c.mu
    cap = c.point_cap
    if c.foot_cap < 2 * cap:
        raise ValueError("Nonredundant foot cap would need another inequality")
    pt = mode.startswith("point")
    n = 7 if mode.startswith("exact") else 6
    I = np.eye(n)
    rows = []
    lo = []
    hi = []

    def add(row, l=-np.inf, u=0.0):
        rows.append(row)
        lo.append(l)
        hi.append(u)

    def cone(x, y, z):
        add(z, 0.0, cap)
        for sx in (1, -1):
            for sy in (1, -1):
                add(sx * x + sy * y - mu * z)

    if pt:
        hx, hy, hz, tx, ty, tz = I
        fx = hx + tx
        fy = hy + ty
        fz = hz + tz
        T = np.stack((fx, fy, fz, b * fz, a * (hz - tz), a * (ty - hy) - b * fx))
        cone(hx, hy, hz)
        cone(tx, ty, tz)
        add(fz, -np.inf, c.foot_cap)
        return T, I, np.array(rows), np.array(lo), np.array(hi)
    fx, fy, fz, mx, my, mz = I[:6]
    T = I[:6].copy()
    T[3:] *= a
    D = mz + beta * fx  # fy_toe - fy_heel
    hy = (fy - D) / 2
    ty = (fy + D) / 2
    hz = (fz + my) / 2
    tz = (fz - my) / 2
    add(mx - beta * fz, 0.0, 0.0)
    L = [fx, fy, fz, my, D]
    if mode.startswith("exact"):
        d = I[6]
        L.append(d)
        cone((fx - d) / 2, hy, hz)
        cone((fx + d) / 2, ty, tz)
    else:
        # Project out the unobservable longitudinal force split, exactly.
        # |fx| + |hy| + |ty| <= mu*fz, and |hy|+|ty|=max(|fy|,|D|).
        for y, z in ((hy, hz), (ty, tz)):
            add(z, 0.0, cap)
            add(y - mu * z)
            add(-y - mu * z)
        for v in (fy, D):
            for sx in (1, -1):
                for sy in (1, -1):
                    add(sx * fx + sy * v - mu * fz)
    L = np.stack(L)
    return T, 0.5 * L.T @ L, np.array(rows), np.array(lo), np.array(hi)


def decompose(u, mode, active, c):
    """Recover one feasible heel/toe split. In direct mode use least internal force."""
    if mode.startswith("point"):
        return u.reshape(len(u), 2, 2, 3).copy()
    a = geo.LINE_HALF_LENGTH
    b = geo.LINE_LATERAL_OFFSET
    if mode in REDUCED_MX:
        u = np.concatenate((u[..., :3], (b / a * u[..., 2])[..., None], u[..., 3:]), axis=-1)
    x, y, z, mx, my, mz = u[..., :6].transpose(2, 0, 1)
    D = mz + (b / a) * x
    hy, ty = (y - D) * 0.5, (y + D) * 0.5
    hz, tz = (z + my) * 0.5, (z - my) * 0.5
    if mode.startswith("exact"):
        hx = 0.5 * (x - u[..., 6])
    else:
        h = np.maximum(c.mu * hz - abs(hy), 0.0)
        t = np.maximum(c.mu * tz - abs(ty), 0.0)
        low = np.maximum(-h, x - t)
        high = np.minimum(h, x + t)
        hx = np.where(low <= high, np.clip(0.5 * x, low, high), 0.5 * (low + high))
    return np.stack([np.stack([hx, hy, hz], -1), np.stack([x - hx, ty, tz], -1)], axis=2)


def point_wrench(f):
    """Vectorized version of point_forces_to_wrench. Axes and origins are F."""
    w = np.empty(f.shape[:2] + (6,))
    w[..., :3] = f.sum(axis=2)
    a = geo.LINE_HALF_LENGTH
    b = geo.LINE_LATERAL_OFFSET
    w[..., 3] = b * w[..., 2]
    w[..., 4] = a * (f[:, :, 0, 2] - f[:, :, 1, 2])
    w[..., 5] = a * (f[:, :, 1, 1] - f[:, :, 0, 1]) - b * w[..., 0]
    return w


def encode(f, mode):
    if mode.startswith("point"):
        return f.reshape(len(f), 2, 6).copy()
    w = point_wrench(f)
    w[..., 3:] /= geo.LINE_HALF_LENGTH
    if mode.startswith("exact"):
        w = np.concatenate((w, (f[:, :, 1, 0] - f[:, :, 0, 0])[..., None]), axis=-1)
    if mode in REDUCED_MX:
        w = np.delete(w, 3, axis=-1)
    return w


def condense_width(Ad, Bd):
    """Identical LTV recurrence to the original, with variable input width."""
    N, nx, nu = Bd.shape
    if nu == 12:
        return dyn.condense(Ad, Bd)
    P = np.empty((N, nx, nx))
    G = np.empty((N, nx, nu * N))
    F = np.eye(nx)
    H = np.zeros((nx, nu * N))
    for k in range(N):
        F = Ad[k] @ F
        H = Ad[k] @ H
        H[:, nu * k : nu * (k + 1)] = Bd[k]
        P[k] = F
        G[k] = H
    return P.reshape(N * nx, nx), G.reshape(N * nx, nu * N)


class LineMPC:
    """V7 bal05 in alternative coordinates. Same OSQP driver as the baseline."""

    def __init__(self, mass, cfg, mode="wrench"):
        if mode not in MODES[1:]:
            raise ValueError(mode)
        self.mass = mass
        self.cfg = cfg
        self.mode = mode
        self.reduce = mode.endswith("_active")
        self.n = 6 + int(mode.startswith("exact")) - int(mode in REDUCED_MX)
        self.T, self.R, self.C, self.lo, self.hi = [
            np.stack(v) for v in zip(*(local_model(i, cfg, mode) for i in range(2)))
        ]
        self._plans = {}

    def template(self, contact):
        """Cache time-independent constraint blocks and reference by planned support mask."""
        key = contact.tobytes()
        if key not in self._plans:
            N = len(contact)
            n = self.n
            keep = contact.ravel() if self.reduce else np.ones(2 * N, dtype=bool)
            feet = np.flatnonzero(keep)
            sides = feet % 2
            cols = (feet[:, None] * n + np.arange(n)).ravel()
            blocks = self.C[sides]
            C = sparse.block_diag(list(blocks), format="csc")
            C.eliminate_zeros()
            lo = self.lo[sides].ravel()
            hi = np.where(contact.ravel()[feet, None], self.hi[sides], 0.0).ravel()
            ref = encode(
                cc.force_reference(contact, self.mass, self.cfg.gravity), self.mode
            ).ravel()[cols]
            idx = np.arange(n * len(feet)).reshape(-1, n)
            self._plans[key] = cols, C, lo, hi, ref, idx, feet // 2, self.R[sides]
        return self._plans[key]

    def build_qp(self, state, ref):
        c = self.cfg
        x0 = dyn.state_vector(state)
        N = len(ref.contact)
        if (
            N < 1
            or ref.time.shape != (N + 1,)
            or ref.xref.shape != (N, 13)
            or ref.contact.shape != (N, 2)
            or ref.origins.shape != (N, 2, 3)
            or ref.rotations.shape != (N, 2, 3, 3)
            or ref.com_linearization.shape != (N, 3)
        ):
            raise ValueError("Invalid reference shapes")
        if (
            not np.isfinite(
                np.r_[
                    ref.time,
                    ref.xref.ravel(),
                    ref.origins.ravel(),
                    ref.rotations.ravel(),
                    ref.com_linearization.ravel(),
                ]
            ).all()
            or np.any(np.diff(ref.time) <= 0)
            or abs(ref.time[0] - state.time) > 1e-6
        ):
            raise ValueError("Invalid time/reference")
        if not np.allclose(ref.origins[0], state.contact_pos, atol=1e-9) or not np.allclose(
            ref.rotations[0], state.contact_rot, atol=1e-9
        ):
            raise ValueError("First F reference must match measured F")
        I = np.asarray(state.inertia_srbd_world)
        if (
            not np.isfinite(np.r_[I.ravel(), state.base_rpy, self.mass, c.gravity]).all()
            or self.mass <= 0
            or not np.allclose(I, I.T, atol=1e-10)
            or np.linalg.eigvalsh(I).min() <= 0
        ):
            raise ValueError("Invalid mass/inertia")
        # Each local wrench contributes R f / m and I^-1 ([p_F-c]x R f + R M).
        A = np.zeros((13, 13))
        A[:3, 6:9] = np.eye(3)
        A[3:6, 9:12] = dyn.euler_rate_map(state.base_rpy)
        A[6:9, 12] = [0.0, 0.0, -c.gravity]
        B = np.zeros((N, 13, 2, self.n))
        R = ref.rotations
        B[:, 6:9] = np.swapaxes((R @ self.T[:, :3]) / self.mass, 1, 2)
        r = ref.origins - ref.com_linearization[:, None]
        K = np.zeros((N, 2, 3, 3))
        K[..., 0, 1] = -r[..., 2]
        K[..., 0, 2] = r[..., 1]
        K[..., 1, 2] = -r[..., 0]
        K -= K.swapaxes(-2, -1)
        ang = K @ R @ self.T[:, :3] + R @ self.T[:, 3:]
        B[:, 9:12] = np.swapaxes(np.linalg.solve(I, ang), 1, 2)
        B = B.reshape(N, 13, 2 * self.n)
        dt = np.diff(ref.time)
        if c.discretization == "euler":
            Ad = np.eye(13) + dt[:, None, None] * A
            Bd = dt[:, None, None] * B
        else:
            Ad, Bd = map(
                np.array,
                zip(*(dyn.discretize(A, B[k], h, c.discretization) for k, h in enumerate(dt))),
            )
        cols, C, l, u, ref_u, ix, ticks, H = self.template(ref.contact)
        if self.n != 7:
            Phi, Gamma = condense_width(Ad, Bd)
        else:
            # The internal x split has zero net effect on state.
            Phi, G0 = dyn.condense(Ad, Bd.reshape(N, 13, 2, 7)[..., :6].reshape(N, 13, 12))
            G = np.zeros((13 * N, 2 * N, 7))
            G[:, :, :6] = G0.reshape(13 * N, 2 * N, 6)
            Gamma = G.reshape(13 * N, 14 * N)
        if self.reduce:
            Gamma = Gamma[:, cols]
        scales = dt / np.max(dt)
        Q = (scales[:, None] * np.asarray(c.q)).ravel()
        e = Phi @ x0 - ref.xref.ravel()
        Reg = H * (c.r_force * scales[ticks, None, None])
        P = Gamma.T @ (Q[:, None] * Gamma)
        P[ix[:, :, None], ix[:, None, :]] += Reg
        P = P + P.T
        q = 2 * (Gamma.T @ (Q * e) - np.einsum("nij,nj->ni", Reg, ref_u[ix]).ravel())
        return api.QPData(P, q, C, l, u, Phi, Gamma, Ad, Bd, ref_u)

    def result_from_solution(
        self,
        state,
        ref,
        qp,
        solution,
        *,
        status="solved",
        iterations=0,
        elapsed_ms=0.0,
        solver_ms=0.0,
    ):
        c = self.cfg
        raw = np.asarray(solution, dtype=float)
        if raw.shape != qp.q.shape or not np.isfinite(raw).all():
            raise RuntimeError("Invalid solution")
        err = cc.violation(qp.C, qp.l, qp.u, raw)
        if err > c.constraint_tol:
            raise RuntimeError(f"Constraint violation {err:g}")
        cols = self.template(ref.contact)[0]
        y = np.zeros((len(ref.contact), 2, self.n))
        y.ravel()[cols] = raw
        f = decompose(y, self.mode, ref.contact, c)
        f = cc.clean_roundoff(f, ref.contact, c.mu, c.point_cap, c.foot_cap)
        w = point_wrench(f)
        # Report the physical F wrench and state prediction after the same roundoff cleanup.
        uu = encode(f, self.mode).ravel()[cols]
        correction = np.max(np.abs(uu - raw))
        if correction > 5 * c.constraint_tol:
            raise RuntimeError("Excessive roundoff correction")
        x0 = dyn.state_vector(state)
        X = np.vstack((x0, (qp.Phi @ x0 + qp.Gamma @ uu).reshape(-1, 13)))
        return api.SRBDResult(
            w[0].copy(),
            f,
            w,
            X,
            ref.contact[0].copy(),
            status,
            iterations,
            err,
            correction,
            elapsed_ms,
            solver_ms,
        )

    def solve(self, state, ref):
        return api.SRBDMPC.solve(self, state, ref)

    def solve_preview(self, state, preview):
        return self.solve(
            state, api.reference_from_preview(state, preview, split=self.cfg.split_transitions)
        )


def solver(mpc, mode):
    if mode == "point":
        return mpc
    return LineMPC(mpc.mass, mpc.cfg, mode)



EXPECTED_SOURCE = {'main copy/__init__.py': 'c62ffd719d861a10f01a0c9aaea4482020a5934cf65143a694252e4ab44135cf', 'main copy/analytical_ik.py': 'd3213dd8401ffd726068f611cf5951b703ed89b4e57903262327dd69bb8ef3ea', 'main copy/config.py': 'a244abf64aaae07628d50d2c93119b1220998c6486273622f127fd241a8fcdb5', 'main copy/contact_constraints.py': '9ab2c966d77761444cf44c51d7444bbc850f17d9cd6f1638af31b543d87634ae', 'main copy/contact_scheduler.py': '546cd3541cdc6d9876e254168b3a2982e2fdcdbb141861aff971bef30cfd7be7', 'main copy/dynamics_feedforward.py': 'db7c3661f380e87025aed7956a25ba4d4731fcd880adeb60f80ab4904a17b4c4', 'main copy/footstep_planner.py': 'd6a485ebd5c732b29a5d8d3adab2a5ead7ea4e7fa51e9dd798c43b04c686b268', 'main copy/inverse_bam.py': 'a003c3e52ca105305eb0f385ba1b5edd8fd7dff2df6e02e977ae4ff01e7d09e1', 'main copy/lipm_mpc.py': 'a3882970e08fd9a6aeae8764ee5f509dbffd4fc9fbbd1e63bf856519ce91949a', 'main copy/motion_planner.py': '717f93ad625897924111648f49582bfaafaf5a5013d6234ad779cdab105630bc', 'main copy/robot_geometry.py': 'a061b272ec84e354a5bc5d2fbae1e7a071d87a17a01ca9cdace43203007d491d', 'main copy/robot_kinematics.py': 'c50fdd22792a6841322056f0555a98ff5fbaa15e0875facb422b9464c095f604', 'main copy/run.py': '08a919f2928ffb8850933b456c503ebe0c8d30c0704660e4abe8797aba5aa702', 'main copy/srbd_model.py': '4d37b0c9033241bd7ecebe346459bb0abd54abe60c624a571cc633880f813390', 'main copy/srbd_mpc.py': 'fbb06f5b18fdbc10d4272976d8bfff254b35221e21e0a71decf08ff79839e2dd', 'main copy/standing_controller.py': '86ef2923b49f699e6ec34ab5b8326bb5d26777811bea57141955ba3b78d9cb45', 'main copy/standing_viewer.py': '8c5c3ca4e144712c1161a2319ef177c7f7c59324ee86ce26ca34e7b72f0366c1', 'main copy/state_estimate.py': '0b4f0edbdeb4d44b4bc335158de24dcecfa1908edc97641b7aed1fe06695bbd5', 'main copy/swing_trajectory.py': 'ec3106eb184d1060aed3c18a9d661bd22d0674d481b0568fad4580c30f11ceea', 'main copy/test_standing_controller.py': '067dae7266fa0dd0e5ae97ff409d36c2d96986b38a9a6364bb4b6925a0f6443e', 'main copy/test_walking_controller.py': '8f9f430bd9d59dad224a4a2eb0ccda9b4f712424002979cab923207e090fe44d', 'main copy/velocity_preview.py': '0323fd7bf3914243388ce4a939ab31272c653349723ae9dcf126ce6716fa5560', 'main copy/virtual_work.py': '4f75b584e87db064b87429b70f254ec16bdf223702c1e8a2cb99a85808e98723', 'main copy/walking_controller.py': 'e9323fe656076ec65a663fe1faab98bf9a9fd6125f939006b010f8544691e53a', 'main copy/zmp_generator.py': '92707297d589c9f78e566553078c5cff0924cee128c50979cb79077758559ba3', 'capture_point/model_based/actuator_interface.py': 'cc6c4f7a9d78dee2eaebd466c95b7cfc56ead1f05e5b90175af0b8356bb1a1ca', 'capture_point/actuator_cfg.py': 'e187c8ab12883cae6a651aae1dbfee0b403c1f1e25c7bf41019aac581c8fe9d0', 'xmls/open_duck_mini_v7.xml': '043b1196688e17fbce5eb3c11ce171071a4afea2d467c44c85051a2d29f32055', 'xmls/scene_flat_terrian_v7.xml': '07371e828b39316de4d98e4b4cfdc4d50efef16a9fdfd49008e1e9d859c536b8'}
EXPECTED_PLANNING = {'dt': 0.02, 'dsp': 0.04, 'ssp': 0.16, 'step_width': 0.130377, 'swing_height': 0.008, 'com_height': 0.18035, 'gravity': 9.81, 'lipm_dt': 0.02, 'lipm_horizon': 0.8, 'srbd_dt': 0.02, 'srbd_steps': 10, 'q_zmp': 1.0, 'q_vel': 0.08, 'r_jerk': 1.5e-07, 'max_vx': 0.06, 'ramp_duration': 0.8}
EXPECTED_SRBD = {'q': [500.0, 15.0, 350.0, 8.0, 5.0, 3.0, 4.0, 1.0, 2.0, 0.012, 0.015, 0.015, 0.0], 'r_force': 0.00015, 'mu': 0.6, 'point_cap': 15.0, 'foot_cap': 30.0, 'gravity': 9.81, 'discretization': 'euler', 'split_transitions': False, 'eps_abs': 1e-06, 'eps_rel': 1e-06, 'constraint_tol': 0.0001, 'max_iter': 10000}

AB_MODES = ("point", "exact6_active")
DT=.02
STEP=.2
DSP=.04
SSP=.16
PHYS_DT=.0005
TOL=1e-7
def require(ok,msg):
    if not ok: raise ValueError(msg)


def dump_csv(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def rms(xs): return math.sqrt(st.mean(x*x for x in xs)) if xs else None

def median(xs): return st.median(xs) if xs else None

def frac(n,d): return n/d if d else None


def control_metrics(path, ahead, duration):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==round(duration/DT),'Incomplete control CSV')
    errors={axis:[] for axis in 'xyz'}; held_z=[]; end_z=[]; end_err=[]; last_cmd_gap=[]
    for i,r in enumerate(rows):
        t=float(r['t_start_s']); te=float(r['t_end_s'])
        require(abs(t-i*DT)<TOL and abs(te-t-DT)<TOL,'Control time mismatch')
        if t<1-TOL: continue
        flags=[int(r['plan_'+s]) for s in 'LR']
        if sum(flags)!=1: continue
        side='LR'[flags.index(0)]
        j=int(r['step']); end_step=abs(te-(j+1)*STEP)<TOL
        # Native log pairs measured t_(k+1) with held command at t_(k+ahead).
        # Align BOTH A/B cases to nominal reference t_(k+1), not to different times.
        if end_step:
            ref={a:float(r['landing_'+a]) for a in 'xyz'}
        elif ahead==1:
            ref={a:float(r['feet_ref_'+side+a]) for a in 'xyz'}
        else:
            require(i+1<len(rows),'Missing next nominal reference')
            nxt=rows[i+1]
            require(int(nxt['step'])==j and int(nxt['plan_'+side])==0,'Next reference phase mismatch')
            ref={a:float(nxt['feet_ref_'+side+a]) for a in 'xyz'}
        actual={a:float(r['feet_'+side+a]) for a in 'xyz'}
        for a in 'xyz': errors[a].append((actual[a]-ref[a])*1000)
        held_z.append((actual['z']-float(r['feet_ref_'+side+'z']))*1000)
        if end_step:
            end_z.append(actual['z']*1000); end_err.append((actual['z']-ref['z'])*1000)
            last_cmd_gap.append(math.sqrt(sum((float(r['feet_ref_'+side+a])-ref[a])**2 for a in 'xyz'))*1000)
    require(len(end_err)==round((duration-1)/STEP) and len(held_z)==round((duration-1)/STEP)*8,'Incomplete SSP reference data')
    return dict(swing_samples=len(held_z),swing_steps=len(end_err),
                swing_x_rmse_mm=rms(errors['x']),swing_y_rmse_mm=rms(errors['y']),swing_z_rmse_mm=rms(errors['z']),
                swing_xyz_rmse_mm=math.sqrt(sum(rms(errors[a])**2 for a in 'xyz')),
                held_target_z_rmse_mm=rms(held_z),end_ssp_z_mean_mm=st.mean(end_z),
                end_ssp_z_abs_error_mean_mm=st.mean(abs(x) for x in end_err),
                end_ssp_z_signed_error_mean_mm=st.mean(end_err),last_swing_cmd_landing_gap_mean_mm=st.mean(last_cmd_gap))


def first_run(seq, flag, start=0, count=4):
    run=0
    for i in range(start,len(seq)):
        run=run+1 if seq[i][1]==flag else 0
        if run==count: return i-count+1
    return None


def physics_metrics(path,duration,step_out):
    n=nd=ns=md=ms=both=outside=flight=0; fd=fs=0.; groups={}; prev=None
    with path.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            t=float(r['t_start_s']); te=float(r['t_end_s']); j=int(r['step'])
            require(abs(te-t-PHYS_DT)<TOL and (prev is None or abs(t-prev)<TOL),'Physics clock mismatch')
            prev=te
            if t<1-TOL or t>=duration-TOL: continue
            p=tuple(int(r['plan_'+s]) for s in 'LR'); a=tuple(int(r['load_'+s]) for s in 'LR')
            fz=tuple(float(r['w_meas_at_cmdF_'+s+'_fz']) for s in 'LR')
            cmd=tuple(float(r['w_cmd_F_'+s+'_fz']) for s in 'LR')
            require(all(math.isfinite(x) for x in fz+cmd) and a==tuple(int(x>1) for x in fz),'Load threshold mismatch')
            e=sum((x-y)**2 for x,y in zip(fz,cmd)); n+=1; both+=int(all(a)); flight+=int(not any(a))
            g=groups.setdefault(j,[])
            g.append((te,p,a))
            if all(p): nd+=1; md+=int(p==a); fd+=e
            elif sum(p)==1: ns+=1; ms+=int(p==a); fs+=e; outside+=int(all(a))
            else: raise ValueError('Unexpected planned flight')
    require(n==round((duration-1)/PHYS_DT) and nd and ns,'Incomplete physics evaluation')
    require(all(len(g)==round(STEP/PHYS_DT) for g in groups.values()),'Incomplete step samples')
    overlaps=[]; delays=[]; events=[]
    for j,g in sorted(groups.items()):
        overlaps.append(sum(all(p) and all(a) for _,p,a in g)*PHYS_DT*1000)
        # Need a full following DSP for a common uncensored observation window.
        if j+1 not in groups: continue
        swing_masks={p for _,p,_ in g if sum(p)==1}
        require(len(swing_masks)==1,'SSP side changed within step')
        side=next(iter(swing_masks)).index(0)
        target=(j+1)*STEP; lift_ref=j*STEP+DSP
        seq=[(t,a[side]) for t,p,a in g]+[(t,a[side]) for t,p,a in groups[j+1] if all(p)]
        # Events use sample END time (load read after mj_step), 4 consecutive samples.
        # Search after beginning of step; already unloaded is left-censored.
        off=first_run(seq,0); on=first_run(seq,1,off+4) if off is not None else None
        row=dict(step=j,swing='LR'[side],planned_touchdown_s=target,
                 dsp_overlap_ms=overlaps[-1],liftoff_status='not_observed' if off is None else ('already_unloaded' if off==0 else 'observed'),
                 liftoff_delay_ms=(seq[off][0]-lift_ref)*1000 if off is not None and off>0 else None,
                 touchdown_status='no_liftoff' if off is None else ('not_by_next_dsp_end' if on is None else 'observed'),
                 touchdown_delay_ms=(seq[on][0]-target)*1000 if on is not None else None)
        if on is not None: delays.append(row['touchdown_delay_ms'])
        events.append(row)
    dump_csv(step_out,events)
    return dict(eval_physics_samples=n,dsp_match_1to6s=md/nd,ssp_match_1to6s=ms/ns,flight_fraction=flight/n,
                both_fraction=both/n,both_outside_dsp_fraction=outside/ns,median_dsp_overlap_ms=median(overlaps),
                rmse_fz_dsp_N=math.sqrt(fd/(2*nd)),rmse_fz_ssp_N=math.sqrt(fs/(2*ns)),
                event_steps=len(events),touchdown_observed_steps=len(delays),
                touchdown_no_liftoff_steps=sum(r['touchdown_status']=='no_liftoff' for r in events),
                touchdown_missing_by_dsp_end_steps=sum(r['touchdown_status']=='not_by_next_dsp_end' for r in events),
                touchdown_delay_median_ms=median(delays),touchdown_abs_delay_median_ms=median([abs(x) for x in delays]),
                touchdown_late_steps=sum(x>PHYS_DT*1000+1e-6 for x in delays),
                touchdown_early_steps=sum(x<-PHYS_DT*1000-1e-6 for x in delays))





def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def check_source(root):
    """Strict normalized-LF check against Work's source manifest for a638b09."""
    errors=[]; actual={}
    for rel, expected in EXPECTED_SOURCE.items():
        path=root/rel
        if not path.is_file(): errors.append("missing "+rel); continue
        actual[rel]=sha(path)
        if actual[rel]!=expected: errors.append("changed "+rel)
    require(not errors, "Source mismatch against bal05 a638b09:\n  "+"\n  ".join(errors))
    return actual


def versions():
    out={}
    for n in ("mujoco","numpy","scipy","better-actuator-models","osqp"):
        try: out[n]=version(n)
        except Exception: out[n]="not found"
    return out


def worker(root, mode, v, duration, folder, gui=False, plot=True):
    require(mode in AB_MODES, "Unexpected mode")
    check_source(root)
    attach(root)
    pl=PlanningConfig(); sr=api.SRBDConfig()
    require(asdict(pl)==EXPECTED_PLANNING, "Planning config differs from bal05")
    actual=asdict(sr); actual['q']=list(actual['q'])
    require(actual==EXPECTED_SRBD, "SRBD config differs from bal05")
    original=tester.WalkingController
    # Native baseline is untouched. The only candidate change is ctl.mpc.
    def create(*args, **kwargs):
        ctl=original(*args, **kwargs)
        ctl.mpc=solver(ctl.mpc,mode)
        require(isinstance(ctl.mpc,LineMPC) and ctl.mpc.mode==mode,
                "Failed to install candidate solver")
        return ctl
    args=SimpleNamespace(hz=50,vx=v,duration=duration,dsp_ms=40.,ssp_ms=160.,
        height_mm=8.,emf=.8,velocity_gain=2.,qy=15.,qvy=1.,
        discretization='euler',split=False,ik_base='nominal',swing_lookahead=1,
        gui=gui,view_speed=.5,view_hold=1.5,plot=plot,stop_tilt=60.,out=folder)
    tester.test_plan(pl)
    try:
        if mode=='exact6_active': tester.WalkingController=create
        s=tester.run(args,pl)
    finally:
        tester.WalkingController=original
    # Native diagnostic can return False without a nonzero process status.
    # Parent still reads summary and records partial runs.
    require(isinstance(s,dict),"Native runner did not return a summary")


def check_summary(j,v,duration):
    expected=dict(hz=50,vx_mps=v,dsp_ms=40,ssp_ms=160,height_mm=8,emf=.8,
        velocity_gain=2,qy=15,qvy=1,swing_lookahead=1,lipm_dt_s=.02,
        lipm_steps=40,lipm_horizon_s=.8,srbd_dt_s=.02,srbd_steps=10,srbd_horizon_s=.2)
    require(all(math.isclose(float(j[k]),x,rel_tol=0,abs_tol=1e-9) for k,x in expected.items()),"Unexpected native parameters")
    require(j['discretization']=='euler' and not j['split'] and j['ik_base']=='nominal',"Unexpected controller options")
    require(j['mpc_weight_profile']=='bal05' and j['lipm_weights']==dict(q_zmp=1.,q_vel=.08,r_jerk=1.5e-7)
        and j['srbd_q']==EXPECTED_SRBD['q'] and j['srbd_r_force']==.00015,"Effective weights differ from bal05")
    require(j['stop']=='completed' and abs(j['time_s']-duration)<TOL,"Incomplete run: "+j['stop'])
    require(j['control_samples']==round(duration/DT) and j['physics_samples']==round(duration/PHYS_DT),"Incomplete samples")


def qp_metrics(path,duration):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==round(duration/DT),'Missing QP samples')
    status=Counter(r['qp_status'].strip().lower() for r in rows)
    require(set(status)<= {'solved','solved inaccurate'},'Unexpected solver status: '+str(status))
    violation=np.array([float(r['qp_violation']) for r in rows]); iterations=np.array([int(r['qp_iterations']) for r in rows])
    ctl=np.array([float(r['controller_ms']) for r in rows]); qp=np.array([float(r['qp_ms']) for r in rows]); slv=np.array([float(r['solver_ms']) for r in rows]);
    require(np.isfinite(np.r_[violation,ctl,qp,slv]).all() and np.min(violation)>=0 and np.max(violation)<=1e-4,'Invalid QP metrics')
    require(np.min(iterations)>0 and np.max(iterations)<=10000 and all(int(r['qp_nodes'])==10 for r in rows),'Unexpected horizon/iterations')
    require(np.min(np.r_[ctl,qp,slv])>=0,'Invalid timing')
    tail=[r for r in rows if float(r['t_start_s'])>=1-TOL]
    actual=np.array([float(r['vel_x']) for r in tail]); ref=np.array([float(r['vel_ref_x']) for r in tail]); ff=np.array([float(r['vx_ff_mps']) for r in tail]);
    require(np.isfinite(np.r_[actual,ref,ff]).all(),'Invalid CoM velocity')
    out=dict(qp_solved=status['solved'],qp_solved_inaccurate=status['solved inaccurate'],
        qp_max_violation=float(violation.max()),qp_iterations_p50=float(np.median(iterations)),
        qp_iterations_p95=float(np.percentile(iterations,95)),qp_iterations_max=int(iterations.max()),
        controller_over_10ms=int(np.sum(ctl>10)),controller_over_20ms=int(np.sum(ctl>20)),
        vx_actual_mean_mps=float(np.mean(actual)),vx_actual_min_mps=float(np.min(actual)),
        vx_actual_max_mps=float(np.max(actual)),vx_actual_negative_fraction=float(np.mean(actual<0)),
        vx_lipm_k1_rmse_mps=float(np.sqrt(np.mean((ref-actual)**2))),
        vx_ff_mean_mps=float(np.mean(ff)),max_abs_yaw_deg=max(abs(float(r['rpy_deg_yaw'])) for r in rows))
    for name,a in [('controller',ctl),('qp',qp),('solver',slv)]:
        for p in (50,95,99): out[f'{name}_p{p}_ms']=float(np.percentile(a,p))
        out[f'{name}_max_ms']=float(a.max())
    return out


def deltas(rows):
    out=[]
    fields=['distance_abs_error_mm','rmse_vx_mps','rmse_cycle_mean_vx_mps',
        'com_x_rmse_mm','com_y_rmse_mm','com_z_rmse_mm','max_tilt_deg','max_abs_yaw_deg',
        'rmse_fz_N','stance_torque_rmse_Nm','ssp_match_1to6s','dsp_match_1to6s',
        'flight_fraction','swing_xyz_rmse_mm','swing_z_rmse_mm','touchdown_abs_delay_median_ms',
        'controller_p50_ms','controller_p95_ms','controller_p99_ms','controller_max_ms',
        'controller_over_20ms','qp_p95_ms','qp_iterations_p50','qp_max_violation']
    for v in sorted({r['vx_mps'] for r in rows}):
        base=next((r for r in rows if r['vx_mps']==v and r['mode']=='point' and r['status']=='ok'),None)
        cand=next((r for r in rows if r['vx_mps']==v and r['mode']=='exact6_active' and r['status']=='ok'),None)
        if base is None or cand is None: continue
        for k in fields:
            a=base.get(k); b=cand.get(k)
            if a is None or b is None: continue
            out.append(dict(vx_mps=v,metric=k,point=a,exact6_active=b,delta=b-a,
                delta_pct=100*(b-a)/abs(a) if abs(a)>1e-15 else None))
    return out


def analyze_case(folder, row, v, duration):
    """Analyze existing native logs; never launch or modify the controller."""
    files=list(folder.glob('*_summary.json')); require(len(files)==1,'Missing/ambiguous native summary')
    j=json.loads(files[0].read_text(encoding='utf-8')); row.update(j)
    row['status']='incomplete'; check_summary(j,v,duration)
    stem=files[0].name.removesuffix('_summary.json'); ctl=folder/(stem+'_control.csv'); phy=folder/(stem+'_physics.csv')
    row.update(control_metrics(ctl,1,duration))
    row.update(qp_metrics(ctl,duration))
    # Reuse native 1..6s column names for 6s only; for 16s retain
    # original summary and separately label full 1..16s contact metrics.
    pm=physics_metrics(phy,duration,folder/'step_events.csv')
    if duration!=6.:
        for key in ('dsp_match_1to6s','ssp_match_1to6s'):
            pm[key.replace('1to6s','1to16s')]=pm.pop(key)
    row.update(pm)
    row.update(distance_abs_error_mm=1000*abs(j['dx_m']-j['request_m']),
        distance_signed_error_mm=1000*(j['dx_m']-j['request_m']),
        com_x_rmse_mm=1000*j['com_ref_rmse_m'][0],com_y_rmse_mm=1000*j['com_ref_rmse_m'][1],
        com_z_rmse_mm=1000*j['com_ref_rmse_m'][2],status='ok')
    return j, phy


def reanalyze(out):
    """Recover complete logs from a previous run without repeating simulation."""
    out=out.resolve()
    info=json.loads((out/'manifest.json').read_text(encoding='utf-8-sig'))
    require(info['reference_commit']==REV and info['source_sha256']==EXPECTED_SOURCE,
            'Existing result manifest does not match the bal05 source')
    require(info['modes']==list(AB_MODES) and info['case_order']==[[mode,v] for v in (.02,.06) for mode in AB_MODES],
            'Unexpected cases in manifest')
    duration=float(info['duration_s']); require(duration in (6.,16.),'Unexpected duration')
    rows=[]; failed=False
    for mode,v in [(mode,v) for v in (.02,.06) for mode in AB_MODES]:
        folder=out/f'{mode}_{1000*v:g}mmps'
        row=dict(mode=mode,vx_mps=v,status='error',folder=folder.name,
            decision_vars=120 if mode=='point' else 72,constraint_rows=220 if mode=='point' else 120)
        try:
            j,_=analyze_case(folder,row,v,duration)
            if not j['walking_diagnostic_pass']: failed=True
            print(f"{folder.name}: {j['stop']} | pass={j['walking_diagnostic_pass']} | controller P95={row['controller_p95_ms']:.3f} ms",flush=True)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:
            row.update(status='error',error=str(e)); failed=True
            print(f'{folder.name}: FAILED: {e}',flush=True)
        rows.append(row)
    dump_csv(out/'comparison_recovered.csv',rows)
    d=deltas(rows)
    if d: dump_csv(out/'paired_deltas_recovered.csv',d)
    print('Recovered results:',out/'comparison_recovered.csv',flush=True)
    return int(failed)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--gui',action='store_true'); p.add_argument('--no-plot',action='store_true')
    p.add_argument('--plot',action='store_true',help='Native plots are enabled by default')
    p.add_argument('--reanalyze',type=Path,help='Recover metrics from an existing result folder without simulation')
    p.add_argument('--check',action='store_true',help='Verify source hashes; do not run simulation')
    p.add_argument('--dry-run',action='store_true',help='Verify source and print four run commands')
    p.add_argument('--compact',action='store_true',help='Remove physics CSV only after successful analysis')
    p.add_argument('--duration',type=float,default=6.,help='6 or 16 seconds (full gait cycles)')
    p.add_argument('--out',type=Path); p.add_argument('--timeout',type=float,default=300.)
    # Internal worker mode; runs in a fresh Python process per case.
    p.add_argument('--worker',choices=AB_MODES,help=argparse.SUPPRESS)
    p.add_argument('--worker-vx',type=float,choices=(.02,.06),help=argparse.SUPPRESS)
    a=p.parse_args(); root=a.root.resolve()
    if a.reanalyze is not None:
        if a.worker or a.check or a.dry_run or a.out: p.error('--reanalyze is a separate operation')
        return reanalyze(a.reanalyze)
    if a.duration not in (6.,16.) or not math.isfinite(a.timeout) or a.timeout<=0: p.error('Use --duration 6 or 16 and positive timeout')
    if a.worker:
        if a.out is None or a.worker_vx is None: p.error('Internal worker missing parameters')
        worker(root,a.worker,a.worker_vx,a.duration,a.out,a.gui,not a.no_plot)
        return 0
    try: source_hashes=check_source(root)
    except (OSError,ValueError) as e: p.error(str(e))
    print('CHECK PASS: source matches V7 bal05 a638b09 (LF/CRLF normalized).',flush=True)
    if a.check: return 0
    out=(a.out or root/'main copy'/'exact6_active_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    cases=[(mode,v) for v in (.02,.06) for mode in AB_MODES]
    if not a.dry_run:
        out.mkdir(parents=True,exist_ok=False)
        try: git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
        except OSError: git='unavailable'
        info=dict(reference_commit=REV,git_head=git,source_sha256=source_hashes,
            script_sha256=sha(Path(__file__)),versions=versions(),python=sys.version,
            planning=EXPECTED_PLANNING,srbd=EXPECTED_SRBD,modes=list(AB_MODES),
            case_order=cases,duration_s=a.duration,gui=a.gui,compact=a.compact,
            threads=1,eval_start_s=1,solver_mode='original OSQP; no fallback',
            decision_dims={'point':[120,220],'exact6_active':[72,120]},
            timing='Sequential closed-loop measurements; no same-state replay; native controller timer excludes physics and GUI')
        (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    rows=[]; failed=False
    for mode,v in cases:
        folder=out/f'{mode}_{1000*v:g}mmps'
        cmd=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--worker',mode,
             '--worker-vx',str(v),'--duration',str(a.duration),'--out',str(folder)]
        if a.gui: cmd+=['--gui']
        if a.no_plot: cmd+=['--no-plot']
        print(f'{mode} | vx={v:g} m/s | {a.duration:g} s',flush=True)
        if a.dry_run: print(subprocess.list2cmdline(cmd)); continue
        folder.mkdir(); row=dict(mode=mode,vx_mps=v,status='error',folder=folder.name,
            decision_vars=120 if mode=='point' else 72,constraint_rows=220 if mode=='point' else 120)
        try:
            require(check_source(root)==source_hashes,'Source changed during test')
            with (folder/'run.log').open('w',encoding='utf-8') as log:
                ret=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
            require(ret.returncode==0,f'Worker exit {ret.returncode}; see run.log')
            j,phy=analyze_case(folder,row,v,a.duration)
            require(check_source(root)==source_hashes,'Source changed during test')
            if not j['walking_diagnostic_pass']: failed=True
            if a.compact and j['walking_diagnostic_pass']: phy.unlink()
            print(f"  {j['stop']} | pass={j['walking_diagnostic_pass']} | dx={1000*j['dx_m']:.3f} mm | "
                f"cycle RMSE={1000*j['rmse_cycle_mean_vx_mps']:.3f} mm/s | controller P95={row['controller_p95_ms']:.3f} ms | "
                f"over20={row['controller_over_20ms']} | QP={row['qp_solved']}/{j['control_samples']} solved, inaccurate={row['qp_solved_inaccurate']}",flush=True)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.TimeoutExpired) as e:
            row.update(status='error',error=str(e)); failed=True; print('  FAILED:',e,flush=True)
            (folder/'analysis_error.log').write_text(traceback.format_exc(),encoding='utf-8')
        rows.append(row); dump_csv(out/'comparison.csv',rows)
        d=deltas(rows)
        if d: dump_csv(out/'paired_deltas.csv',d)
    if a.dry_run: return 0
    print('Results:',out,flush=True)
    return int(failed)


if __name__=='__main__':
    raise SystemExit(main())
