"""Condensed wrench5 line-contact SRBD QP, V7 bal05; no actuator commands.
Contact schedule is commanded, not load-confirmed. First F pose measured.
Optional split aligns prediction nodes with planned transitions.
Point mode constrains the line wrench to zero direct moment at F.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy import sparse
from .srbd_model import state_vector,continuous_model,discretize,condense,euler_rate_map
from . import robot_geometry as geo
from .line_contact import local_wrench5, decompose_wrench5, point_wrench, encode_wrench5
from .contact_constraints import (contact_points_world,point_forces_to_wrench,
    constraint_matrix,force_reference,violation,clean_roundoff)


@dataclass(frozen=True)
class SRBDConfig:
    # V7 bal05: shared SRBD defaults for standing and walking.
    q: tuple=(500.,15.,350.,8.,5.,3.,4.,1.,2.,.012,.015,.015,0.)
    r_force: float=1.5e-4
    mu: float=.8
    point_cap: float=15.
    foot_cap: float=30.
    gravity: float=9.81
    discretization: str='euler'
    split_transitions: bool=False
    eps_abs: float=1e-6
    eps_rel: float=1e-6
    constraint_tol: float=1e-4
    max_iter: int=10000
    contact_model: str='line'
    def __post_init__(self):
        if self.contact_model not in ('line', 'point'):
            raise ValueError("contact_model must be 'line' or 'point'")
        q=np.asarray(self.q,dtype=float)
        if q.shape!=(13,) or not np.isfinite(q).all() or np.any(q<0): raise ValueError('Invalid Q')
        vals=[self.r_force,self.mu,self.point_cap,self.foot_cap,self.gravity,self.eps_abs,self.eps_rel,self.constraint_tol]
        if not np.isfinite(vals).all() or min(vals)<=0 or self.max_iter<1 or self.discretization not in ('euler','zoh'): raise ValueError('Invalid SRBD config')


@dataclass(frozen=True)
class SRBDReference:
    time: np.ndarray # N+1 nodes
    xref: np.ndarray # N end states
    contact: np.ndarray # N,2 interval starts
    origins: np.ndarray # N,2,3 at F
    rotations: np.ndarray # N,2,3,3, R_WF
    com_linearization: np.ndarray # N,3 interval start
    mixed_contact: np.ndarray # N


def reference_from_preview(state,preview,*,split=False,rpy_ref=None):
    """Retain measured anchors while current contact persists; later touchdowns
    use planned position, nominal world yaw=0 (forward walking only).
    No measured-contact gating in baseline. State & preview time must agree.
    """
    t=np.asarray(preview.time); mask=np.asarray(preview.contact,dtype=bool)
    if abs(float(state.time)-float(t[0]))>1e-6: raise ValueError('State/preview timestamp mismatch')
    ids=np.asarray(preview.srbd_indices,dtype=int)
    if split: ids=np.union1d(ids,np.flatnonzero(np.any(mask[1:]!=mask[:-1],axis=1))+1)
    a,b=ids[:-1],ids[1:]
    origin=np.asarray(preview.contact_pos).copy(); rot=np.tile(np.eye(3),(len(t),2,1,1))
    # Planner positions are projected E. Future nominal yaw is zero.
    origin[:,:,1] += geo.LINE_LATERAL_OFFSET[None,:]
    # Even an inactive first foot uses measured F so returned wrench axes match Stage 5.
    origin[0]=state.contact_pos; rot[0]=state.contact_rot
    for i in range(2):
        if mask[0,i]:
            stop=np.flatnonzero(~mask[:,i]); stop=int(stop[0]) if len(stop) else len(t)
            origin[:stop,i]=state.contact_pos[i]; rot[:stop,i]=state.contact_rot[i]
    rpy=np.zeros(3) if rpy_ref is None else np.asarray(rpy_ref,dtype=float).copy()
    if rpy.shape!=(3,): raise ValueError('Invalid attitude reference')
    rpy[2]=state.base_rpy[2]+(rpy[2]-state.base_rpy[2]+np.pi)%(2*np.pi)-np.pi
    x=np.column_stack((preview.com_pos[b],np.tile(rpy,(len(b),1)),preview.com_vel[b],np.zeros((len(b),3)),np.ones(len(b))))
    com=np.asarray(preview.com_pos[a]).copy(); com[0]=state.com_pos
    mixed=np.array([np.any(mask[i:j]!=mask[i]) for i,j in zip(a,b)])
    return SRBDReference(t[ids].copy(),x,mask[a].copy(),origin[a],rot[a],com,mixed)


def standing_reference(state,com_target,*,dt=.04,N=10,contact=(True,True),rpy_ref=(0.,0.,0.)):
    """Static target for later Stage 7, no foot motion planned."""
    rpy=np.asarray(rpy_ref,dtype=float).copy()
    rpy[2]=state.base_rpy[2]+(rpy[2]-state.base_rpy[2]+np.pi)%(2*np.pi)-np.pi
    x=np.r_[com_target,rpy,np.zeros(6),1.]
    return SRBDReference(state.time+np.arange(N+1)*dt,np.tile(x,(N,1)),np.tile(np.asarray(contact,dtype=bool),(N,1)),np.tile(state.contact_pos,(N,1,1)),np.tile(state.contact_rot,(N,1,1,1)),np.tile(state.com_pos,(N,1)),np.zeros(N,dtype=bool))


@dataclass(frozen=True)
class QPData:
    P: np.ndarray
    q: np.ndarray
    C: object
    l: np.ndarray
    u: np.ndarray
    Phi: np.ndarray
    Gamma: np.ndarray
    Ad: np.ndarray
    Bd: np.ndarray
    fref: np.ndarray


@dataclass(frozen=True)
class SRBDResult:
    wrench_F: np.ndarray # first (2,6); measured F axes and origins
    point_forces: np.ndarray # N,2,2,3 local F
    wrenches_F: np.ndarray # N,2,6
    states: np.ndarray # N+1,13
    active: np.ndarray
    status: str
    iterations: int
    constraint_violation: float # raw solver solution
    cleanup_max: float
    elapsed_ms: float
    solver_ms: float


class SRBDMPC:
    """V7 bal05 + wrench5_active; native OSQP driver and SRBDResult interface."""
    formulation = "wrench5_active"

    def __init__(self, mass, cfg=SRBDConfig()):
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError('Invalid mass')
        self.mass = float(mass)
        self.cfg = cfg
        self.formulation = (
            'wrench5_active' if cfg.contact_model == 'line' else 'wrench5_active_point'
        )
        self.n = 5
        self.T, self.R, self.C, self.lo, self.hi = [
            np.stack(v) for v in zip(*(local_wrench5(i, cfg) for i in range(2)))
        ]
        self._plans = {}

    def template(self, contact):
        """Cache time-independent constraint blocks and reference by planned support mask."""
        key = contact.tobytes()
        if key not in self._plans:
            N = len(contact)
            n = self.n
            keep = contact.ravel()
            if not np.any(keep):
                raise RuntimeError("No planned support in SRBD horizon")
            feet = np.flatnonzero(keep)
            sides = feet % 2
            cols = (feet[:, None] * n + np.arange(n)).ravel()
            blocks = self.C[sides]
            C = sparse.block_diag(list(blocks), format="csc")
            C.eliminate_zeros()
            lo = self.lo[sides].ravel()
            hi = np.where(contact.ravel()[feet, None], self.hi[sides], 0.0).ravel()
            ref = encode_wrench5(
                force_reference(contact, self.mass, self.cfg.gravity)
            ).ravel()[cols]
            idx = np.arange(n * len(feet)).reshape(-1, n)
            if self.cfg.contact_model == 'point':
                # Zero My/a and Mz/a of each active foot at its existing F origin.
                # The remaining force satisfies the same L1 friction pyramid.
                moment_cols = idx[:, 3:5].ravel()
                nr = moment_cols.size
                eq = sparse.csc_matrix(
                    (np.ones(nr), (np.arange(nr), moment_cols)),
                    shape=(nr, C.shape[1]),
                )
                C = sparse.vstack((C, eq), format='csc')
                lo = np.concatenate((lo, np.zeros(nr)))
                hi = np.concatenate((hi, np.zeros(nr)))
            self._plans[key] = cols, C, lo, hi, ref, idx, feet // 2, self.R[sides]
        return self._plans[key]

    def build_qp(self, state, ref):
        c = self.cfg
        x0 = state_vector(state)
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
        A[3:6, 9:12] = euler_rate_map(state.base_rpy)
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
                zip(*(discretize(A, B[k], h, c.discretization) for k, h in enumerate(dt))),
            )
        cols, C, l, u, ref_u, ix, ticks, H = self.template(ref.contact)
        Phi, Gamma = condense(Ad, Bd)
        Gamma = Gamma[:, cols]
        scales = dt / np.max(dt)
        Q = (scales[:, None] * np.asarray(c.q)).ravel()
        e = Phi @ x0 - ref.xref.ravel()
        Reg = H * (c.r_force * scales[ticks, None, None])
        P = Gamma.T @ (Q[:, None] * Gamma)
        P[ix[:, :, None], ix[:, None, :]] += Reg
        P = P + P.T
        q = 2 * (Gamma.T @ (Q * e) - np.einsum("nij,nj->ni", Reg, ref_u[ix]).ravel())
        return QPData(P, q, C, l, u, Phi, Gamma, Ad, Bd, ref_u)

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
        err = violation(qp.C, qp.l, qp.u, raw)
        if err > c.constraint_tol:
            raise RuntimeError(f"Constraint violation {err:g}")
        cols = self.template(ref.contact)[0]
        y = np.zeros((len(ref.contact), 2, self.n))
        y.ravel()[cols] = raw
        if c.contact_model == 'point':
            # The raw equalities were checked above. For roundoff cleanup only,
            # encode the centered force as two identical virtual halves so that
            # their net direct moment is exactly zero, also after cleanup.
            f = np.repeat((0.5 * y[..., :3])[..., None, :], 2, axis=-2)
        else:
            f = decompose_wrench5(y, c.mu)
        f = clean_roundoff(f, ref.contact, c.mu, c.point_cap, c.foot_cap)
        w = point_wrench(f)
        # Report the physical F wrench and state prediction after the same roundoff cleanup.
        uu = encode_wrench5(f).ravel()[cols]
        correction = np.max(np.abs(uu - raw))
        if correction > 5 * c.constraint_tol:
            raise RuntimeError("Excessive roundoff correction")
        x0 = state_vector(state)
        X = np.vstack((x0, (qp.Phi @ x0 + qp.Gamma @ uu).reshape(-1, 13)))
        return SRBDResult(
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

    def solve(self,state,ref):
        """Fail closed on solver failure; no stale wrench fallback or zero-torque command."""
        import osqp
        start=perf_counter(); qp=self.build_qp(state,ref); c=self.cfg
        solver=osqp.OSQP()
        solver.setup(P=sparse.triu(sparse.csc_matrix(qp.P),format='csc'),q=qp.q,A=qp.C,l=qp.l,u=qp.u,verbose=False,eps_abs=c.eps_abs,eps_rel=c.eps_rel,max_iter=c.max_iter,polishing=False)
        solver.warm_start(x=qp.fref.ravel()); sol=solver.solve()
        if sol.info.status_val not in (1,2) or sol.x is None: raise RuntimeError(f'SRBD QP failed: {sol.info.status}; do not apply wrench')
        return self.result_from_solution(state,ref,qp,sol.x,status=sol.info.status,iterations=sol.info.iter,elapsed_ms=(perf_counter()-start)*1000,solver_ms=sol.info.solve_time*1000)

    def solve_preview(self,state,preview):
        return self.solve(state,reference_from_preview(state,preview,split=self.cfg.split_transitions))
