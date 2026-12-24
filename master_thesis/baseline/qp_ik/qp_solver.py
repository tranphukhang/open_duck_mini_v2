import torch

from ..config import BaselineConfig


class BatchedQPSolver:
    """Hybrid equality-KKT and projected active-set QP solver.

    Problem:
        min 0.5 * v.T @ H @ v + g.T @ v
        s.t. C @ v = 0
             lower <= v[6:] <= upper

    Variable size: 16 generalized velocities.
    Equality constraints: 10 rows (unused rows are zero).
    Joint velocity bounds: 10 joints; floating base is unbounded.
    """

    def __init__(self, cfg: BaselineConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.max_iter = cfg.qp_max_iterations
        self.tol = cfg.qp_constraint_tol

        if self.max_iter < 1 or self.tol <= 0:
            raise ValueError('Invalid QP solver settings')

        self.I16 = torch.eye(16, device=self.device, dtype=self.dtype)

        # Numerical tolerances used in the tested active-set algorithm.
        self.reg = 1e-10
        self.feasible_tol = 1e-9
        self.multiplier_tol = 1e-8
        self.direction_tol = 1e-12

    def _tensor(self, value):
        return torch.as_tensor(
            value, device=self.device, dtype=self.dtype
        )

    @staticmethod
    def _residuals(v, C, lo, hi):
        eq = (C @ v[..., None]).abs().amax(dim=(1, 2))
        bound = torch.maximum(
            (lo - v[:, 6:]).amax(dim=-1),
            (v[:, 6:] - hi).amax(dim=-1)
        ).clamp_min(0.0)
        return eq, bound

    def _blocking_bound(self, star, v, active, lo, hi, ids):
        """Find the first joint bound reached along the feasible direction."""
        eps = self.direction_tol
        pv = star[:, 6:] - v[:, 6:]
        inf = torch.full_like(lo, float('inf'))

        ratio_hi = torch.where(
            (active == 0) & (pv > eps)
            & (star[:, 6:] > hi + self.feasible_tol),
            (hi - v[:, 6:]) / pv.clamp_min(eps),
            inf
        )
        ratio_lo = torch.where(
            (active == 0) & (pv < -eps)
            & (star[:, 6:] < lo - self.feasible_tol),
            (lo - v[:, 6:]) / pv.clamp_max(-eps),
            inf
        )

        alpha, j = torch.minimum(ratio_hi, ratio_lo).min(dim=-1)
        sign = torch.where(
            ratio_hi[ids, j] < ratio_lo[ids, j], 1, -1
        ).to(torch.int8)
        return alpha, j, sign

    def _projected_active_set(self, H, g, C, lo, hi):
        """Solve bounded QPs after eliminating contact equalities."""
        n = len(g)
        ids = torch.arange(n, device=self.device)

        # Solve for H^{-1} once per QP and symmetrize numerically.
        inv, stat = torch.linalg.solve_ex(
            H, self.I16.expand(n, -1, -1)
        )
        inv = 0.5 * (inv + inv.transpose(-1, -2))
        uncon = -(inv @ g[..., None])[..., 0]

        success = (
            (stat == 0)
            & (lo <= hi).all(dim=-1)
            & (lo <= self.feasible_tol).all(dim=-1)
            & (hi >= -self.feasible_tol).all(dim=-1)
        )

        # Equality-constrained minimizer using the Schur complement.
        HC = inv @ C.transpose(-1, -2)
        K = C @ HC
        mask = C.abs().amax(dim=-1) > 0
        reg = torch.where(
            mask, torch.full_like(lo, self.reg), torch.ones_like(lo)
        )
        K = 0.5 * (K + K.transpose(-1, -2)) + torch.diag_embed(reg)

        lam, stat = torch.linalg.solve_ex(K, C @ uncon[..., None])
        success &= (stat == 0)
        v0 = uncon - (HC @ lam)[..., 0]

        done = (
            (v0[:, 6:] >= lo - self.feasible_tol).all(dim=-1)
            & (v0[:, 6:] <= hi + self.feasible_tol).all(dim=-1)
        )
        iterations = torch.ones(n, device=self.device, dtype=torch.long)

        def finish(v):
            eq, bound = self._residuals(v, C, lo, hi)
            good = (
                done & success & torch.isfinite(v).all(dim=-1)
                & (eq <= self.tol) & (bound <= self.tol)
            )
            return v, good, eq, bound, iterations

        if bool(done.all()):
            return finish(v0)

        # Project active joint-bound directions into the contact null space.
        # Only the last 10 columns are required for joint constraints.
        HJ = inv[:, :, 6:]
        Pc, stat = torch.linalg.solve_ex(K, C @ HJ)
        success &= (stat == 0)
        Pj = HJ - HC @ Pc
        Pjj = Pj[:, 6:, :]
        Pjj = 0.5 * (Pjj + Pjj.transpose(-1, -2))

        # Active set: 0 = inactive, +1 = upper bound, -1 = lower bound.
        active = torch.zeros((n, 10), device=self.device, dtype=torch.int8)
        v = torch.zeros_like(g)
        inf = torch.full_like(lo, float('inf'))

        # Start from the feasible origin and reach the first blocking bound.
        alpha, j, sign = self._blocking_bound(v0, v, active, lo, hi, ids)
        blocked = (alpha < 1.0 - self.direction_tol) & ~done
        v = v0 * torch.where(blocked, alpha.clamp(0, 1), 1.0)[:, None]
        active[ids, j] = torch.where(blocked, sign, active[ids, j])
        done |= ~blocked

        for _ in range(self.max_iter - 1):
            if bool(done.all()):
                break
            iterations += ~done

            # Reduced system: at most 10 active joint constraints.
            signs = active.to(self.dtype)
            Kb = Pjj * signs[:, :, None] * signs[:, None, :]
            reg = torch.where(
                active != 0, torch.full_like(lo, self.reg), torch.ones_like(lo)
            )
            Kb = Kb + torch.diag_embed(reg)
            rhs = torch.where(active > 0, hi, torch.where(active < 0, -lo, 0.0))

            lm, stat = torch.linalg.solve_ex(
                Kb, (signs * v0[:, 6:] - rhs)[..., None]
            )
            lm = lm[..., 0]
            star = v0 - (Pj @ (signs * lm)[..., None])[..., 0]

            # Move towards the constrained minimizer without crossing bounds.
            alpha, j, sign = self._blocking_bound(star, v, active, lo, hi, ids)
            blocked = (alpha < 1.0 - self.direction_tol) & ~done
            new_v = v + (star - v) * torch.where(
                blocked, alpha.clamp(0, 1), 1.0
            )[:, None]
            v = torch.where(done[:, None], v, new_v)

            new_active = active.clone()
            new_active[ids, j] = torch.where(blocked, sign, active[ids, j])

            # Release a bound when its multiplier violates the KKT sign.
            active_lm = torch.where(active != 0, lm, inf)
            min_lm, j_release = active_lm.min(dim=-1)
            release = (~blocked) & (~done) & (min_lm < -self.multiplier_tol)
            new_active[ids, j_release] = torch.where(
                release, 0, new_active[ids, j_release]
            )

            active = new_active
            success &= (stat == 0)
            done |= (~blocked) & (~release)

        return finish(v)

    @torch.no_grad()
    def solve(self, H, g, C, lower, upper):
        """Solve a batch of V8 QPs and return solutions and diagnostics."""
        H = self._tensor(H)
        g = self._tensor(g)
        C = self._tensor(C)
        lo = self._tensor(lower)
        hi = self._tensor(upper)
        n = len(g)

        if H.shape != (n, 16, 16) or g.shape != (n, 16):
            raise ValueError('Invalid QP objective shape')
        if C.shape != (n, 10, 16):
            raise ValueError('Expected equality shape [N, 10, 16]')
        if lo.shape != (n, 10) or hi.shape != (n, 10):
            raise ValueError('Expected joint bounds shape [N, 10]')

        # Stage 1: solve the equality-constrained QP directly.
        mask = C.abs().amax(dim=-1) > 0
        reg = torch.where(
            mask, torch.full_like(lo, self.reg), torch.ones_like(lo)
        )

        KKT = torch.cat([
            torch.cat([H, C.transpose(-1, -2)], dim=-1),
            torch.cat([C, -torch.diag_embed(reg)], dim=-1),
        ], dim=-2)
        rhs = torch.cat([-g, torch.zeros_like(lo)], dim=-1)

        solution, stat = torch.linalg.solve_ex(KKT, rhs[..., None])
        v = solution[:, :16, 0].clone()
        eq, bound = self._residuals(v, C, lo, hi)

        good = (
            (stat == 0) & torch.isfinite(v).all(dim=-1)
            & (eq <= self.tol) & (bound <= self.feasible_tol)
            & (lo <= hi).all(dim=-1)
            & (lo <= self.feasible_tol).all(dim=-1)
            & (hi >= -self.feasible_tol).all(dim=-1)
        )
        iterations = torch.ones(n, device=self.device, dtype=torch.long)

        # Stage 2: only QPs that failed the fast check enter the active set.
        if not bool(good.all()):
            bad = ~good
            v_sub, good_sub, eq_sub, bound_sub, it_sub = (
                self._projected_active_set(
                    H[bad], g[bad], C[bad], lo[bad], hi[bad]
                )
            )
            v[bad] = v_sub
            good[bad] = good_sub
            eq[bad] = eq_sub
            bound[bad] = bound_sub
            iterations[bad] += it_sub

        return {
            'velocity': v,
            'success': good,
            'equality_residual': eq,
            'bound_residual': bound,
            'iterations': iterations,
        }