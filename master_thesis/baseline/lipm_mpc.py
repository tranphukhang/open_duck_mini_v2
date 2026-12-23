import torch

from .config import BaselineConfig
from .reference_frame import FrameTransform


class LIPMMPC:
    def __init__(self, cfg: BaselineConfig, initial_com_xy=(0.0, 0.0),
                 num_envs: int = 1):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.N = cfg.lipm_prediction_steps
        self.dt = cfg.control_dt

        if self.N < 1 or cfg.lipm_com_height <= 0 or cfg.gravity <= 0:
            raise ValueError('Invalid LIPM parameters')
        if (cfg.lipm_zmp_weight < 0 or cfg.lipm_velocity_weight < 0
                or cfg.lipm_jerk_weight <= 0):
            raise ValueError('Invalid LIPM-MPC weights')

        # Model and constant optimal-control gain.
        self._build_model()
        self._build_prediction_matrices()
        self._build_optimal_gain()

        # State order for each horizontal axis: [position, velocity, acceleration].
        # Shape: [num_envs, 2, 3], with axis order X, Y.
        xy = torch.as_tensor(
            initial_com_xy, device=self.device, dtype=self.dtype
        )
        if xy.shape == (2,):
            xy = xy.unsqueeze(0).expand(num_envs, -1)
        if xy.shape != (num_envs, 2):
            raise ValueError('Invalid initial_com_xy shape')

        self.initial_state = torch.zeros(
            (num_envs, 2, 3), device=self.device, dtype=self.dtype
        )
        self.initial_state[:, :, 0] = xy
        self.x = self.initial_state.clone()
        self.x_next = self.x.clone()
        self._ready = False

    def _tensor(self, values):
        return torch.tensor(values, device=self.device, dtype=self.dtype)

    def _build_model(self):
        """Discrete LIPM with CoM jerk as the control input."""
        T = self.dt
        h = self.cfg.lipm_com_height
        g = self.cfg.gravity

        # x(k+1) = A x(k) + B u(k)
        self.A = self._tensor([
            [1.0, T,   T * T / 2.0],
            [0.0, 1.0, T],
            [0.0, 0.0, 1.0],
        ])
        self.B = self._tensor([
            T**3 / 6.0,
            T**2 / 2.0,
            T,
        ])

        # ZMP = C_zmp x; horizontal CoM velocity = C_vel x.
        self.C_zmp = self._tensor([1.0, 0.0, -h / g])
        self.C_vel = self._tensor([0.0, 1.0, 0.0])

    def _build_prediction_matrices(self):
        """X = F x(k) + G U, for k+1 ... k+N."""
        N = self.N
        F = torch.zeros((N, 3, 3), device=self.device, dtype=self.dtype)
        G = torch.zeros((N, 3, N), device=self.device, dtype=self.dtype)

        # Precompute A^0 ... A^N.
        powers = [torch.eye(3, device=self.device, dtype=self.dtype)]
        for _ in range(N):
            powers.append(powers[-1] @ self.A)

        for i in range(N):
            F[i] = powers[i + 1]
            for j in range(i + 1):
                G[i, :, j] = powers[i - j] @ self.B

        self.F = F
        self.G = G

        # Z = Fz x + Gz U
        self.Fz = torch.einsum('i,hij->hj', self.C_zmp, F)
        self.Gz = torch.einsum('i,hij->hj', self.C_zmp, G)

        # V = Fv x + Gv U
        self.Fv = torch.einsum('i,hij->hj', self.C_vel, F)
        self.Gv = torch.einsum('i,hij->hj', self.C_vel, G)

    def _build_optimal_gain(self):
        """Precompute the unconstrained optimal jerk feedback law."""
        wz = self.cfg.lipm_zmp_weight
        wv = self.cfg.lipm_velocity_weight
        wu = self.cfg.lipm_jerk_weight

        I = torch.eye(self.N, device=self.device, dtype=self.dtype)

        # Hessian with the common factor 2 omitted.
        self.H = (
            wz * (self.Gz.T @ self.Gz)
            + wv * (self.Gv.T @ self.Gv)
            + wu * I
        )

        # Factorize only once; never calculate an explicit inverse.
        L = torch.linalg.cholesky(self.H)
        Kz = torch.cholesky_solve(wz * self.Gz.T, L)
        Kv = torch.cholesky_solve(wv * self.Gv.T, L)
        Kx = -(Kz @ self.Fz + Kv @ self.Fv)

        # U* = Kx x + Kz Zref + Kv Vref
        self.gain = torch.cat([Kx, Kz, Kv], dim=1)
        self.first_gain = self.gain[0].clone()

    def reset(self, env_ids=None, com_xy=None):
        if self._ready:
            raise RuntimeError('Call advance() before reset()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.x[ids] = self.initial_state[ids]

        if com_xy is not None:
            p = torch.as_tensor(
                com_xy, device=self.device, dtype=self.dtype
            )
            if p.shape != (ids.numel(), 2):
                raise ValueError('Invalid reset CoM position shape')
            self.x[ids, :, 0] = p

        self.x_next[ids] = self.x[ids]

    def rebase(self, change: FrameTransform, env_ids=None):
        """Change the coordinate frame of the nominal LIPM state."""
        if self._ready:
            raise RuntimeError('Call advance() before rebase()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # Position: translation + rotation.
        # Velocity and acceleration: rotation only.
        self.x[ids] = change.lipm_state_to_new(self.x[ids])
        self.x_next[ids] = change.lipm_state_to_new(self.x_next[ids])

        # initial_state remains an original-world reset template.
        # The LIPM matrices and optimal-control gain are unchanged.

    def current(self):
        """Current nominal CoM state [N_env, 2, 3]."""
        return self.x.clone()

    def update(self, zmp_preview, velocity_xy_preview,
               return_prediction: bool = False):
        """Solve LIPM-MPC for one control tick.

        zmp_preview:         [N_env, N+1, 2]
        velocity_xy_preview: [N_env, N+1, 2]
        References include k; optimization uses k+1 ... k+N.
        """
        if self._ready:
            raise RuntimeError('Call advance() before updating again')

        z = torch.as_tensor(
            zmp_preview, device=self.device, dtype=self.dtype
        )
        v = torch.as_tensor(
            velocity_xy_preview, device=self.device, dtype=self.dtype
        )
        shape = (self.num_envs, self.N + 1, 2)
        if z.shape != shape or v.shape != shape:
            raise ValueError('Invalid MPC reference preview shape')

        # Stack [current state, future ZMP reference, future velocity reference].
        # Shape: [N_env, 2, 3 + 2*N].
        rhs = torch.cat([
            self.x,
            z[:, 1:].transpose(1, 2),
            v[:, 1:].transpose(1, 2),
        ], dim=-1)

        if return_prediction:
            # Full jerk sequence [N_env, 2, N].
            U = rhs @ self.gain.T
            u0 = U[:, :, 0]
        else:
            # Fast control mode: calculate only the first optimal jerk.
            u0 = rhs @ self.first_gain

        # State at the next control tick.
        self.x_next = self.x @ self.A.T + u0[:, :, None] * self.B
        self._ready = True

        out = {
            'jerk': u0,
            'state_next': self.x_next.clone(),
            'com_xy_ref': self.x_next[:, :, 0].clone(),
            'com_velocity_xy_ref': self.x_next[:, :, 1].clone(),
            'com_acceleration_xy_ref': self.x_next[:, :, 2].clone(),
        }

        if return_prediction:
            # Full state prediction: [N_env, N, 2, 3].
            future = (
                torch.einsum('hij,nej->nhei', self.F, self.x)
                + torch.einsum('hij,nej->nhei', self.G, U)
            )

            # Include the current state at k.
            state_preview = torch.cat([self.x[:, None], future], dim=1)
            out['jerk_preview'] = U.transpose(1, 2)
            out['state_preview'] = state_preview
            out['zmp_prediction'] = state_preview @ self.C_zmp

        return out

    def advance(self):
        """Use x(k+1) as the initial state of the next MPC cycle."""
        if not self._ready:
            raise RuntimeError('Call update() before advance()')
        self.x = self.x_next.clone()
        self._ready = False