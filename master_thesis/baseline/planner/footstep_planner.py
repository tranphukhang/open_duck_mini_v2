import torch

from ..config import BaselineConfig
from ..reference_frame import FrameTransform
from .contact_scheduler import ContactScheduler


class FootstepPlanner:
    def __init__(self, cfg: BaselineConfig, home_feet,
                 num_envs: int = 1, floor_z: float = 0.0):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        self.floor_z = floor_z

        # Home positions in the nominal frame at yaw = 0.
        # Foot order: left = 0, right = 1.
        home = torch.as_tensor(
            home_feet, device=self.device, dtype=self.dtype
        )
        if home.shape == (2, 3):
            home = home.unsqueeze(0).expand(num_envs, -1, -1)
        if home.shape != (num_envs, 2, 3):
            raise ValueError('Expected home_feet shape [N, 2, 3]')

        self.home_center_xy = home[:, :, :2].mean(dim=1)
        self.home_offsets_xy = (
            home[:, :, :2] - self.home_center_xy[:, None, :]
        )

        self.p_land_nom = torch.zeros(
            (num_envs, 3), device=self.device, dtype=self.dtype
        )
        self.p_land_ref = torch.zeros_like(self.p_land_nom)
        self.yaw_land_nom = torch.zeros(
            num_envs, device=self.device, dtype=self.dtype
        )
        self.yaw_land_ref = torch.zeros_like(self.yaw_land_nom)

        self.valid = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )
        self.last_step = torch.full(
            (num_envs,), -1, device=self.device, dtype=torch.long
        )
        self.swing = torch.full_like(self.last_step, -1)

    @staticmethod
    def rotate_xy(vector, yaw):
        """Rotate horizontal vectors about the vertical axis."""
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        x = vector[..., 0]
        y = vector[..., 1]
        return torch.stack([
            c * x - s * y,
            s * x + c * y,
        ], dim=-1)

    def reset(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.valid[ids] = False
        self.last_step[ids] = -1
        self.swing[ids] = -1
        self.p_land_nom[ids] = 0.0
        self.p_land_ref[ids] = 0.0
        self.yaw_land_nom[ids] = 0.0
        self.yaw_land_ref[ids] = 0.0

    def rebase(self, change: FrameTransform, env_ids=None):
        """Express committed landing targets in the new planning frame."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        valid = self.valid[ids]

        # Transform only committed landing poses.
        # Invalid targets remain unchanged in STAND.
        for name in ('p_land_nom', 'p_land_ref'):
            values = getattr(self, name)
            old = values[ids]
            values[ids] = torch.where(
                valid[:, None], change.points_to_new(old), old
            )

        for name in ('yaw_land_nom', 'yaw_land_ref'):
            values = getattr(self, name)
            old = values[ids]
            values[ids] = torch.where(
                valid, change.yaw_to_new(old), old
            )

        # home_center_xy and home_offsets_xy are initial templates.
        # The nominal landing computation still uses the current center
        # and yaw supplied by MotionPlanner.

    def integrate_command(self, center_xy, yaw, velocity_preview, ticks):
        """Predict the nominal center and heading over ticks.

        velocity_preview: [N, H+1, 3], from tick k to k+H.
        The command is expressed in the nominal body frame.
        """
        dt = self.cfg.control_dt
        N = self.num_envs

        center_xy = torch.as_tensor(
            center_xy, device=self.device, dtype=self.dtype
        )
        yaw = torch.as_tensor(yaw, device=self.device, dtype=self.dtype)
        v = torch.as_tensor(
            velocity_preview, device=self.device, dtype=self.dtype
        )
        ticks = torch.as_tensor(
            ticks, device=self.device, dtype=torch.long
        )

        if center_xy.shape != (N, 2) or yaw.shape != (N,):
            raise ValueError('Invalid nominal pose shape')
        if v.ndim != 3 or v.shape[0] != N or v.shape[-1] != 3:
            raise ValueError('Invalid velocity preview shape')
        if ticks.shape != (N,):
            raise ValueError('Invalid ticks shape')

        H = v.shape[1] - 1
        if H < 1 or torch.any(ticks < 0) or torch.any(ticks > H):
            raise ValueError('Velocity preview is too short')

        # Integrate the piecewise-linear command over each tick.
        omega0 = v[:, :-1, 2]
        omega1 = v[:, 1:, 2]
        dyaw = 0.5 * dt * (omega0 + omega1)

        yaw_start = yaw[:, None] + torch.cumsum(dyaw, dim=1) - dyaw
        yaw_mid = yaw_start + dt * (3 * omega0 + omega1) / 8.0

        delta_body = 0.5 * dt * (v[:, :-1, :2] + v[:, 1:, :2])
        delta_world = self.rotate_xy(delta_body, yaw_mid)

        mask = (
            torch.arange(H, device=self.device)[None, :] < ticks[:, None]
        )

        center_end = center_xy + (
            delta_world * mask[:, :, None]
        ).sum(dim=1)
        yaw_end = yaw + (dyaw * mask).sum(dim=1)

        return center_end, yaw_end

    def predict_landing(self, center_xy, yaw, velocity_preview,
                        step_ticks, swing, correction=None,
                        closing_step=None):
        """Pure calculation, does not modify the committed plan."""
        N = self.num_envs
        swing = torch.as_tensor(
            swing, device=self.device, dtype=torch.long
        )
        if swing.shape != (N,):
            raise ValueError('Invalid swing shape')
        if torch.any((swing < -1) | (swing > 1)):
            raise ValueError('Invalid swing foot index')

        center_end, yaw_end = self.integrate_command(
            center_xy, yaw, velocity_preview, step_ticks
        )

        # The -1 index in STAND is a placeholder, never committed.
        ids = torch.arange(N, device=self.device)
        offsets = self.home_offsets_xy[ids, swing.clamp(0, 1)]

        p_xy_nom = center_end + self.rotate_xy(offsets, yaw_end)
        z = torch.full(
            (N, 1), self.floor_z,
            device=self.device, dtype=self.dtype
        )
        p_nom = torch.cat([p_xy_nom, z], dim=-1)

        # Optional RL correction: [dx, dy, dyaw] in nominal frame.
        if correction is None:
            delta = torch.zeros_like(p_nom)
        else:
            delta = torch.as_tensor(
                correction, device=self.device, dtype=self.dtype
            )
            if delta.shape != (N, 3):
                raise ValueError('Invalid correction shape')

        if closing_step is not None:
            closing_step = torch.as_tensor(
                closing_step, device=self.device, dtype=torch.bool
            )
            delta = torch.where(
                closing_step[:, None], torch.zeros_like(delta), delta
            )

        p_xy_ref = p_xy_nom + self.rotate_xy(delta[:, :2], yaw_end)
        p_ref = torch.cat([p_xy_ref, z], dim=-1)
        yaw_ref = yaw_end + delta[:, 2]

        return {
            'p_land_nom': p_nom,
            'yaw_land_nom': yaw_end,
            'p_land_ref': p_ref,
            'yaw_land_ref': yaw_ref,
        }

    def update(self, center_xy, yaw, velocity_preview,
               phase, correction=None):
        """Commit a landing pose only at the beginning of a new step."""
        active = phase['mode'] != ContactScheduler.STAND

        # In STAND, invalidate the previous swing target.
        self.valid = self.valid & active
        self.last_step = torch.where(
            active, self.last_step, torch.full_like(self.last_step, -1)
        )
        self.swing = torch.where(
            active, self.swing, torch.full_like(self.swing, -1)
        )

        new_step = (
            active & (phase['local_tick'] == 0)
            & (~self.valid | (phase['step_index'] != self.last_step))
        )

        candidate = self.predict_landing(
            center_xy, yaw, velocity_preview,
            phase['step_ticks'], phase['swing'],
            correction=correction,
            closing_step=phase['closing_step']
        )

        # Keep the target fixed for the complete DSP / SSP.
        for name in ('p_land_nom', 'p_land_ref'):
            setattr(self, name, torch.where(
                new_step[:, None], candidate[name], getattr(self, name)
            ))
        for name in ('yaw_land_nom', 'yaw_land_ref'):
            setattr(self, name, torch.where(
                new_step, candidate[name], getattr(self, name)
            ))

        self.last_step = torch.where(
            new_step, phase['step_index'], self.last_step
        )
        self.swing = torch.where(new_step, phase['swing'], self.swing)
        self.valid = self.valid | new_step

        return self.current()

    def current(self):
        return {
            'valid': self.valid.clone(),
            'swing': self.swing.clone(),
            'p_land_nom': self.p_land_nom.clone(),
            'yaw_land_nom': self.yaw_land_nom.clone(),
            'p_land_ref': self.p_land_ref.clone(),
            'yaw_land_ref': self.yaw_land_ref.clone(),
        }