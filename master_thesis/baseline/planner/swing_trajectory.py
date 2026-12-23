import torch

from ..config import BaselineConfig
from ..reference_frame import FrameTransform
from .contact_scheduler import ContactScheduler


class SwingTrajectory:
    def __init__(self, cfg: BaselineConfig, home_feet,
                 num_envs: int = 1, home_yaw=None):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        home = torch.as_tensor(
            home_feet, device=self.device, dtype=self.dtype
        )
        if home.shape == (2, 3):
            home = home.unsqueeze(0).expand(num_envs, -1, -1)
        if home.shape != (num_envs, 2, 3):
            raise ValueError('Invalid home_feet shape')

        if home_yaw is None:
            yaw = torch.zeros(
                (num_envs, 2), device=self.device, dtype=self.dtype
            )
        else:
            yaw = torch.as_tensor(
                home_yaw, device=self.device, dtype=self.dtype
            )
            if yaw.shape == (2,):
                yaw = yaw.unsqueeze(0).expand(num_envs, -1)
            if yaw.shape != (num_envs, 2):
                raise ValueError('Invalid home_yaw shape')

        self.home_feet = home.clone()
        self.home_yaw = yaw.clone()

        # Last committed configurations of the two feet.
        self.feet_pos = home.clone()
        self.feet_yaw = yaw.clone()

        # Latched swing start and landing configurations.
        self.start_pos = torch.zeros_like(home[:, 0])
        self.land_pos = torch.zeros_like(self.start_pos)
        self.start_yaw = torch.zeros_like(yaw[:, 0])
        self.land_yaw = torch.zeros_like(self.start_yaw)
        self.height = torch.zeros_like(self.start_yaw)

        self.swing = torch.full(
            (num_envs,), -1, device=self.device, dtype=torch.long
        )
        self.last_step = torch.full_like(self.swing, -1)
        self.valid = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )

    @staticmethod
    def smooth(s):
        return 3.0 * s.square() - 2.0 * s.pow(3)

    def reset(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.feet_pos[ids] = self.home_feet[ids]
        self.feet_yaw[ids] = self.home_yaw[ids]
        self.start_pos[ids] = 0.0
        self.land_pos[ids] = 0.0
        self.start_yaw[ids] = 0.0
        self.land_yaw[ids] = 0.0
        self.height[ids] = 0.0
        self.swing[ids] = -1
        self.last_step[ids] = -1
        self.valid[ids] = False

    def rebase(self, change: FrameTransform, env_ids=None):
        """Express committed feet and swing endpoints in the new frame."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # Both feet always have a committed position and heading.
        self.feet_pos[ids] = change.points_to_new(self.feet_pos[ids])
        self.feet_yaw[ids] = change.yaw_to_new(self.feet_yaw[ids])

        # A latched swing has two valid endpoints.
        valid = self.valid[ids]

        for name in ('start_pos', 'land_pos'):
            values = getattr(self, name)
            old = values[ids]
            values[ids] = torch.where(
                valid[:, None], change.points_to_new(old), old
            )

        for name in ('start_yaw', 'land_yaw'):
            values = getattr(self, name)
            old = values[ids]
            values[ids] = torch.where(
                valid, change.yaw_to_new(old), old
            )

        # Height, timing and swing identity are unchanged.
        # home_feet and home_yaw remain original reset templates.

    def update(self, phase, landing, height_correction=None):
        """Commit the completed landing and latch the next swing."""
        active = phase['mode'] != ContactScheduler.STAND
        new_step = (
            active & (phase['local_tick'] == 0)
            & (~self.valid | (phase['step_index'] != self.last_step))
        )

        # Commit the previous touchdown at the step boundary.
        completed = self.valid & phase['step_finished'] & (
            new_step | ~active
        )
        foot_ids = torch.arange(2, device=self.device)
        commit = completed[:, None] & (
            foot_ids[None, :] == self.swing[:, None]
        )

        self.feet_pos = torch.where(
            commit[:, :, None], self.land_pos[:, None, :], self.feet_pos
        )
        self.feet_yaw = torch.where(
            commit, self.land_yaw[:, None], self.feet_yaw
        )

        # The new landing plan must match the scheduled swing foot.
        if torch.any(new_step & (
            ~landing['valid'] | (landing['swing'] != phase['swing'])
        )):
            raise ValueError('Landing and contact schedule mismatch')

        ids = torch.arange(self.num_envs, device=self.device)
        swing = phase['swing'].clamp(0, 1)
        start_pos = self.feet_pos[ids, swing]
        start_yaw = self.feet_yaw[ids, swing]

        nominal_height = torch.where(
            phase['step_index'] == 0,
            torch.full_like(self.height, self.cfg.first_swing_height),
            torch.full_like(self.height, self.cfg.swing_height)
        )

        if height_correction is None:
            delta_h = torch.zeros_like(self.height)
        else:
            delta_h = torch.as_tensor(
                height_correction, device=self.device, dtype=self.dtype
            )
            if delta_h.shape != (self.num_envs,):
                raise ValueError('Invalid height correction shape')

        # Closing step uses the nominal clearance.
        delta_h = torch.where(
            phase['closing_step'], torch.zeros_like(delta_h), delta_h
        )
        next_height = (nominal_height + delta_h).clamp(min=0.0)

        # Latch once at the beginning of the step.
        self.start_pos = torch.where(
            new_step[:, None], start_pos, self.start_pos
        )
        self.land_pos = torch.where(
            new_step[:, None], landing['p_land_ref'], self.land_pos
        )
        self.start_yaw = torch.where(new_step, start_yaw, self.start_yaw)
        self.land_yaw = torch.where(
            new_step, landing['yaw_land_ref'], self.land_yaw
        )
        self.height = torch.where(new_step, next_height, self.height)
        self.swing = torch.where(new_step, phase['swing'], self.swing)
        self.last_step = torch.where(
            new_step, phase['step_index'], self.last_step
        )
        self.valid = (self.valid | new_step) & active

        self.swing = torch.where(
            active, self.swing, torch.full_like(self.swing, -1)
        )
        self.last_step = torch.where(
            active, self.last_step, torch.full_like(self.last_step, -1)
        )

        return self.sample(phase, offset_ticks=0)

    def sample(self, phase, offset_ticks: int = 0):
        """Sample both feet at tick k or k+1."""
        if offset_ticks not in (0, 1):
            raise ValueError('offset_ticks must be 0 or 1')

        dsp_ticks = self.cfg.default_dsp_ticks
        ssp_ticks = phase['step_ticks'] - dsp_ticks

        tick = phase['local_tick'] + offset_ticks
        s = ((tick - dsp_ticks).to(self.dtype) /
             ssp_ticks.to(self.dtype)).clamp(0.0, 1.0)

        sigma = self.smooth(s)

        # Horizontal position and heading interpolation.
        p = self.start_pos + sigma[:, None] * (
            self.land_pos - self.start_pos
        )
        yaw = self.start_yaw + sigma * (
            self.land_yaw - self.start_yaw
        )

        # Vertical motion: two cubic segments.
        z_start = self.start_pos[:, 2]
        z_end = self.land_pos[:, 2]
        z_peak = torch.maximum(z_start, z_end) + self.height

        up = self.smooth((2.0 * s).clamp(0.0, 1.0))
        down = self.smooth((2.0 * s - 1.0).clamp(0.0, 1.0))

        z_up = z_start + up * (z_peak - z_start)
        z_down = z_peak + down * (z_end - z_peak)
        p[:, 2] = torch.where(s <= 0.5, z_up, z_down)

        active_swing = self.valid & (
            phase['mode'] != ContactScheduler.STAND
        )
        foot_ids = torch.arange(2, device=self.device)
        swing_mask = active_swing[:, None] & (
            foot_ids[None, :] == self.swing[:, None]
        )

        feet_pos = torch.where(
            swing_mask[:, :, None], p[:, None, :], self.feet_pos
        )
        feet_yaw = torch.where(
            swing_mask, yaw[:, None], self.feet_yaw
        )

        return {
            'feet_pos': feet_pos,
            'feet_yaw': feet_yaw,
            'swing_height': torch.where(
                active_swing, self.height, torch.zeros_like(self.height)
            ),
        }