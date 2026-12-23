import torch

from ..config import BaselineConfig
from ..reference_frame import FrameTransform
from .contact_scheduler import ContactScheduler


class ZMPGenerator:
    # States copied when generating a prediction without modifying the planner.
    STATE_NAMES = (
        'p_zmp', 'last_stance_anchor', 'dsp_start',
        'stop_start', 'stop_tick', 'was_active', 'last_step'
    )

    def __init__(self, cfg: BaselineConfig, num_envs: int = 1):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        self.p_zmp = torch.zeros(
            (num_envs, 2), device=self.device, dtype=self.dtype
        )
        self.last_stance_anchor = torch.zeros_like(self.p_zmp)
        self.dsp_start = torch.zeros_like(self.p_zmp)
        self.stop_start = torch.zeros_like(self.p_zmp)

        self.stop_tick = torch.full(
            (num_envs,), cfg.zmp_stop_blend_ticks,
            device=self.device, dtype=torch.long
        )
        self.was_active = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )
        self.last_step = torch.full(
            (num_envs,), -1, device=self.device, dtype=torch.long
        )

        # Foot order: left = 0, right = 1.
        self.delta = torch.tensor(
            [cfg.zmp_lateral_offset, -cfg.zmp_lateral_offset],
            device=self.device, dtype=self.dtype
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

        self.p_zmp[ids] = 0.0
        self.last_stance_anchor[ids] = 0.0
        self.dsp_start[ids] = 0.0
        self.stop_start[ids] = 0.0
        self.stop_tick[ids] = self.cfg.zmp_stop_blend_ticks
        self.was_active[ids] = False
        self.last_step[ids] = -1

    def rebase(self, change: FrameTransform, env_ids=None):
        """Express all stored ZMP points in the new planning frame."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # All four states represent positions, not displacement vectors.
        for name in ('p_zmp', 'last_stance_anchor',
                     'dsp_start', 'stop_start'):
            values = getattr(self, name)
            values[ids] = change.points_to_new(values[ids])

        # Timing, phase flags and foot-local delta remain unchanged.

    def foot_anchors(self, feet_pos, feet_yaw):
        """Calculate the ZMP anchor of each foot in the planning frame.

        feet_pos: [N, 2, 3]
        feet_yaw: [N, 2]
        returns:  [N, 2, 2]
        """
        p = torch.as_tensor(
            feet_pos, device=self.device, dtype=self.dtype
        )
        yaw = torch.as_tensor(
            feet_yaw, device=self.device, dtype=self.dtype
        )

        if p.shape != (self.num_envs, 2, 3):
            raise ValueError('Invalid feet_pos shape')
        if yaw.shape != (self.num_envs, 2):
            raise ValueError('Invalid feet_yaw shape')

        # Rotate the local offset [0, delta_j] by foot yaw.
        dx = -self.delta * torch.sin(yaw)
        dy =  self.delta * torch.cos(yaw)
        offset = torch.stack([dx, dy], dim=-1)

        return p[:, :, :2] + offset

    def update(self, phase, feet_pos, feet_yaw):
        """Update the reference ZMP once per control tick."""
        anchors = self.foot_anchors(feet_pos, feet_yaw)
        midpoint = anchors.mean(dim=1)

        active = phase['mode'] != ContactScheduler.STAND
        new_step = active & (
            ~self.was_active | (phase['step_index'] != self.last_step)
        )

        # ZMP anchor of the current stance foot.
        ids = torch.arange(self.num_envs, device=self.device)
        stance = phase['stance'].clamp(0, 1)
        stance_anchor = anchors[ids, stance]

        # First DSP starts directly at the upcoming stance foot.
        # Subsequent DSP interpolates from the previous stance foot.
        first_step = ~self.was_active | (phase['step_index'] == 0)
        next_dsp_start = torch.where(
            first_step[:, None],
            stance_anchor,
            self.last_stance_anchor
        )
        self.dsp_start = torch.where(
            new_step[:, None], next_dsp_start, self.dsp_start
        )

        # DSP interpolation; alpha becomes 1 throughout SSP.
        dsp_ticks = self.cfg.default_dsp_ticks
        s = (phase['local_tick'].to(self.dtype) / dsp_ticks).clamp(0.0, 1.0)
        alpha = self.smooth(s)
        walking_zmp = self.dsp_start + alpha[:, None] * (
            stance_anchor - self.dsp_start
        )

        # After the closing step, move ZMP toward the feet midpoint.
        just_stopped = ~active & self.was_active
        self.stop_start = torch.where(
            just_stopped[:, None], self.p_zmp, self.stop_start
        )

        blend_ticks = self.cfg.zmp_stop_blend_ticks
        self.stop_tick = torch.where(
            just_stopped,
            torch.zeros_like(self.stop_tick),
            (self.stop_tick + 1).clamp(max=blend_ticks)
        )

        beta = self.smooth(self.stop_tick.to(self.dtype) / blend_ticks)
        standing_zmp = self.stop_start + beta[:, None] * (
            midpoint - self.stop_start
        )

        # Select walking or standing reference.
        self.p_zmp = torch.where(
            active[:, None], walking_zmp, standing_zmp
        )
        self.last_stance_anchor = torch.where(
            active[:, None], stance_anchor, self.last_stance_anchor
        )
        self.last_step = torch.where(
            active, phase['step_index'], torch.full_like(self.last_step, -1)
        )
        self.was_active = active.clone()

        return self.current()

    def current(self):
        """Current reference ZMP [N, 2]."""
        return self.p_zmp.clone()

    def preview(self, phase_preview, feet_pos_preview, feet_yaw_preview):
        """Predict reference ZMP from k to k+H without modifying state.

        Call update() for tick k before calling preview().
        phase_preview:    scheduler preview, each field [N, H+1, ...]
        feet_pos_preview: [N, H+1, 2, 3]
        feet_yaw_preview: [N, H+1, 2]
        returns:          [N, H+1, 2]
        """
        p = torch.as_tensor(
            feet_pos_preview, device=self.device, dtype=self.dtype
        )
        yaw = torch.as_tensor(
            feet_yaw_preview, device=self.device, dtype=self.dtype
        )
        N, K = phase_preview['mode'].shape
        if N != self.num_envs or K < 1:
            raise ValueError('Invalid contact preview shape')
        if p.shape != (N, K, 2, 3):
            raise ValueError('Invalid feet position preview shape')
        if yaw.shape != (N, K, 2):
            raise ValueError('Invalid feet yaw preview shape')

        # Simulate the future on a copy of the current generator.
        sim = ZMPGenerator(self.cfg, self.num_envs)
        for name in self.STATE_NAMES:
            setattr(sim, name, getattr(self, name).clone())

        frames = [self.current()]
        for h in range(1, K):
            phase = {
                name: value[:, h]
                for name, value in phase_preview.items()
            }
            frames.append(sim.update(phase, p[:, h], yaw[:, h]))

        return torch.stack(frames, dim=1)