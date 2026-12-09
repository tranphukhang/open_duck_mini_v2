import torch


class SwingTrajectoryGenerator:
    def __init__(self, period_phase=0.4, double_support=0.1, swing_height=0.02):
        self.period_phase = period_phase
        self.double_support = double_support
        self.swing_height = swing_height
        self.step_duration = self.period_phase / 2.0
        self.ds_duration = self.double_support * self.period_phase
        self.swing_duration = self.step_duration - self.ds_duration

    @staticmethod
    def smoothstep(s):
        s = s.clamp(0.0, 1.0)
        return 3.0 * s**2 - 2.0 * s**3

    def compute_swing_position(self, start, end, local_next, *, swing_height=None):
        s = ((local_next - self.ds_duration) / self.swing_duration).clamp(0.0, 1.0)
        sigma = self.smoothstep(s)
        sw_pos = start + (end - start) * sigma[:, None]
        # The controller updates swing height during the first half of SSP.
        # Keep the original sixth-order vertical trajectory and its boundary conditions.
        h = self.swing_height if swing_height is None else torch.as_tensor(
            swing_height, device=start.device, dtype=start.dtype,
        )
        if isinstance(h, torch.Tensor) and h.shape not in ((), (start.shape[0],)):
            raise ValueError("swing_height must be scalar or (B,)")
        sw_pos[:, 2] = start[:, 2] + h * 64.0 * s**3 * (1.0 - s)**3
        return sw_pos

    def generate(self, footsteps, j_base, j_next, local_next, contact_next, *, swing_height=None):
        b = torch.arange(footsteps.shape[0], device=footsteps.device)
        i = (j_next - j_base).clamp(0, footsteps.shape[1] - 3)
        stance = torch.remainder(j_next, 2)
        swing = 1 - stance
        start = footsteps[b, i]
        stance_pos = footsteps[b, i + 1]
        end = footsteps[b, i + 2]
        sw_pos = self.compute_swing_position(start, end, local_next, swing_height=swing_height)
        # During DSP, hold the swing foot at its initial position.
        swinging = ~contact_next[b, swing]
        sw_pos = torch.where(swinging[:, None], sw_pos, start)
        feet_target = torch.zeros_like(footsteps[:, :2, :])
        feet_target[b, stance] = stance_pos
        feet_target[b, swing] = sw_pos
        return feet_target, contact_next
