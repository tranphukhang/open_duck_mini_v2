import torch


class ZMPGenerator:
    def __init__(self, zmp_offset_x=0.005, zmp_offset_y_out=0.007, horizon=80):
        self.zmp_offset_x = zmp_offset_x
        self.zmp_offset_y_out = zmp_offset_y_out
        self.horizon = horizon

    # Hàm nội suy trơn ZMP trong DSP.
    @staticmethod
    def smoothstep(s):
        s = s.clamp(0.0, 1.0)
        return 3.0 * s**2 - 2.0 * s**3

    def zmp_point(self, foot, side):
        sign = torch.where(side == 0, 1.0, -1.0)
        zmp = foot[..., :2] + torch.stack([torch.full_like(sign, self.zmp_offset_x), sign * self.zmp_offset_y_out], dim=-1)
        return zmp

    def zmp_walk(self, footsteps, j_base, j_future, local_future, ds_duration):
        b = torch.arange(footsteps.shape[0], device=footsteps.device)[:, None]
        i = (j_future - j_base[:, None]).clamp(0, footsteps.shape[1] - 3)
        stance = torch.remainder(j_future, 2)
        zmp_stance = self.zmp_point(footsteps[b, i + 1], stance)
        zmp_old = self.zmp_point(footsteps[b, i], 1 - stance)
        s = self.smoothstep(local_future / ds_duration)

        # Giữ nguyên quy luật cũ: DSP đầu tiên đặt ZMP tại chân stance.
        # Các DSP sau nội suy giữa hai chân.
        s = torch.where(j_future > 0, s, torch.ones_like(s))
        zmp_ds = ((1.0 - s[..., None]) * zmp_old + s[..., None] * zmp_stance)
        zmp_walk = torch.where((local_future < ds_duration)[..., None], zmp_ds, zmp_stance)
        return zmp_walk

    def generate(self, footsteps, j_base, scheduler):
        t = scheduler.t
        k = torch.arange(1, self.horizon + 1, device=t.device, dtype=t.dtype)
        t_future = t[:, None] + scheduler.dt * k[None, :]
        j_future = scheduler.step_index(t_future)
        local_future = scheduler.local_time_phase(t_future, j_future)
        ds_duration = scheduler.double_support * scheduler.period_phase
        return self.zmp_walk(footsteps, j_base, j_future, local_future, ds_duration)
