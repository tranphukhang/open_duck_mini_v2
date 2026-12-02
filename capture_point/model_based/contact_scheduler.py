import torch


class ContactScheduler:
    def __init__(self, dt=0.02, period_phase=0.4, double_support=0.1, num_envs=1, device="cpu"):
        self.dt = dt
        self.tick = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.t = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.period_phase = period_phase
        self.double_support = double_support

    def reset(self, env_ids=None):
        if env_ids is None:
            self.tick.zero_()
            self.t.zero_()
        else:
            self.tick[env_ids] = 0
            self.t[env_ids] = 0.0

    def count(self):
        self.tick = self.tick + 1
        self.t = self.tick.float() * self.dt

    # Bắt đầu trực tiếp tại bước j = 0.
    def step_index(self, t):
        half_period_phase = self.period_phase / 2.0
        eps = 1e-3 * self.dt
        return torch.floor((t + eps) / half_period_phase).long()

    def local_time_phase(self, t, j):
        half_period_phase = self.period_phase / 2.0
        return (t - j * half_period_phase).clamp(min=0.0)

    # Chỉ còn hai pha DSP và SSP.
    def phase_state(self, j, local_time):
        ds = self.double_support * self.period_phase
        eps = 1e-3 * self.dt
        ss_condition = local_time + eps >= ds
        ds_condition = ~ss_condition
        return ds_condition, ss_condition

    def stance_feet(self, j):
        # j chẵn: chân trái; j lẻ: chân phải.
        return torch.remainder(j, 2)

    def contact_state(self, stance, ss_condition):
        swing = 1 - stance
        contact_condition = torch.ones(stance.shape[0], 2, dtype=torch.bool, device=stance.device)
        b = torch.arange(stance.shape[0], device=stance.device)
        contact_condition[b, swing] = ~ss_condition
        return contact_condition

    def new_step_event(self, j_now, last_step):
        return j_now != last_step

    # Khóa hiệu chỉnh vị trí đặt chân ở tick cuối trước khi chuyển bước.
    def allow_footstep_adjust(self, t, j_now):
        j_next = self.step_index(t + self.dt)
        return j_next == j_now
