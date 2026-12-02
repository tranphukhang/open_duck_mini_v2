import torch


class FootstepPlanner:
    def __init__(self, num_envs=1, period_phase=0.4, num_footsteps=14, device="cpu"):
        self.period_phase = period_phase
        self.num_footsteps = num_footsteps
        self.feet0 = torch.zeros(num_envs, 2, 3, dtype=torch.float32, device=device)
        self.feet_offset0 = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
        self.feet_start = torch.zeros(num_envs, 2, 3, dtype=torch.float32, device=device)
        self.nominal_landing = torch.zeros(num_envs, 3, dtype=torch.float32, device=device)
        self.updated_landing = torch.zeros(num_envs, 3, dtype=torch.float32, device=device)

    def reset(self, env_ids, feet_pos):
        self.feet0[env_ids] = feet_pos
        self.feet_offset0[env_ids] = feet_pos[:, 1, 1:3] - feet_pos[:, 0, 1:3]
        self.feet_start[env_ids] = feet_pos
        # Bước đầu: chân trái stance, chân phải swing.
        self.nominal_landing[env_ids] = feet_pos[:, 1, :]
        self.updated_landing[env_ids] = feet_pos[:, 1, :]

    def step_offset(self, swing, cmd):
        half_period_phase = self.period_phase / 2.0
        sign = torch.where(swing == 1, 1.0, -1.0)
        offset = torch.zeros(cmd.shape[0], 3, dtype=cmd.dtype, device=cmd.device)
        offset[:, 0] = cmd[:, 0] * half_period_phase
        offset[:, 1] = sign * self.feet_offset0[:, 0] + cmd[:, 1] * half_period_phase
        offset[:, 2] = sign * self.feet_offset0[:, 1]
        return offset

    def update_new_step(self, j_now, new_step, stance, cmd):
        swing = 1 - stance
        first = new_step & (j_now == 0)
        later = new_step & (j_now > 0)
        fs = self.feet_start.clone()
        b = torch.arange(fs.shape[0], device=fs.device)
        # Sau bước đầu, chân swing trước đó trở thành chân stance.
        fs[b, stance] = torch.where(later[:, None], self.updated_landing, fs[b, stance])
        fs = torch.where(first[:, None, None], self.feet0, fs)
        land = fs[b, stance] + self.step_offset(swing, cmd)
        self.feet_start = torch.where(new_step[:, None, None], fs, self.feet_start)
        self.nominal_landing = torch.where(new_step[:, None], land, self.nominal_landing)
        self.updated_landing = torch.where(new_step[:, None], land, self.updated_landing)

    # Reanchor theo X: giữ nguyên thuật toán cũ.
    def reanchor_x(self, j_now, new_step, stance, com_relative_to_feet, fk_valid, com_state):
        swing = 1 - stance
        b = torch.arange(self.feet_start.shape[0], device=self.feet_start.device)
        landed_x = self.feet_start[b, swing, 0] + com_relative_to_feet[b, swing, 0] - com_relative_to_feet[b, stance, 0]
        condition = new_step & (j_now > 0) & fk_valid
        delta_x = torch.where(condition, landed_x - self.feet_start[b, stance, 0], torch.zeros_like(landed_x))
        self.feet_start[:, :, 0] += delta_x[:, None]
        self.nominal_landing[:, 0] += delta_x
        self.updated_landing[:, 0] += delta_x
        com_state[:, 0, 0] += delta_x
        return delta_x

    def set_landing(self, corrected_landing, allow_adjust):
        self.updated_landing = torch.where(allow_adjust[:, None], corrected_landing, self.updated_landing)

    def footstep_sequence(self, j_now, cmd):
        num_footsteps = self.num_footsteps
        j_base = j_now
        stance = torch.remainder(j_base, 2)
        swing = 1 - stance
        b = torch.arange(self.feet_start.shape[0], device=self.feet_start.device)
        p_minus_1 = self.feet_start[b, swing]
        p0 = self.feet_start[b, stance]
        p1 = self.updated_landing
        offset = torch.stack([self.step_offset(stance, cmd), self.step_offset(swing, cmd)], dim=1)
        alternate = torch.arange(num_footsteps - 3, device=self.feet_start.device) % 2
        later = p1[:, None, :] + torch.cumsum(offset[:, alternate, :], dim=1)
        footsteps = torch.cat([p_minus_1[:, None, :], p0[:, None, :], p1[:, None, :], later], dim=1)
        return footsteps, j_base
