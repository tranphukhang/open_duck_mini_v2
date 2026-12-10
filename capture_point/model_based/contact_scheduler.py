import math
import torch


class ContactScheduler:
    """Batched integer-tick schedule. Current and future queries only.

    DSP is round(2 * double_support * step_ticks), clamped so both phases
    have at least one tick. The legacy double_support parameter is a fraction
    of the nominal full gait cycle (0.1 means 20% of a single step).
    Future steps hold next_step_ticks until a new timing decision is made.
    """

    def __init__(self, dt=0.02, period_phase=0.4, double_support=0.1,
                 num_envs=1, device="cpu"):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if not math.isfinite(period_phase) or period_phase <= 0:
            raise ValueError("period_phase must be positive and finite")
        if not 0 < double_support < 0.5 or num_envs < 1:
            raise ValueError("Invalid double_support or num_envs")
        self.dt = dt
        self.period_phase = period_phase
        self.double_support = double_support
        self.dsp_ratio = 2.0 * double_support
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.nominal_step_ticks = self._to_ticks(period_phase / 2)
        if self.nominal_step_ticks < 2:
            raise ValueError("A step requires at least two ticks")
        # Legacy nominal DSP value only; never use for adaptive phase queries.
        self.ds_ticks = max(1, min(self.nominal_step_ticks - 1,
                                  round(self.dsp_ratio * self.nominal_step_ticks)))
        self.tick = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.t = torch.zeros(num_envs, dtype=torch.float32, device=device)
        self.step_id = torch.zeros_like(self.tick)
        self.step_start_tick = torch.zeros_like(self.tick)
        self.step_ticks = torch.full_like(self.tick, self.nominal_step_ticks)
        self.next_step_ticks = self.step_ticks.clone()
        self._timing_committed = torch.zeros_like(self.tick, dtype=torch.bool)

    def _to_ticks(self, duration):
        n = round(duration / self.dt)
        if abs(duration / self.dt - n) > 1e-6:
            raise ValueError("Duration must be a multiple of dt")
        return n

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.tick[ids] = 0
        self.t[ids] = 0.0
        self.step_id[ids] = 0
        self.step_start_tick[ids] = 0
        self.step_ticks[ids] = self.nominal_step_ticks
        self.next_step_ticks[ids] = self.nominal_step_ticks
        self._timing_committed[ids] = False

    def _integer_ticks(self, ticks, shape):
        value = torch.as_tensor(ticks, device=self.device)
        if value.dtype not in (torch.int32, torch.int64):
            raise TypeError("ticks must be integer")
        if value.ndim != 0 and value.shape != shape:
            raise ValueError("Expected scalar or one duration per selected env")
        return value.long()

    def set_next_step_ticks(self, ticks, env_ids=None):
        """Legacy manual preview API: does not alter the current step."""
        ids = slice(None) if env_ids is None else env_ids
        value = self._integer_ticks(ticks, self.next_step_ticks[ids].shape)
        if bool((value < 2).any()):
            raise ValueError("Step requires at least two ticks")
        self.next_step_ticks[ids] = value

    def timing_update_allowed(self):
        """True at the start of a step, until its timing is committed."""
        return (self.tick == self.step_start_tick) & ~self._timing_committed

    def commit_step_timing(self, ticks=None, *, mask=None):
        """Method B: commit at t_k of the new step, before nominal foothold.

        ticks is a scalar or (B,) integer tensor. None retains the scheduled
        duration. The current step cannot be changed after its boundary.
        A new explicit timing also becomes the held future prediction.
        Return the rows whose timing was committed.
        """
        allowed = self.timing_update_allowed()
        if mask is not None:
            if mask.shape != self.tick.shape or mask.dtype != torch.bool:
                raise ValueError("mask must be a (B,) boolean tensor")
            allowed = allowed & mask
        if ticks is not None:
            value = self._integer_ticks(ticks, self.step_ticks.shape)
            if bool(((value < 2) & allowed).any()):
                raise ValueError("Step requires at least two ticks")
            self.step_ticks.copy_(torch.where(allowed, value, self.step_ticks))
            self.next_step_ticks.copy_(torch.where(allowed, value, self.next_step_ticks))
        self._timing_committed |= allowed
        return allowed

    def count(self):
        self.tick = self.tick + 1
        end = self.step_start_tick + self.step_ticks
        new_step = self.tick >= end
        self.step_start_tick = torch.where(new_step, end, self.step_start_tick)
        self.step_id = self.step_id + new_step.long()
        self.step_ticks = torch.where(new_step, self.next_step_ticks, self.step_ticks)
        self._timing_committed = torch.where(new_step, False, self._timing_committed)
        self.t = self.tick.float() * self.dt

    def _broadcast(self, value, query):
        if query.ndim < 1 or query.shape[0] != self.num_envs:
            raise ValueError("Query must have environment axis first")
        return value.reshape(self.num_envs, *([1] * (query.ndim - 1)))

    def step_index(self, t):
        q = torch.floor((t + 1e-3 * self.dt) / self.dt).long()
        j = self._broadcast(self.step_id, q)
        end = self._broadcast(self.step_start_tick + self.step_ticks, q)
        nxt = self._broadcast(self.next_step_ticks, q)
        ahead = torch.div((q - end).clamp_min(0), nxt, rounding_mode="floor")
        return j + torch.where(q >= end, 1 + ahead, 0)

    def step_start_time(self, j):
        current = self._broadcast(self.step_id, j)
        start = self._broadcast(self.step_start_tick, j)
        length = self._broadcast(self.step_ticks, j)
        nxt = self._broadcast(self.next_step_ticks, j)
        offset = j - current
        start_tick = torch.where(offset == 0, start, start + length + (offset - 1) * nxt)
        return start_tick.float() * self.dt

    def step_tick_count(self, j):
        current = self._broadcast(self.step_id, j)
        length = self._broadcast(self.step_ticks, j)
        nxt = self._broadcast(self.next_step_ticks, j)
        return torch.where(j == current, length, nxt)

    def dsp_tick_count(self, j):
        n = self.step_tick_count(j)
        ds = torch.round(n.float() * self.dsp_ratio).long().clamp_min(1)
        return torch.minimum(ds, n - 1)

    def ssp_tick_count(self, j):
        return self.step_tick_count(j) - self.dsp_tick_count(j)

    def step_duration(self, j):
        return self.step_tick_count(j).float() * self.dt

    def dsp_duration(self, j):
        return self.dsp_tick_count(j).float() * self.dt

    def ssp_duration(self, j):
        return self.ssp_tick_count(j).float() * self.dt

    def local_time_phase(self, t, j):
        return (t - self.step_start_time(j)).clamp_min(0.0)

    def phase_state(self, j, local_time):
        ss = local_time + 1e-3 * self.dt >= self.dsp_duration(j)
        return ~ss, ss

    def gait_phase(self):
        """Current (B,2) [sin(phi),cos(phi)], normalized by actual step length."""
        rho = (self.tick - self.step_start_tick).float() / self.step_ticks.float()
        phi = math.pi * (torch.remainder(self.step_id, 2).float() + rho)
        return torch.stack((torch.sin(phi), torch.cos(phi)), dim=-1)

    def stance_feet(self, j):
        return torch.remainder(j, 2)

    def contact_state(self, stance, ss_condition):
        swing = 1 - stance
        contact = torch.ones((*stance.shape, 2), dtype=torch.bool, device=stance.device)
        contact.scatter_(-1, swing.unsqueeze(-1), (~ss_condition).unsqueeze(-1))
        return contact

    def new_step_event(self, j_now, last_step):
        return j_now != last_step

    def allow_footstep_adjust(self, t, j_now):
        return self.step_index(t + self.dt) == j_now
