import math
import torch


class ContactScheduler:
    """Batched tick-based scheduler.

    Queries refer to the current step or future steps only.
    DSP duration is fixed. A requested duration takes effect at the
    next step boundary and is held for subsequent steps until changed.
    """

    def __init__(
        self,
        dt=0.02,
        period_phase=0.4,
        double_support=0.1,
        num_envs=1,
        device="cpu",
    ):

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")

        if not math.isfinite(period_phase) or period_phase <= 0:
            raise ValueError("period_phase must be positive and finite")

        if not 0 < double_support < 0.5 or num_envs < 1:
            raise ValueError("Invalid double_support or num_envs")

        self.dt = dt

        # Nominal gait period.
        self.period_phase = period_phase
        self.double_support = double_support

        self.num_envs = num_envs
        self.device = torch.device(device)

        self.nominal_step_ticks = self._to_ticks(
            period_phase / 2
        )

        self.ds_ticks = self._to_ticks(
            double_support * period_phase
        )

        if not 0 < self.ds_ticks < self.nominal_step_ticks:
            raise ValueError(
                "A step must contain both DSP and SSP"
            )

        # Global time.
        self.tick = torch.zeros(
            num_envs,
            dtype=torch.long,
            device=device,
        )

        self.t = torch.zeros(
            num_envs,
            dtype=torch.float32,
            device=device,
        )

        # Current step information.
        self.step_id = torch.zeros_like(self.tick)

        self.step_start_tick = torch.zeros_like(
            self.tick
        )

        self.step_ticks = torch.full_like(
            self.tick,
            self.nominal_step_ticks,
        )

        # Requested duration for future steps.
        self.next_step_ticks = self.step_ticks.clone()

    # ==========================================================
    # 1. TIME CONVERSION
    # ==========================================================

    def _to_ticks(self, duration):

        n = round(duration / self.dt)

        if abs(duration / self.dt - n) > 1e-6:
            raise ValueError(
                "Duration must be a multiple of dt"
            )

        return n

    # ==========================================================
    # 2. RESET
    # ==========================================================

    def reset(self, env_ids=None):

        ids = slice(None) if env_ids is None else env_ids

        self.tick[ids] = 0
        self.t[ids] = 0.0

        self.step_id[ids] = 0
        self.step_start_tick[ids] = 0

        self.step_ticks[ids] = self.nominal_step_ticks

        self.next_step_ticks[ids] = self.nominal_step_ticks

    # ==========================================================
    # 3. STEP TIMING ADAPTATION
    # ==========================================================

    def set_next_step_ticks(
        self,
        ticks,
        env_ids=None,
    ):
        """Manual/test API.

        Does not modify the step in progress.
        """

        ids = slice(None) if env_ids is None else env_ids

        value = torch.as_tensor(
            ticks,
            device=self.device,
        )

        if value.dtype not in (torch.int32, torch.int64):
            raise TypeError("ticks must be integer")

        if (
            value.ndim != 0
            and value.shape != self.next_step_ticks[ids].shape
        ):
            raise ValueError(
                "Expected scalar or one duration per selected env"
            )

        if bool((value <= self.ds_ticks).any()):
            raise ValueError(
                "Step duration must exceed DSP duration"
            )

        self.next_step_ticks[ids] = value

    # ==========================================================
    # 4. ADVANCE GLOBAL TIME AND STEP STATE
    # ==========================================================

    def count(self):

        self.tick = self.tick + 1

        # End tick of the current step.
        end = self.step_start_tick + self.step_ticks

        # Detect step transition independently per environment.
        new_step = self.tick >= end

        self.step_start_tick = torch.where(
            new_step,
            end,
            self.step_start_tick,
        )

        self.step_id = (
            self.step_id + new_step.long()
        )

        # Apply requested duration at the step boundary.
        self.step_ticks = torch.where(
            new_step,
            self.next_step_ticks,
            self.step_ticks,
        )

        self.t = self.tick.float() * self.dt

    # ==========================================================
    # 5. BATCHED TIME QUERIES
    # ==========================================================

    def _broadcast(self, value, query):

        # Query shape: (B,), (B, N), etc.
        # The first dimension is the environment axis.
        if (
            query.ndim < 1
            or query.shape[0] != self.num_envs
        ):
            raise ValueError(
                "Query must have environment axis first"
            )

        return value.reshape(
            self.num_envs,
            *([1] * (query.ndim - 1)),
        )

    # ==========================================================
    # 6. STEP INDEX
    # ==========================================================

    def step_index(self, t):

        eps = 1e-3 * self.dt

        q = torch.floor(
            (t + eps) / self.dt
        ).long()

        j = self._broadcast(
            self.step_id,
            q,
        )

        end = self._broadcast(
            self.step_start_tick + self.step_ticks,
            q,
        )

        nxt = self._broadcast(
            self.next_step_ticks,
            q,
        )

        # Assume future steps retain the requested duration
        # until another request is received.
        ahead = torch.div(
            (q - end).clamp_min(0),
            nxt,
            rounding_mode="floor",
        )

        return j + torch.where(
            q >= end,
            1 + ahead,
            0,
        )

    # ==========================================================
    # 7. STEP START TIME AND DURATION PREVIEW
    # ==========================================================

    def step_start_time(self, j):

        current = self._broadcast(
            self.step_id,
            j,
        )

        start = self._broadcast(
            self.step_start_tick,
            j,
        )

        length = self._broadcast(
            self.step_ticks,
            j,
        )

        nxt = self._broadcast(
            self.next_step_ticks,
            j,
        )

        offset = j - current

        start_tick = torch.where(
            offset == 0,
            start,
            start + length + (offset - 1) * nxt,
        )

        return start_tick.float() * self.dt

    def step_duration(self, j):

        current = self._broadcast(
            self.step_id,
            j,
        )

        length = self._broadcast(
            self.step_ticks,
            j,
        )

        nxt = self._broadcast(
            self.next_step_ticks,
            j,
        )

        return torch.where(
            j == current,
            length,
            nxt,
        ).float() * self.dt

    # ==========================================================
    # 8. LOCAL STEP TIME
    # ==========================================================

    def local_time_phase(self, t, j):

        return (
            t - self.step_start_time(j)
        ).clamp_min(0.0)

    # ==========================================================
    # 9. CONTACT PHASE
    # ==========================================================

    def phase_state(self, j, local_time):

        ds = self.ds_ticks * self.dt

        eps = 1e-3 * self.dt

        ss_condition = local_time + eps >= ds

        ds_condition = ~ss_condition

        return ds_condition, ss_condition

    # ==========================================================
    # 10. STANCE AND SWING LEGS
    # ==========================================================

    def stance_feet(self, j):

        # Even steps: left stance.
        # Odd steps: right stance.
        return torch.remainder(j, 2)

    def contact_state(self, stance, ss_condition):

        swing = 1 - stance

        contact = torch.ones(
            (*stance.shape, 2),
            dtype=torch.bool,
            device=stance.device,
        )

        contact.scatter_(
            -1,
            swing.unsqueeze(-1),
            (~ss_condition).unsqueeze(-1),
        )

        return contact

    # ==========================================================
    # 11. STEP TRANSITION EVENT
    # ==========================================================

    def new_step_event(self, j_now, last_step):

        return j_now != last_step

    # ==========================================================
    # 12. CAPTURE POINT ADJUSTMENT WINDOW
    # ==========================================================

    def allow_footstep_adjust(self, t, j_now):

        # Disable landing adjustment at the final tick
        # before the next step.
        j_next = self.step_index(
            t + self.dt
        )

        return j_next == j_now