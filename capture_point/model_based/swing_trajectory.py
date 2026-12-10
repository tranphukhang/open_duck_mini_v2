import torch


class SwingTrajectoryGenerator:

    def __init__(
        self,
        period_phase=0.4,
        double_support=0.1,
        swing_height=0.02,
    ):

        self.period_phase = period_phase
        self.double_support = double_support
        self.swing_height = swing_height

        # Legacy nominal durations.
        # Used only without a scheduler.
        self.step_duration = period_phase / 2.0

        self.ds_duration = (
            double_support * period_phase
        )

        self.swing_duration = (
            self.step_duration
            - self.ds_duration
        )

    # ==========================================================
    # 1. HORIZONTAL SWING INTERPOLATION
    # ==========================================================

    @staticmethod
    def smoothstep(s):

        s = s.clamp(0.0, 1.0)

        return 3.0 * s**2 - 2.0 * s**3

    # ==========================================================
    # 2. STEP-SPECIFIC PHASE DURATIONS
    # ==========================================================

    def phase_durations(
        self,
        j,
        scheduler=None,
    ):
        """Return (DSP, SSP) durations in seconds
        for step j.
        """

        if scheduler is None:

            return (
                self.ds_duration,
                self.swing_duration,
            )

        ds = (
            scheduler.ds_ticks
            * scheduler.dt
        )

        ss = (
            scheduler.step_duration(j)
            - ds
        )

        return ds, ss

    # ==========================================================
    # 3. SWING HEIGHT ADAPTATION WINDOW
    # ==========================================================

    def height_update_allowed(
        self,
        j,
        local_time,
        ss_condition,
        *,
        scheduler,
    ):
        """Allow height changes only before the SSP apex."""

        ds, ss = self.phase_durations(
            j,
            scheduler,
        )

        apex_time = ds + 0.5 * ss

        eps = 1e-3 * scheduler.dt

        return (
            ss_condition
            & (local_time + eps < apex_time)
        )

    # ==========================================================
    # 4. SWING FOOT POSITION
    # ==========================================================

    def compute_swing_position(
        self,
        start,
        end,
        local_next,
        *,
        swing_height=None,
        ds_duration=None,
        swing_duration=None,
    ):

        if (
            (ds_duration is None)
            != (swing_duration is None)
        ):

            raise ValueError(
                "Provide DSP and SSP durations together"
            )

        if ds_duration is None:

            ds_duration = self.ds_duration

            swing_duration = self.swing_duration

        # Durations may be scalars or
        # per-environment tensors (B,).
        s = (
            (local_next - ds_duration)
            / swing_duration
        ).clamp(0.0, 1.0)

        # Horizontal swing trajectory.
        sigma = self.smoothstep(s)

        sw_pos = (
            start
            + (end - start) * sigma[:, None]
        )

        # Vertical swing trajectory.
        h = (
            self.swing_height
            if swing_height is None
            else torch.as_tensor(
                swing_height,
                device=start.device,
                dtype=start.dtype,
            )
        )

        if (
            isinstance(h, torch.Tensor)
            and h.shape not in (
                (),
                (start.shape[0],),
            )
        ):

            raise ValueError(
                "swing_height must be scalar or (B,)"
            )

        # Keep the original flat-ground vertical trajectory.
        sw_pos[:, 2] = (
            start[:, 2]
            + h * 64.0
            * s**3
            * (1.0 - s)**3
        )

        return sw_pos

    # ==========================================================
    # 5. GENERATE TWO-FOOT REFERENCES
    # ==========================================================

    def generate(
        self,
        footsteps,
        j_base,
        j_next,
        local_next,
        contact_next,
        *,
        swing_height=None,
        scheduler=None,
    ):

        b = torch.arange(
            footsteps.shape[0],
            device=footsteps.device,
        )

        i = (
            j_next - j_base
        ).clamp(
            0,
            footsteps.shape[1] - 3,
        )

        stance = torch.remainder(
            j_next,
            2,
        )

        swing = 1 - stance

        start = footsteps[b, i]

        stance_pos = footsteps[b, i + 1]

        end = footsteps[b, i + 2]

        # Obtain the actual durations of the step.
        ds, ss = self.phase_durations(
            j_next,
            scheduler,
        )

        sw_pos = self.compute_swing_position(
            start,
            end,
            local_next,
            swing_height=swing_height,
            ds_duration=ds,
            swing_duration=ss,
        )

        # During DSP, hold the swing foot
        # at its starting position.
        swinging = ~contact_next[b, swing]

        sw_pos = torch.where(
            swinging[:, None],
            sw_pos,
            start,
        )

        feet_target = torch.zeros_like(
            footsteps[:, :2, :]
        )

        feet_target[b, stance] = stance_pos

        feet_target[b, swing] = sw_pos

        return feet_target, contact_next