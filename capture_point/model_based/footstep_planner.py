import torch


class FootstepPlanner:

    def __init__(
        self,
        num_envs=1,
        period_phase=0.4,
        num_footsteps=14,
        device="cpu",
    ):

        if num_footsteps < 4:
            raise ValueError("num_footsteps must be >= 4")

        self.period_phase = period_phase
        self.num_footsteps = num_footsteps

        self.feet0 = torch.zeros(
            num_envs, 2, 3,
            dtype=torch.float32,
            device=device,
        )

        self.feet_offset0 = torch.zeros(
            num_envs, 2,
            dtype=torch.float32,
            device=device,
        )

        self.feet_start = torch.zeros_like(
            self.feet0
        )

        self.nominal_landing = torch.zeros_like(
            self.feet0[:, 0]
        )

        self.updated_landing = torch.zeros_like(
            self.nominal_landing
        )

    # ==========================================================
    # 1. RESET
    # ==========================================================

    def reset(self, env_ids, feet_pos):

        self.feet0[env_ids] = feet_pos

        self.feet_offset0[env_ids] = (
            feet_pos[:, 1, 1:3]
            - feet_pos[:, 0, 1:3]
        )

        self.feet_start[env_ids] = feet_pos

        self.nominal_landing[env_ids] = (
            feet_pos[:, 1, :]
        )

        self.updated_landing[env_ids] = (
            feet_pos[:, 1, :]
        )

    # ==========================================================
    # 2. PREVIEW INTERFACE
    # ==========================================================

    @staticmethod
    def _use_preview(cmd, scheduler, preview):

        if (scheduler is None) != (preview is None):

            raise ValueError(
                "Provide scheduler and preview together"
            )

        if preview is None and cmd is None:

            raise ValueError(
                "A legacy cmd or velocity preview is required"
            )

        return preview is not None

    # ==========================================================
    # 3. FOOTSTEP OFFSET
    # ==========================================================

    def _offset_from_displacement(
        self,
        swing,
        displacement,
    ):
        """
        swing:        (B, ...)
        displacement: (B, ..., 2), in metres.
        """

        if displacement.shape != (*swing.shape, 2):

            raise ValueError(
                "Invalid displacement shape"
            )

        sign = torch.where(
            swing == 1,
            1.0,
            -1.0,
        )

        lateral_vertical = self.feet_offset0.reshape(
            self.feet0.shape[0],
            *([1] * (swing.ndim - 1)),
            2,
        ).to(displacement)

        dy = (
            displacement[..., 1]
            + sign * lateral_vertical[..., 0]
        )

        dz = (
            sign * lateral_vertical[..., 1]
        )

        return torch.stack(
            (
                displacement[..., 0],
                dy,
                dz,
            ),
            dim=-1,
        )

    # ==========================================================
    # 4. LEGACY FIXED-DURATION OFFSET
    # ==========================================================

    def step_offset(self, swing, cmd):
        """Legacy fixed-duration, constant-command offset."""

        displacement = (
            cmd * (self.period_phase / 2.0)
        )

        return self._offset_from_displacement(
            swing,
            displacement,
        )

    # ==========================================================
    # 5. COMMIT NEW STEP
    # ==========================================================

    def update_new_step(
        self,
        j_now,
        new_step,
        stance,
        cmd=None,
        *,
        scheduler=None,
        preview=None,
    ):
        """
        Commit nominal landing only at a new step boundary.

        With a preview, this must be called at scheduler.t,
        before advancing the scheduler.

        For rows without a new step, the candidate is discarded.
        """

        use_preview = self._use_preview(
            cmd,
            scheduler,
            preview,
        )

        swing = 1 - stance

        first = new_step & (j_now == 0)

        later = new_step & (j_now > 0)

        fs = self.feet_start.clone()

        b = torch.arange(
            fs.shape[0],
            device=fs.device,
        )

        # The previous swing foot becomes the new stance foot.
        fs[b, stance] = torch.where(
            later[:, None],
            self.updated_landing,
            fs[b, stance],
        )

        fs = torch.where(
            first[:, None, None],
            self.feet0,
            fs,
        )

        # ------------------------------------------------------
        # Velocity-preview-based planning.
        # ------------------------------------------------------

        if use_preview:

            # New-step rows are at t_j.
            # Never query an unknown past ramp.
            duration = scheduler.step_duration(
                j_now
            )

            displacement = preview.integrate(
                torch.zeros_like(duration),
                duration,
            )

            offset = self._offset_from_displacement(
                swing,
                displacement,
            ).to(fs)

        # ------------------------------------------------------
        # Legacy constant-command planning.
        # ------------------------------------------------------

        else:

            offset = self.step_offset(
                swing,
                cmd,
            )

        land = (
            fs[b, stance] + offset
        )

        # Commit only when a new step starts.
        self.feet_start = torch.where(
            new_step[:, None, None],
            fs,
            self.feet_start,
        )

        self.nominal_landing = torch.where(
            new_step[:, None],
            land,
            self.nominal_landing,
        )

        self.updated_landing = torch.where(
            new_step[:, None],
            land,
            self.updated_landing,
        )

    # ==========================================================
    # 6. CAPTURE POINT LANDING CORRECTION
    # ==========================================================

    def set_landing(
        self,
        corrected_landing,
        allow_adjust,
    ):

        self.updated_landing = torch.where(
            allow_adjust[:, None],
            corrected_landing,
            self.updated_landing,
        )

    # ==========================================================
    # 7. FUTURE FOOTSTEP SEQUENCE
    # ==========================================================

    def footstep_sequence(
        self,
        j_now,
        cmd=None,
        *,
        scheduler=None,
        preview=None,
    ):
        """
        Return:

            [p_(j-1), p_j, p_(j+1), ..., p_(j+M-2)]

        p_(j+1) is the committed CP-adjusted landing.

        Future steps are predicted using the known
        velocity profile and scheduled step durations.
        """

        use_preview = self._use_preview(
            cmd,
            scheduler,
            preview,
        )

        stance = torch.remainder(
            j_now,
            2,
        )

        swing = 1 - stance

        b = torch.arange(
            self.feet_start.shape[0],
            device=self.feet_start.device,
        )

        # Previous support foot.
        p_minus_1 = self.feet_start[
            b, swing
        ]

        # Current support foot.
        p0 = self.feet_start[
            b, stance
        ]

        # Current CP-adjusted landing.
        p1 = self.updated_landing

        # Number of additional future landings.
        n = self.num_footsteps - 3

        # ------------------------------------------------------
        # Velocity-preview-based future footsteps.
        # ------------------------------------------------------

        if use_preview:

            # Future step j+1 produces landing p_(j+2).
            ahead = torch.arange(
                1,
                n + 1,
                device=j_now.device,
            )

            j_future = (
                j_now[:, None]
                + ahead[None, :]
            )

            swing_future = (
                1 - scheduler.stance_feet(j_future)
            )

            # Start time relative to the current control tick.
            start = (
                scheduler.step_start_time(j_future)
                - scheduler.t[:, None]
            ).clamp_min(0.0)

            # Duration of each future step.
            duration = scheduler.step_duration(
                j_future
            )

            # Integrate the reference velocity over
            # each scheduled step interval.
            displacement = preview.integrate(
                start,
                start + duration,
            )

            offset = self._offset_from_displacement(
                swing_future,
                displacement,
            ).to(p1)

        # ------------------------------------------------------
        # Legacy constant-command future footsteps.
        # ------------------------------------------------------

        else:

            pair = torch.stack(
                [
                    self.step_offset(stance, cmd),
                    self.step_offset(swing, cmd),
                ],
                dim=1,
            )

            alternate = torch.arange(
                n,
                device=j_now.device,
            ) % 2

            offset = pair[:, alternate, :]

        # All future footsteps are anchored at the
        # current CP-adjusted landing.
        later = (
            p1[:, None, :]
            + torch.cumsum(offset, dim=1)
        )

        footsteps = torch.cat(
            [
                p_minus_1[:, None, :],
                p0[:, None, :],
                p1[:, None, :],
                later,
            ],
            dim=1,
        )

        return footsteps, j_now