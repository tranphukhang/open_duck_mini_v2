import torch


class ZMPGenerator:
    def __init__(self, horizon=80):
        self.horizon = horizon

    @staticmethod
    def smoothstep(s):
        s = s.clamp(0.0, 1.0)
        return 3.0 * s**2 - 2.0 * s**3

    def zmp_walk(
        self,
        footsteps,
        j_base,
        j_future,
        local_future,
        ds_duration,
    ):
        b = torch.arange(
            footsteps.shape[0],
            device=footsteps.device,
        )[:, None]

        i = (j_future - j_base[:, None]).clamp(
            0, footsteps.shape[1] - 3
        )

        # ZMP reference at the corresponding foot sites.
        zmp_stance = footsteps[b, i + 1, :2]
        zmp_old = footsteps[b, i, :2]

        # Smooth ZMP transition during DSP.
        s = self.smoothstep(local_future / ds_duration)

        # Preserve the original first-DSP behavior.
        s = torch.where(
            j_future > 0,
            s,
            torch.ones_like(s),
        )

        zmp_ds = (
            (1.0 - s[..., None]) * zmp_old
            + s[..., None] * zmp_stance
        )

        # DSP: interpolate between feet.
        # SSP: keep ZMP at the stance foot.
        return torch.where(
            (local_future < ds_duration)[..., None],
            zmp_ds,
            zmp_stance,
        )

    def generate(self, footsteps, j_base, scheduler):
        t = scheduler.t

        k = torch.arange(
            1,
            self.horizon + 1,
            device=t.device,
            dtype=t.dtype,
        )

        t_future = t[:, None] + scheduler.dt * k[None, :]

        j_future = scheduler.step_index(t_future)

        local_future = scheduler.local_time_phase(
            t_future, j_future
        )

        ds_duration = (
            scheduler.double_support
            * scheduler.period_phase
        )

        return self.zmp_walk(
            footsteps,
            j_base,
            j_future,
            local_future,
            ds_duration,
        )