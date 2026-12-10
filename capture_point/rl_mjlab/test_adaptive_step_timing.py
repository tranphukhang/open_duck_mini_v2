"""CPU logic test; run inside the installed MJLab Python environment.
python -m capture_point.rl_mjlab.test_adaptive_step_timing
No MuJoCo rollout or CUDA training; this checks mapping and the actual scheduler.
"""
import torch
from .adaptive_action import (
    ACTION_DIM, STEP_TICKS_MIN, STEP_TICKS_NOMINAL, STEP_TICKS_MAX,
    STEP_CONTROL_DT, CP_GAIN_NOMINAL, SWING_HEIGHT_NOMINAL,
    map_parameters, bound_action, nominal_raw_action, normalize_parameters,
)
from .env_cfg import OBS_DIM, CRITIC_OBS_DIM, CONTROL_DT
from ..model_based.contact_scheduler import ContactScheduler


def main():
    assert (OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM) == (25, 29, 4)
    assert abs(CONTROL_DT - STEP_CONTROL_DT) < 1e-9
    a = torch.zeros(5, ACTION_DIM)
    a[:, 3] = torch.linspace(-1, 1, 5)
    g, h, n = map_parameters(a)
    torch.testing.assert_close(n, torch.arange(STEP_TICKS_MIN, STEP_TICKS_MAX + 1))
    assert n.dtype == torch.long
    assert g.shape == (5, 2) and h.shape == (5,)
    # Rounding ties match PyTorch/NumPy ties-to-even.
    a[:, 3] = torch.tensor([-0.75, -0.25, 0.25, 0.75, 0.0])
    torch.testing.assert_close(map_parameters(a)[2], torch.tensor([8, 10, 10, 12, 10]))
    raw = nominal_raw_action(torch.zeros(3, OBS_DIM))
    g, h, n = map_parameters(bound_action(raw))
    torch.testing.assert_close(g, torch.tensor(CP_GAIN_NOMINAL).expand(3, 2))
    torch.testing.assert_close(h, torch.full((3,), SWING_HEIGHT_NOMINAL))
    torch.testing.assert_close(n, torch.full((3,), STEP_TICKS_NOMINAL))
    torch.testing.assert_close(normalize_parameters(g, h, n), bound_action(raw))
    print("PASS: 25/29/4 dimensions, mapping, rounding, nominal action")

    s = ContactScheduler(num_envs=3, dt=CONTROL_DT)
    n_prev = s.step_ticks.clone()
    j_prev = s.step_id.clone()
    commits = torch.zeros(3, dtype=torch.long)
    for k in range(900):
        # Request changes every tick, independently for each environment.
        a = torch.zeros(3, ACTION_DIM)
        a[:, 3] = torch.tensor([((k+i*2) % 5 - 2) / 2 for i in range(3)])
        requested = map_parameters(a)[2]
        boundary = s.timing_update_allowed().clone()
        before = s.step_ticks.clone()
        phase_before = s.gait_phase().clone()
        applied = s.commit_step_timing(requested)
        assert torch.equal(applied, boundary)
        assert torch.equal(s.step_ticks, torch.where(boundary, requested, before))
        assert torch.equal(s.next_step_ticks, s.step_ticks)
        assert not s.timing_update_allowed().any()
        # A second request at the same tick cannot override the decision.
        assert not s.commit_step_timing(10).any()
        assert torch.equal(s.step_ticks, torch.where(boundary, requested, before))
        # At a boundary rho=0, so the phase is independent of new duration.
        torch.testing.assert_close(s.gait_phase(), phase_before, atol=1e-6, rtol=0)
        ds = s.dsp_tick_count(s.step_id)
        ss = s.ssp_tick_count(s.step_id)
        assert torch.equal(ds + ss, s.step_ticks)
        assert (ds > 0).all() and (ss > 0).all()
        assert (s.step_ticks >= STEP_TICKS_MIN).all() and (s.step_ticks <= STEP_TICKS_MAX).all()
        assert torch.equal(s.step_ticks[~boundary], n_prev[~boundary])
        commits += applied.long()
        n_prev = s.step_ticks.clone()
        j_prev = s.step_id.clone()
        s.count()
        assert ((s.step_id == j_prev) | (s.step_id == j_prev + 1)).all()
    assert (commits > 0).all()
    old_tick = s.tick.clone()
    old_n = s.step_ticks.clone()
    s.reset(torch.tensor([1]))
    assert s.step_ticks[1].item() == STEP_TICKS_NOMINAL and s.tick[1].item() == 0
    assert torch.equal(s.tick[[0,2]], old_tick[[0,2]])
    assert torch.equal(s.step_ticks[[0,2]], old_n[[0,2]])
    torch.testing.assert_close(s.gait_phase()[1], torch.tensor([0.,1.]))
    print("PASS: 900 ticks, per-environment timing latch, phase, partial reset")


if __name__ == "__main__":
    main()
