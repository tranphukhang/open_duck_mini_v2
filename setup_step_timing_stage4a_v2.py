"""Stage 4A: adaptive step timing in MJLab (Actor 24, Critic 28, Action 4).
Run in the repository root: python setup_step_timing_stage4a_v2.py [--apply]
Without --apply, create complete replacement files under step_timing_stage4a_v2_ready/.
No additional observation terms; only previous requested action expands to 4D.
ONNX deployment is intentionally unchanged until stage 4B.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

BASE = '350e7e36582e5f506c2b578bcba35b86d216b669'
PREFIX = 'capture_point/rl_mjlab/'
BLOBS = {
    'adaptive_action.py': '81ac8e6919b19e4ea7de7326a1a5ad310977df28',
    'env_cfg.py': '1afdd4e175f65a4982ab45dc7f5a4dc9f548888d',
    'env.py': '2d9123b336cdb6c5aea7da7ffbfd9d7aa9de341e',
    'rewards.py': 'cb8a22b5d2dabcbfb5a8df75f69c6e9c652f87ac',
    'diagnostics.py': 'b82d2ba6e7376cb90a41b96dfd98a495e401159c',
    'train.py': 'fb3ecd2a5c1ce405c383d52a40caa7ded135f6d1',
    'play.py': 'd07cb076a33a909d9a261b945b39d8d19859edbb',
}
REPLACEMENTS = {
'adaptive_action.py': (
    ('ACTION_DIM = 3', 'ACTION_DIM = 4'),
    ('SWING_HEIGHT_MAX = 0.03', '''SWING_HEIGHT_MAX = 0.03

# Timing bounds in integer control ticks (dt = 0.02 s).
STEP_TICKS_MIN = 8
STEP_TICKS_NOMINAL = 10
STEP_TICKS_MAX = 12
STEP_CONTROL_DT = 0.02'''),
    ('Expected action shape (B,3)', 'Expected action shape (B,4)'),
    ('    return gain, height\n', '''    # torch.round uses ties-to-even; deployment must use the same rule.
    step_ticks = torch.round(
        STEP_TICKS_NOMINAL + 0.5 * (STEP_TICKS_MAX - STEP_TICKS_MIN) * action[:, 3]
    ).long().clamp(STEP_TICKS_MIN, STEP_TICKS_MAX)

    return gain, height, step_ticks
'''),
    ('''    height: torch.Tensor,
):''', '''    height: torch.Tensor,
    step_ticks=None,
):'''),
    ('''    return torch.cat(
        (ak, ah[:, None]),''', '''    ticks = torch.as_tensor(
        STEP_TICKS_NOMINAL if step_ticks is None else step_ticks,
        dtype=gain.dtype, device=gain.device,
    ).expand_as(height)
    at = 2.0 * (ticks - STEP_TICKS_MIN) / (STEP_TICKS_MAX - STEP_TICKS_MIN) - 1.0

    return torch.cat(
        (ak, ah[:, None], at[:, None]),'''),
    ('''            gain, height = map_parameters(''', '''            gain, height, step_ticks = map_parameters('''),
    ('''                swing_height=height,
            )''', '''                swing_height=height,
                step_ticks=step_ticks,
            )'''),
    ('''            selected_gain,
            height,
        )''', '''            selected_gain,
            height,
            step_ticks=round(cfg.period_phase / (2.0 * cfg.dt)),
        )'''),
),
'env_cfg.py': (
    ('    + ACTION_DIM      # Previous requested action\n',
     '    + ACTION_DIM      # Previous requested action (4)\n'),
    ('# 8. Previous requested action: 3D.', '# 8. Previous requested action: 4D.'),
    ('# Actor: 23D.', '# Actor: 24D.'),
    ('# Critic: 27D.', '# Critic: 28D.'),
),
'env.py': (
    ('''    SWING_HEIGHT_NOMINAL,
''', '''    SWING_HEIGHT_NOMINAL,
    STEP_CONTROL_DT,
    STEP_TICKS_NOMINAL,
    STEP_TICKS_MIN,
'''),
    ('''from copy import deepcopy
''', '''from copy import deepcopy
import math
'''),
    ('''        super().__init__(
            cfg=cfg,''', '''        if not self.manual_commands:
            if (not math.isclose(self._walk_config.dt, STEP_CONTROL_DT, abs_tol=1e-9, rel_tol=0)
                    or not math.isclose(self._walk_config.period_phase / 2.0,
                                        STEP_TICKS_NOMINAL * STEP_CONTROL_DT,
                                        abs_tol=1e-9, rel_tol=0)):
                raise ValueError("Adaptive timing requires dt=0.02 s and nominal step=0.20 s")
            min_ticks = max(2, math.ceil(self._walk_config.horizon /
                                        (self._walk_config.num_footsteps - 3)))
            if STEP_TICKS_MIN < min_ticks:
                raise ValueError("Adaptive timing range exceeds the MPC footstep preview")

        super().__init__(
            cfg=cfg,'''),
),
'rewards.py': (
    ('Penalize changes of all three requested actions', 'Penalize changes of all four requested actions'),
),
'diagnostics.py': (
    ('Adaptive CP / Swing Height PPO.', 'Adaptive CP / Swing Height / Step Timing PPO.'),
    ('ACTION_NAMES = ("kx", "ky", "h")', 'ACTION_NAMES = ("kx", "ky", "h", "T")'),
    ('broadcastable to (B,3)', 'broadcastable to (B,4)'),
    ('''    SWING_HEIGHT_NOMINAL, SWING_HEIGHT_MIN, SWING_HEIGHT_MAX, map_parameters, bound_action,
''', '''    SWING_HEIGHT_NOMINAL, SWING_HEIGHT_MIN, SWING_HEIGHT_MAX, map_parameters, bound_action,
    STEP_CONTROL_DT, STEP_TICKS_MIN, STEP_TICKS_MAX,
'''),
    ('''            "height": output.swing_height.detach().clone(),
''', '''            "height": output.swing_height.detach().clone(),
            "step_ticks": output.step_ticks.detach().clone(),
            "timing_update": (output.step_timing_update_allowed & output.valid).detach().clone(),
'''),
    ('''        metrics["Adaptive/rollout_sample_count"] = raw.new_tensor(raw.shape[0])
''', '''        timing = data["timing_update"].bool()
        duration_ms = data["step_ticks"].float() * STEP_CONTROL_DT * 1000.0
        metrics["Adaptive/step_duration_ms"] = conditional_average(duration_ms, timing)
        metrics["Adaptive/step_timing_update_ratio"] = average(timing)
        metrics["Adaptive/step_min_ratio"] = conditional_average(data["step_ticks"] == STEP_TICKS_MIN, timing)
        metrics["Adaptive/step_max_ratio"] = conditional_average(data["step_ticks"] == STEP_TICKS_MAX, timing)
        metrics["Adaptive/rollout_sample_count"] = raw.new_tensor(raw.shape[0])
'''),
    ('''    "action_mean_kx", "action_mean_ky", "action_mean_h",
    "requested_action_kx", "requested_action_ky", "requested_action_h",
    "requested_gain_x", "requested_gain_y", "requested_height_m",
''', '''    "action_mean_kx", "action_mean_ky", "action_mean_h", "action_mean_T",
    "requested_action_kx", "requested_action_ky", "requested_action_h", "requested_action_T",
    "requested_gain_x", "requested_gain_y", "requested_height_m", "requested_step_s",
    "applied_step_s", "dsp_s", "ssp_s", "timing_update_allowed",
'''),
    ('''        gain_request, height_request = map_parameters(requested)
''', '''        gain_request, height_request, step_request = map_parameters(requested)
'''),
    ('''            height_request[0:1], output.cp_gain[0], gain_delta[0],
''', '''            height_request[0:1], step_request[0:1].float() * self.dt,
            output.step_ticks[0:1].float() * self.dt,
            output.dsp_ticks[0:1].float() * self.dt,
            (output.step_ticks - output.dsp_ticks)[0:1].float() * self.dt,
            output.step_timing_update_allowed[0:1].float(),
            output.cp_gain[0], gain_delta[0],
'''),
    ('''        self.rows.append([self.step_count * self.dt, *row])
''', '''        if len(row) + 1 != len(TRACE_FIELDS):
            raise RuntimeError("Evaluation trace field count mismatch")
        self.rows.append([self.step_count * self.dt, *row])
'''),
    ('''    t = data["time_s"]
    reset_times = t[data["done"] > 0.5]
    manual_reset_times = t[1:][(np.diff(data["gait_time_s"]) < -1e-6) & (data["done"][:-1] <= 0.5)]
''', '''    # Trace time_s is the end of each physics interval. Action and CP
    # fields describe the decision at its start. Use one global t_k axis.
    end_t = data["time_s"]
    t = end_t - end_t[0]
    reset_times = end_t[data["done"] > 0.5]
    manual_reset_times = t[1:][(np.diff(data["gait_time_s"]) < -1e-6) & (data["done"][:-1] <= 0.5)]
'''),
    ('''        axes[-1].set_xlabel("Simulation time (s)")''', '''        axes[-1].set_xlabel("Control decision time t_k (s)")'''),
    ('''    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{mode}: deterministic actions (before/after tanh)")''', '''    fig, axes = plt.subplots(ACTION_DIM, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(f"{mode}: deterministic actions (before/after tanh)")'''),
    ('''    return figures


class DiagnosticVecEnv''', '''    # Additional figure: actual timing decisions, not just Actor output.
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{mode}: adaptive step timing")
    commit = data["timing_update_allowed"] > 0.5
    axes[0].step(t, 1000.0 * data["requested_step_s"], where="post", ls="--", label="Requested duration")
    axes[0].step(t, 1000.0 * data["applied_step_s"], where="post", label="Applied duration")
    axes[0].scatter(t[commit], 1000.0 * data["applied_step_s"][commit], s=12, label="New-step commit")
    axes[0].set_ylabel("Step duration (ms)")
    axes[1].step(t, 1000.0 * data["dsp_s"], where="post", label="DSP")
    axes[1].step(t, 1000.0 * data["ssp_s"], where="post", label="SSP")
    axes[1].set_ylabel("Phase duration (ms)")
    axes[2].step(t, commit.astype(float), where="post", label="Timing update allowed")
    axes[2].set_yticks([0, 1])
    axes[2].set_ylabel("Commit window")
    finish(fig, axes)
    return figures


class DiagnosticVecEnv'''),
),
 'train.py': (
    ('''from .reward_curriculum import apply_reward_weights
''', '''from .reward_curriculum import apply_reward_weights
from .adaptive_action import STEP_TICKS_MIN, STEP_TICKS_NOMINAL, STEP_TICKS_MAX
'''),
    ('self.sums = torch.zeros(12,', 'self.sums = torch.zeros(16,'),
    ('''        saturated = (output.cp_limited.abs() >= self.step_limit - 1e-6).any(dim=1)
''', '''        saturated = (output.cp_limited.abs() >= self.step_limit - 1e-6).any(dim=1)
        # Count each valid committed step once; do not bias the mean
        # towards longer steps just because they occupy more ticks.
        timing = output.step_timing_update_allowed.bool() & output.valid.bool()
        step_ms = output.step_ticks.float() * env.step_dt * 1000.0
'''),
    ('''            torch.where(eligible, h, 0.0).sum(), eligible.float().sum(),
''', '''            torch.where(eligible, h, 0.0).sum(), eligible.float().sum(),
            torch.where(timing, step_ms, 0.0).sum(), timing.float().sum(),
            (timing & (output.step_ticks == STEP_TICKS_MIN)).float().sum(),
            (timing & (output.step_ticks == STEP_TICKS_MAX)).float().sum(),
'''),
    ('''            "Action/rate_l2": a[8] / n,
''', '''            "Action/rate_l2": a[8] / n,
            "Adaptive/step_timing_update_ratio": a[13] / n,
'''),
    ('''            ("CapturePoint/saturation_ratio", a[6], a[7]),
''', '''            ("CapturePoint/saturation_ratio", a[6], a[7]),
            ("Adaptive/step_duration_ms", a[12], a[13]),
            ("Adaptive/step_min_ratio", a[14], a[13]),
            ("Adaptive/step_max_ratio", a[15], a[13]),
'''),
    ('Train Model-Based + Adaptive CP/Swing PPO.', 'Train Model-Based + Adaptive CP/Swing/Timing PPO.'),
    ('Gaussian -> tanh -> linear mapping', 'Gaussian -> tanh -> linear mapping (timing rounded to ticks)'),
    ('(all 3 actions after tanh)', '(all 4 actions after tanh)'),
    ('''    print(
        "Height update: first half of planned SSP''', '''    print(
        f"Step timing (ticks): min={STEP_TICKS_MIN}, nominal={STEP_TICKS_NOMINAL}, "
        f"max={STEP_TICKS_MAX}; update only at the new step boundary"
    )

    print(
        "Height update: first half of planned SSP'''),
),
'play.py': (
    ('''                output.swing_height[:, None],
''', '''                output.swing_height[:, None],
                output.step_ticks[:, None].float() * env.step_dt,
'''),
    ('''            "Swing height (m)",
''', '''            "Swing height (m)",
            "Step duration (s)",
'''),
    ('''    height_update_count = 0
''', '''    height_update_count = 0
    timing_update_count = 0
'''),
    ('''        # Asymmetric Actor-Critic: validate both groups.
''', '''        timing_update_count += int(output.step_timing_update_allowed.sum().item())

        # Asymmetric Actor-Critic: validate both groups.
'''),
    ('''    pmean = parameter_sum / (
''', '''    print(f"Timing commits: {timing_update_count}")
    # These parameter means are over control ticks, unlike the per-step
    # boundary-weighted timing mean in train.py.
    pmean = parameter_sum / (
'''),
),
}

TEST = '''"""CPU logic test; run inside the installed MJLab Python environment.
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
    assert (OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM) == (24, 28, 4)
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
    print("PASS: 24/28/4 dimensions, mapping, rounding, nominal action")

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
'''


def blob(raw: bytes) -> str:
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def patch(name: str, source: str) -> str:
    for old, new in REPLACEMENTS[name]:
        if source.count(old) != 1:
            raise RuntimeError(f'{name}: expected one exact anchor {old[:120]!r}')
        source = source.replace(old, new, 1)
    compile(source, name, 'exec')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path.cwd()
    results = {}
    for name, expected in BLOBS.items():
        path = root / PREFIX / name
        raw = path.read_bytes()
        normalized = raw.replace(b'\r\n', b'\n')
        if expected not in (blob(raw), blob(normalized)):
            raise SystemExit(f'Source mismatch: {path}\nExpected {expected} at {BASE}\nGot {blob(normalized)}. No files changed.')
        results[name] = patch(name, normalized.decode('utf-8'))
    test_name = 'test_adaptive_step_timing.py'
    existing = root / PREFIX / test_name
    if existing.exists() and existing.read_text(encoding='utf-8') != TEST:
        raise SystemExit(f'Existing test differs: {existing}. No files changed.')
    compile(TEST, test_name, 'exec')
    results[test_name] = TEST
    output = root if args.apply else root / 'step_timing_stage4a_v2_ready'
    for name, source in results.items():
        dst = output / PREFIX / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(source, encoding='utf-8', newline='\n')
        print('Wrote', dst)
    print('Stage 4A: Actor 24D / Critic 28D / Action 4D. No ONNX changes.')
    print('Use a new PPO run; old 23D/3D checkpoints are incompatible.')


if __name__ == '__main__':
    main()
