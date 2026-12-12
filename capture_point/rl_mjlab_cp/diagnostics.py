"""Read-only diagnostics for Adaptive CP / Swing Height / Step Timing PPO.

Training: accumulate rollout samples on-device; write once per iteration.
Evaluation: record the executed control tick, even if the environment resets.
No additional Actor forward pass, no random sampling, no change to rewards.
"""
from __future__ import annotations

import math

import torch
from mjlab.rl import RslRlVecEnvWrapper

from .adaptive_action import (
    ACTION_DIM, CP_GAIN_NOMINAL, CP_GAIN_MIN, CP_GAIN_MAX,
    SWING_HEIGHT_NOMINAL, SWING_HEIGHT_MIN, SWING_HEIGHT_MAX, map_parameters, bound_action,
    STEP_CONTROL_DT, STEP_TICKS_MIN, STEP_TICKS_MAX,
)


ACTION_NAMES = ("kx", "ky", "h", "T")
AXIS_NAMES = ("x", "y")
BOUND_TOL = 1e-6
TANH_SAT_THRESHOLD = 0.99
CORRECTION_TOL = 1e-8


class RolloutDiagnostics:
    """Aggregate exactly one PPO rollout (all environments, all steps)."""

    def __init__(self, writer, steps_per_iteration, start_iteration, step_limit):
        if steps_per_iteration < 1:
            raise ValueError("steps_per_iteration must be positive")
        self.writer = writer
        self.steps_per_iteration = int(steps_per_iteration)
        self.iteration = int(start_iteration)
        self.step_limit = step_limit
        self.samples = []

    @torch.no_grad()
    def record(self, mean, std, raw_action, output, gain_delta, height_delta):
        if raw_action.ndim != 2 or raw_action.shape[1] != ACTION_DIM:
            raise ValueError(f"Invalid raw action shape: {raw_action.shape}")
        if mean.shape != raw_action.shape:
            raise ValueError(f"Unexpected Gaussian mean shape: {mean.shape}")
        # Gaussian STD is broadcastable to (B,4). Each row is one policy sample.
        std = torch.broadcast_to(std, raw_action.shape)
        # Copy values before the next policy call or in-place environment update.
        # WalkOutput belongs to the just-executed tick, including done rows.
        self.samples.append({
            "mean": mean.detach().clone(),
            "std": std.detach().clone(),
            "raw": raw_action.detach().clone(),
            "gain": output.cp_gain.detach().clone(),
            "gain_delta": gain_delta.detach().clone(),
            "height": output.swing_height.detach().clone(),
            "step_ticks": output.step_ticks.detach().clone(),
            "timing_update": (output.step_timing_update_allowed & output.valid).detach().clone(),
            "height_delta": height_delta.detach().clone(),
            "swing_started": output.swing_started.detach().clone(),
            "height_update_allowed": output.swing_height_update_allowed.detach().clone(),
            "allowed": output.cp_adjust_allowed.detach().clone(),
            "limited": output.cp_limited.detach().clone(),
            "deadzone": output.cp_deadzone.detach().clone(),
            "landing": output.cp_landing_offset.detach().clone(),
        })
        if len(self.samples) == self.steps_per_iteration:
            self.write_iteration()

    @torch.no_grad()
    def write_iteration(self):
        if len(self.samples) != self.steps_per_iteration:
            raise RuntimeError("Diagnostics require a complete rollout")
        data = {name: torch.cat([row[name] for row in self.samples], dim=0)
                for name in self.samples[0]}
        metrics = self.compute_metrics(data, self.step_limit)
        # One device-to-host transfer for all scalar diagnostics.
        values = torch.stack(list(metrics.values())).cpu().tolist()
        for name, value in zip(metrics, values):
            # No swing/CP eligible sample: omit undefined conditional metrics
            # rather than reporting a misleading zero.
            if math.isfinite(value):
                self.writer.add_scalar(name, value, self.iteration)
        self.writer.flush()
        self.samples.clear()
        self.iteration += 1

    @staticmethod
    @torch.no_grad()
    def compute_metrics(data, step_limit):
        mean, std, raw = data["mean"], data["std"], data["raw"]
        gain, height = data["gain"], data["height"]
        gain_delta = data["gain_delta"]
        height_delta_mm = 1000.0 * data["height_delta"]
        bounded = bound_action(raw)
        bounded_mean = bound_action(mean)
        swing = data["swing_started"].bool()
        height_update = data["height_update_allowed"].bool()
        intra_swing_update = height_update & ~swing
        allowed = data["allowed"].bool()
        limited, deadzone, landing = data["limited"], data["deadzone"], data["landing"]
        limit = limited.new_tensor(step_limit)
        if limit.shape != (2,):
            raise ValueError("step_limit must be (2,)")
        metrics = {}

        def average(x):
            return x.float().mean()

        def moments(prefix, suffix, x):
            x = x.float()
            metrics[f"{prefix}/mean_{suffix}"] = x.mean()
            metrics[f"{prefix}/std_{suffix}"] = x.std(unbiased=False) if x.numel() else x.mean()

        def conditional_average(x, mask):
            # Empty means become NaN and are skipped by write_iteration.
            return average(x[mask])

        for i, name in enumerate(ACTION_NAMES):
            mu, sigma, a = mean[:, i], std[:, i], raw[:, i]
            metrics[f"Actor/mean_action_{name}"] = mu.mean()
            metrics[f"Actor/std_{name}"] = sigma.mean()
            # Dispersion of the deterministic mean across states, not Gaussian STD.
            metrics[f"Actor/std_mean_action_{name}"] = mu.std(unbiased=False)
            metrics[f"Actor/mean_tanh_upper_sat_ratio_{name}"] = average(bounded_mean[:, i] >= TANH_SAT_THRESHOLD)
            metrics[f"Actor/mean_tanh_lower_sat_ratio_{name}"] = average(bounded_mean[:, i] <= -TANH_SAT_THRESHOLD)
            moments("Action", f"raw_{name}", a)
            moments("Action", f"bounded_{name}", bounded[:, i])
            metrics[f"Adaptive/tanh_saturation_ratio_{name}"] = average(bounded[:, i].abs() >= TANH_SAT_THRESHOLD)
        metrics["Adaptive/tanh_saturation_ratio_any"] = average((bounded.abs() >= TANH_SAT_THRESHOLD).any(dim=1))
        # Keep SSP-entry statistics for comparison with the original baseline.
        metrics["Actor/mean_action_h_at_swing_start"] = conditional_average(mean[:, 2], swing)
        metrics["Actor/mean_tanh_upper_sat_ratio_h_at_swing_start"] = conditional_average(bounded_mean[:, 2] >= TANH_SAT_THRESHOLD, swing)
        metrics["Actor/mean_tanh_lower_sat_ratio_h_at_swing_start"] = conditional_average(bounded_mean[:, 2] <= -TANH_SAT_THRESHOLD, swing)
        metrics["Adaptive/tanh_saturation_ratio_h_at_swing_start"] = conditional_average(bounded[:, 2].abs() >= TANH_SAT_THRESHOLD, swing)
        # Height decisions are active throughout the first half of SSP.
        metrics["Actor/mean_action_h_at_height_update"] = conditional_average(mean[:, 2], height_update)
        metrics["Actor/mean_tanh_upper_sat_ratio_h_at_height_update"] = conditional_average(bounded_mean[:, 2] >= TANH_SAT_THRESHOLD, height_update)
        metrics["Actor/mean_tanh_lower_sat_ratio_h_at_height_update"] = conditional_average(bounded_mean[:, 2] <= -TANH_SAT_THRESHOLD, height_update)
        metrics["Adaptive/tanh_saturation_ratio_h_at_height_update"] = conditional_average(bounded[:, 2].abs() >= TANH_SAT_THRESHOLD, height_update)
        metrics["Adaptive/mean_gain_rate_l2"] = average(gain_delta.square().sum(dim=1))

        for i, axis in enumerate(AXIS_NAMES):
            g = gain[:, i]
            moments("Adaptive", f"gain_{axis}", g)
            metrics[f"Adaptive/mean_abs_gain_delta_{axis}"] = average(gain_delta[:, i].abs())
            metrics[f"Adaptive/rms_gain_delta_{axis}"] = average(gain_delta[:, i].square()).sqrt()
            metrics[f"Adaptive/gain_lower_bound_ratio_{axis}"] = average(g <= CP_GAIN_MIN[i] + BOUND_TOL)
            metrics[f"Adaptive/gain_upper_bound_ratio_{axis}"] = average(g >= CP_GAIN_MAX[i] - BOUND_TOL)
            # Only count CP calculations on ticks where the landing update is allowed.
            metrics[f"CapturePoint/active_ratio_{axis}"] = conditional_average(deadzone[:, i].abs() > CORRECTION_TOL, allowed)
            metrics[f"CapturePoint/saturation_ratio_{axis}"] = conditional_average(limited[:, i].abs() >= limit[i] - BOUND_TOL, allowed)
            metrics[f"CapturePoint/mean_abs_correction_{axis}"] = conditional_average(limited[:, i].abs(), allowed)
            # Actual planner offset includes y-width guard and any held target.
            metrics[f"CapturePoint/mean_abs_landing_offset_{axis}"] = average(landing[:, i].abs())
        # Main height statistics are weighted by eligible update ticks.
        selected_height = height[height_update]
        moments("Adaptive", "swing_height", selected_height)
        moments("Adaptive", "held_swing_height", height)
        metrics["Adaptive/height_lower_bound_ratio"] = average(selected_height <= SWING_HEIGHT_MIN + BOUND_TOL)
        metrics["Adaptive/height_upper_bound_ratio"] = average(selected_height >= SWING_HEIGHT_MAX - BOUND_TOL)
        metrics["Adaptive/swing_start_count"] = swing.float().sum()
        metrics["Adaptive/swing_update_count"] = height_update.float().sum()
        metrics["Adaptive/height_update_allowed_ratio"] = average(height_update)
        metrics["Adaptive/mean_abs_height_delta_mm"] = conditional_average(height_delta_mm.abs(), height_update)
        metrics["Adaptive/rms_height_delta_mm"] = conditional_average(height_delta_mm.square(), height_update).sqrt()
        # Exclude SSP entry to isolate changes while the foot is already swinging.
        metrics["Adaptive/mean_abs_height_delta_intra_ssp_mm"] = conditional_average(height_delta_mm.abs(), intra_swing_update)
        metrics["Adaptive/rms_height_delta_intra_ssp_mm"] = conditional_average(height_delta_mm.square(), intra_swing_update).sqrt()
        metrics["Adaptive/mean_abs_height_delta_held_mm"] = conditional_average(height_delta_mm.abs(), ~height_update)
        metrics["CapturePoint/adjust_allowed_ratio"] = average(allowed)
        metrics["CapturePoint/adjust_allowed_count"] = allowed.float().sum()
        timing = data["timing_update"].bool()
        duration_ms = data["step_ticks"].float() * STEP_CONTROL_DT * 1000.0
        metrics["Adaptive/step_duration_ms"] = conditional_average(duration_ms, timing)
        metrics["Adaptive/step_timing_update_ratio"] = average(timing)
        metrics["Adaptive/step_min_ratio"] = conditional_average(data["step_ticks"] == STEP_TICKS_MIN, timing)
        metrics["Adaptive/step_max_ratio"] = conditional_average(data["step_ticks"] == STEP_TICKS_MAX, timing)
        metrics["Adaptive/rollout_sample_count"] = raw.new_tensor(raw.shape[0])
        return metrics


TRACE_FIELDS = (
    "time_s", "gait_time_s",
    "action_mean_kx", "action_mean_ky", "action_mean_h", "action_mean_T",
    "requested_action_kx", "requested_action_ky", "requested_action_h", "requested_action_T",
    "requested_gain_x", "requested_gain_y", "requested_height_m", "requested_step_s",
    "applied_step_s", "dsp_s", "ssp_s", "timing_update_allowed",
    "gain_x", "gain_y", "gain_delta_x", "gain_delta_y", "gain_rate_l2",
    "swing_height_m", "swing_started", "swing_height_update_allowed", "height_delta_m",
    "cp_adjust_allowed", "cp_raw_x_m", "cp_raw_y_m",
    "cp_deadzone_x_m", "cp_deadzone_y_m", "cp_limited_x_m", "cp_limited_y_m",
    "cp_landing_offset_x_m", "cp_landing_offset_y_m",
    "dcm_error_x_m", "dcm_error_y_m", "valid", "done", "time_out", "reward",
)


class EvaluationTrace:
    """Collect executed evaluation samples in RAM for interactive plots.

    Global time stays monotonic across episode resets. gait_time_s comes from
    WalkOutput.cp_time and is the scheduler time at the start of the tick.
    """

    def __init__(self, dt, mode):
        self.dt = float(dt)
        self.mode = mode
        self.step_count = 0
        self.rows = []

    @torch.no_grad()
    def record(self, action, output, reward, dones, extras, gain_delta, height_delta):
        if action.shape != (1, ACTION_DIM):
            raise ValueError("Evaluation trace requires exactly one environment")
        requested = bound_action(action)
        gain_request, height_request, step_request = map_parameters(requested)
        time_outs = extras.get("time_outs")
        if time_outs is None:
            time_outs = torch.zeros_like(dones)
        # Deterministic PlayPolicy output equals Gaussian mean; model_based
        # mode records a constant raw action for nominal parameters (no Actor).
        row = torch.cat((
            output.cp_time[0:1], action[0], requested[0], gain_request[0],
            height_request[0:1], step_request[0:1].float() * self.dt,
            output.step_ticks[0:1].float() * self.dt,
            output.dsp_ticks[0:1].float() * self.dt,
            (output.step_ticks - output.dsp_ticks)[0:1].float() * self.dt,
            output.step_timing_update_allowed[0:1].float(),
            output.cp_gain[0], gain_delta[0],
            gain_delta[0].square().sum().reshape(1), output.swing_height[0:1],
            output.swing_started[0:1].float(),
            output.swing_height_update_allowed[0:1].float(), height_delta[0:1],
            output.cp_adjust_allowed[0:1].float(),
            output.cp_raw[0], output.cp_deadzone[0], output.cp_limited[0],
            output.cp_landing_offset[0], output.dcm_error[0], output.valid[0:1].float(),
            dones.reshape(-1)[0:1].float(), time_outs.reshape(-1)[0:1].float(),
            reward.reshape(-1)[0:1],
        )).detach().cpu().tolist()
        self.step_count += 1
        # Reference command generated for t_(k+1); cp_time is t_k.
        if len(row) + 1 != len(TRACE_FIELDS):
            raise RuntimeError("Evaluation trace field count mismatch")
        self.rows.append([self.step_count * self.dt, *row])

    def close(self):
        if not self.rows:
            print("No evaluation samples to plot.")
            return
        try:
            plot_evaluation(self.rows, self.mode)
            import matplotlib.pyplot as plt
            plt.show(block=True)
        except Exception as exc:
            print(f"[WARN] Evaluation plot failed: {exc}")
        finally:
            self.rows.clear()


def plot_evaluation(rows, mode="adaptive_rl"):
    """Build the existing evaluation figures from RAM, without file output."""
    import numpy as np
    import matplotlib.pyplot as plt

    if len(rows) == 0:
        return []
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(TRACE_FIELDS):
        raise ValueError("Invalid evaluation sample shape")
    data = {name: values[:, i] for i, name in enumerate(TRACE_FIELDS)}
    figures = []
    # Trace time_s is the end of each physics interval. Action and CP
    # fields describe the decision at its start. Use one global t_k axis.
    end_t = data["time_s"]
    t = end_t - end_t[0]
    reset_times = end_t[data["done"] > 0.5]
    manual_reset_times = t[1:][(np.diff(data["gait_time_s"]) < -1e-6) & (data["done"][:-1] <= 0.5)]
    # A manual reset may not emit done; mark both sources.
    reset_times = np.unique(np.concatenate((reset_times, manual_reset_times)))
    reset_times = reset_times[(reset_times > t[0]) & (reset_times < t[-1])]
    swing = data["swing_started"] > 0.5
    height_update = data["swing_height_update_allowed"] > 0.5

    def finish(fig, axes):
        for ax in axes:
            for rt in reset_times:
                ax.axvline(rt, color="0.65", ls=":", lw=0.8)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=9)
        axes[-1].set_xlabel("Control decision time t_k (s)")
        fig.tight_layout()
        figures.append(fig)

    fig, axes = plt.subplots(ACTION_DIM, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(f"{mode}: deterministic actions (before/after tanh)")
    for ax, name in zip(axes, ACTION_NAMES):
        ax.plot(t, data[f"action_mean_{name}"], label="Actor mean / fixed baseline raw action")
        ax.plot(t, data[f"requested_action_{name}"], "--", label="Tanh action")
        ax.axhline(1.0, color="0.4", ls=":", label="Tanh bounds")
        ax.axhline(-1.0, color="0.4", ls=":")
        ax.set_ylabel(f"a_{name}")
    finish(fig, axes)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{mode}: adaptive parameters actually applied")
    for i, axis in enumerate(AXIS_NAMES):
        ax = axes[i]
        ax.step(t, data[f"gain_{axis}"], where="post", label="Applied gain")
        ax.axhline(CP_GAIN_NOMINAL[i], ls="--", color="0.4", label="Nominal gain")
        gain_pad = 0.05 * (CP_GAIN_MAX[i] - CP_GAIN_MIN[i])
        ax.set_ylim(CP_GAIN_MIN[i] - gain_pad, CP_GAIN_MAX[i] + gain_pad)
        ax.set_ylabel(f"K_{axis}")
    ax = axes[2]
    ax.plot(t, 1000.0 * data["requested_height_m"], alpha=0.5, label="Requested height")
    ax.step(t, 1000.0 * data["swing_height_m"], where="post", label="Applied height")
    ax.scatter(t[height_update], 1000.0 * data["swing_height_m"][height_update], s=10, label="Height update allowed")
    ax.scatter(t[swing], 1000.0 * data["swing_height_m"][swing], s=24, marker="x", label="SSP entry")
    ax.axhline(1000.0 * SWING_HEIGHT_NOMINAL, ls="--", color="0.4", label="Nominal height")
    ax.set_ylabel("Swing height (mm)")
    height_pad_mm = 50.0 * (SWING_HEIGHT_MAX - SWING_HEIGHT_MIN)
    ax.set_ylim(1000.0 * SWING_HEIGHT_MIN - height_pad_mm,
                1000.0 * SWING_HEIGHT_MAX + height_pad_mm)
    finish(fig, axes)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"{mode}: applied CP gain change per control tick")
    for i, axis in enumerate(AXIS_NAMES):
        axes[i].plot(t, data[f"gain_delta_{axis}"], label=f"Delta K_{axis}")
        axes[i].set_ylabel(f"Delta K_{axis}")
    axes[2].plot(t, data["gain_rate_l2"], label="Gain rate L2")
    axes[2].set_ylabel("Squared gain change")
    finish(fig, axes)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle(f"{mode}: applied swing height change per control tick")
    delta_mm = 1000.0 * data["height_delta_m"]
    axes[0].plot(t, delta_mm, label="Applied height change")
    axes[0].scatter(t[swing], delta_mm[swing], s=20, marker="x", label="SSP entry")
    axes[0].set_ylabel("Delta h (mm/tick)")
    axes[1].step(t, height_update.astype(float), where="post", label="Height update allowed")
    axes[1].set_yticks([0, 1])
    axes[1].set_ylabel("Update allowed")
    finish(fig, axes)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle(f"{mode}: Capture Point correction")
    for ax, axis in zip(axes, AXIS_NAMES):
        ax.plot(t, 1000.0 * data[f"cp_raw_{axis}_m"], alpha=0.5, label="Raw CP correction")
        ax.plot(t, 1000.0 * data[f"cp_limited_{axis}_m"], label="After dead zone + limit")
        ax.plot(t, 1000.0 * data[f"cp_landing_offset_{axis}_m"], "--", label="Stored landing offset")
        ax.set_ylabel(f"Correction {axis} (mm)")
    finish(fig, axes)
    # Additional figure: actual timing decisions, not just Actor output.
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


class DiagnosticVecEnv(RslRlVecEnvWrapper):
    """Intercept the existing rollout/evaluation transition without changing it.

    In RSL-RL 5.4.2, PPO.act(obs) sets the Gaussian distribution, then the
    runner immediately calls env.step(actions). Read those exact distribution
    values before stepping; never call the Actor again for logging.
    """

    def __init__(self, env, clip_actions=None):
        if clip_actions is not None:
            raise ValueError("Diagnostics require raw actions; tanh belongs in AdaptiveAction")
        self.actor = None
        self.rollout_diagnostics = None
        self.evaluation_trace = None
        super().__init__(env, clip_actions=clip_actions)

    def enable_training(self, actor, writer, steps_per_iteration, start_iteration):
        if self.evaluation_trace is not None or self.rollout_diagnostics is not None:
            raise RuntimeError("Diagnostics are already configured")
        self.actor = actor
        self.rollout_diagnostics = RolloutDiagnostics(
            writer, steps_per_iteration, start_iteration,
            self.unwrapped.model_based_manager.config.step_limit,
        )

    def enable_evaluation(self, mode):
        if self.rollout_diagnostics is not None or self.evaluation_trace is not None:
            raise RuntimeError("Diagnostics are already configured")
        self.evaluation_trace = EvaluationTrace(self.unwrapped.step_dt, mode)

    @torch.no_grad()
    def step(self, actions):
        if self.rollout_diagnostics is not None:
            mean = self.actor.output_mean.detach()
            std = self.actor.output_std.detach()
        enabled = self.rollout_diagnostics is not None or self.evaluation_trace is not None
        if enabled:
            term = self.unwrapped.action_manager.get_term("adaptive_action")
            # Read prior applied gains before stepping. Auto-reset may clear
            # term histories, but WalkOutput retains the executed transition.
            previous_gain = term.current_gain.detach().clone()
            previous_height = self.unwrapped.model_based_manager.controller.applied_swing_height.detach().clone()
        result = super().step(actions)
        if self.rollout_diagnostics is not None or self.evaluation_trace is not None:
            output = self.unwrapped.model_based_manager.output
            if output is None:
                raise RuntimeError("Missing executed Model-Based output")
            gain_delta = output.cp_gain - previous_gain
            height_delta = output.swing_height - previous_height
            if self.rollout_diagnostics is not None:
                self.rollout_diagnostics.record(mean, std, actions, output, gain_delta, height_delta)
            else:
                _, reward, dones, extras = result
                self.evaluation_trace.record(actions, output, reward, dones, extras, gain_delta, height_delta)
        return result

    def finish_diagnostics(self):
        if self.evaluation_trace is not None:
            trace = self.evaluation_trace
            self.evaluation_trace = None
            trace.close()
        # Do not log an incomplete rollout as a complete iteration.
        if self.rollout_diagnostics is not None:
            self.rollout_diagnostics.samples.clear()
            self.rollout_diagnostics = None
            self.actor = None
