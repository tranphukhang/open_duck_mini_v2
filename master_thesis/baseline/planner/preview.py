import torch


def _smooth(s):
    s = s.clamp(0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def nominal_pose_preview(planner, velocity_preview):
    """Integrate all nominal poses at once using the original midpoint rule."""
    dt = planner.cfg.control_dt
    v0 = velocity_preview[:, :-1]
    v1 = velocity_preview[:, 1:]
    dyaw = 0.5 * dt * (v0[..., 2] + v1[..., 2])
    yaw_end = planner.yaw[:, None] + torch.cumsum(dyaw, dim=1)
    yaw_start = torch.cat([planner.yaw[:, None], yaw_end[:, :-1]], dim=1)
    yaw_mid = yaw_start + dt * (3.0 * v0[..., 2] + v1[..., 2]) / 8.0
    delta_body = 0.5 * dt * (v0[..., :2] + v1[..., :2])
    delta_world = planner.footstep.rotate_xy(delta_body, yaw_mid)
    center_end = planner.center_xy[:, None, :] + torch.cumsum(delta_world, dim=1)
    return (
        torch.cat([planner.center_xy[:, None, :], center_end], dim=1),
        torch.cat([planner.yaw[:, None], yaw_end], dim=1),
    )


def contact_phase_preview(planner, H, phase, stop_requested, stopped_preview):
    """Predict phases directly from step boundaries, not a loop over ticks."""
    cfg = planner.cfg
    S, D = cfg.default_step_ticks, cfg.default_dsp_ticks
    times = torch.arange(H + 1, device=planner.device)[None, :]

    active0 = phase['mode'] != planner.scheduler.STAND
    remaining = phase['step_ticks'] - phase['local_tick']
    closing_remaining = planner.scheduler.closing_remaining
    already_closing = active0 & (closing_remaining > 0)

    # First future boundary at which the stop ramp has completed.
    far = torch.full_like(remaining, 10**9)
    ramp_end = torch.where(stopped_preview, times, far[:, None]).amin(dim=1)
    extra = (ramp_end - remaining).clamp_min(0)
    close_boundary = remaining + ((extra + S - 1) // S) * S

    pending_stop = active0 & stop_requested & ~already_closing
    close_start = torch.where(already_closing, torch.zeros_like(remaining),
                              torch.where(pending_stop, close_boundary, far))
    stop_at = torch.where(
        already_closing, remaining + (closing_remaining - 1) * S,
        torch.where(pending_stop, close_boundary + cfg.closing_steps * S, far)
    )

    # Relative step number and phase time.
    after = times - remaining[:, None]
    step_offset = torch.where(after >= 0, 1 + after.clamp_min(0) // S,
                              torch.zeros_like(after))
    local = torch.where(after >= 0, after.clamp_min(0) % S,
                        phase['local_tick'][:, None] + times)
    active = active0[:, None] & (times < stop_at[:, None])

    # Future uncommitted steps use the default duration.
    duration = torch.where(step_offset == 0, phase['step_ticks'][:, None], S)
    # Standing keeps the duration of the previous step.
    stand_duration = torch.where(
        ~active0 | (already_closing & (closing_remaining == 1)),
        phase['step_ticks'], torch.full_like(remaining, S)
    )
    duration = torch.where(active, duration, stand_duration[:, None])
    nominal_swing = (phase['swing'].clamp(0, 1)[:, None] + step_offset) % 2
    local = torch.where(active, local, torch.zeros_like(local))
    swing = torch.where(active, nominal_swing, -torch.ones_like(nominal_swing))
    stance = torch.where(active, 1 - nominal_swing, -torch.ones_like(nominal_swing))
    dsp = active & (local < D)
    ssp = active & ~dsp
    contact = torch.stack([~ssp | (swing != 0), ~ssp | (swing != 1)], dim=-1)
    closing = active & (times >= close_start[:, None]) & stop_requested[:, None]
    finished = active0[:, None] & (after >= 0) & ((after % S) == 0) & (times <= stop_at[:, None])

    result = {
        'mode': torch.where(active, phase['mode'][:, None], planner.scheduler.STAND),
        'step_index': torch.where(active, phase['step_index'][:, None] + step_offset, -1),
        'local_tick': local,
        'step_ticks': duration,
        'dsp': dsp,
        'ssp': ssp,
        'contact': contact,
        'stance': stance,
        'swing': swing,
        'swing_progress': (local - D).clamp_min(0).to(planner.dtype) / (duration - D).to(planner.dtype),
        'closing_step': closing,
        'step_finished': finished,
    }
    # Tick k has already been evaluated by ContactScheduler.update().
    for name, value in result.items():
        value[:, 0] = phase[name]

    return result, step_offset, nominal_swing, active, remaining, stop_at


def zmp_reference_preview(planner, H, phase, phase_preview, step_offset,
                          nominal_swing, active, remaining, stop_at,
                          center_full, yaw_full):
    """Commit only planned landings at step boundaries; no swing interpolation."""
    cfg = planner.cfg
    S, D, B = (cfg.default_step_ticks, cfg.default_dsp_ticks, cfg.zmp_stop_blend_ticks)
    N = planner.num_envs
    ids = torch.arange(N, device=planner.device)
    times = torch.arange(H+1, device=planner.device)[None, :]
    active0 = phase['mode'] != planner.scheduler.STAND
    current_swing = phase['swing'].clamp(0, 1)
    max_index = center_full.shape[1] - 1
    foot_ids = torch.arange(2, device=planner.device)[None, :]

    # Current committed feet and the already latched landing of this step.
    feet_xy = planner.swing.feet_pos[:, :, :2].clone()
    feet_yaw = planner.swing.feet_yaw.clone()
    land_xy = planner.swing.land_pos[:, :2]
    land_yaw = planner.swing.land_yaw
    old_swing = current_swing
    offset = planner.zmp.delta[None, :]

    def anchors():
        delta = torch.stack([-offset * torch.sin(feet_yaw),
                              offset * torch.cos(feet_yaw)], dim=-1)
        return feet_xy + delta

    step_anchors = [anchors()]
    future_steps = (H + S - 1) // S

    for j in range(1, future_steps + 1):
        # Complete the preceding step at its boundary.
        start = remaining + (j - 1) * S
        commit = active0 & (start <= stop_at)
        mask = commit[:, None] & (foot_ids == old_swing[:, None])
        feet_xy = torch.where(mask[..., None], land_xy[:, None, :], feet_xy)
        feet_yaw = torch.where(mask, land_yaw[:, None], feet_yaw)
        step_anchors.append(anchors())

        # Future landing pose from the integral at the next touchdown.
        # All future RL actions are zero, just like the original preview.
        old_swing = (current_swing + j) % 2
        end = (start + S).clamp(max=max_index)
        land_yaw = yaw_full[ids, end]
        home_offset = planner.footstep.home_offsets_xy[ids, old_swing]
        land_xy = center_full[ids, end] + planner.footstep.rotate_xy(home_offset, land_yaw)

    # Get both contact anchors for every predicted tick.
    by_step = torch.stack(step_anchors, dim=1)
    anchors_at_tick = by_step[ids[:, None], step_offset]
    swing_anchor = torch.gather(
        anchors_at_tick, 2, nominal_swing[..., None, None].expand(-1, -1, 1, 2)
    ).squeeze(2)
    stance_anchor = torch.gather(
        anchors_at_tick, 2, (1-nominal_swing)[..., None, None].expand(-1, -1, 1, 2)
    ).squeeze(2)

    # Current DSP source was latched by the actual ZMP generator.
    # In future steps the swing foot was the previous stance foot.
    dsp_from = torch.where(
        (step_offset == 0)[..., None], planner.zmp.dsp_start[:, None, :], swing_anchor
    )
    alpha = _smooth(phase_preview['local_tick'].to(planner.dtype) / D)
    walking = dsp_from + alpha[..., None] * (stance_anchor - dsp_from)

    # At final touchdown, blend from the last stance anchor to the midpoint.
    stop_step = (1 + ((stop_at - remaining).clamp_min(0) // S)).clamp(max=future_steps)
    last_stance = (current_swing + stop_step) % 2
    future_stop_start = by_step[ids, stop_step, last_stance]
    stop_from = torch.where(active0[:, None], future_stop_start, planner.zmp.stop_start)
    stop_elapsed = torch.where(active0[:, None], times - stop_at[:, None],
                               planner.zmp.stop_tick[:, None] + times)
    beta = _smooth(stop_elapsed.to(planner.dtype) / B)
    midpoint = anchors_at_tick.mean(dim=2)
    standing = stop_from[:, None, :] + beta[..., None] * (midpoint - stop_from[:, None, :])

    result = torch.where(active[..., None], walking, standing)
    result[:, 0] = planner.zmp.current()
    return result


def predict_preview(planner, H, velocity_preview, stop_requested,
                    stopped_preview, phase):
    """Read-only vectorized planning preview, k through k+H."""
    center_full, yaw_full = nominal_pose_preview(planner, velocity_preview)
    phases, step_offset, nominal_swing, active, remaining, stop_at = contact_phase_preview(
        planner, H, phase, stop_requested, stopped_preview
    )
    zmp = zmp_reference_preview(
        planner, H, phase, phases, step_offset, nominal_swing, active,
        remaining, stop_at, center_full, yaw_full
    )
    yaw = yaw_full[:, :H+1]
    vxy = planner.footstep.rotate_xy(velocity_preview[:, :H+1, :2], yaw)
    return {
        'phase_preview': phases,
        'zmp_preview': zmp,
        'velocity_xy_preview': vxy,
        'center_xy_preview': center_full[:, :H+1],
        'yaw_preview': yaw,
    }