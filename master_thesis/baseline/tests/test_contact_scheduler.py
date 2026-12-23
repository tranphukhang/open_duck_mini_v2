# Run tests and display plots:
# python -m master_thesis.baseline.tests.test_contact_scheduler
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_contact_scheduler --no-plot

import argparse
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler


def gait_targets(cfg):
    return torch.tensor([
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ], device=cfg.device, dtype=cfg.dtype)


def check(actual, expected):
    torch.testing.assert_close(actual, expected)


def test_walking(cfg):
    s = ContactScheduler(cfg, num_envs=6)
    targets = gait_targets(cfg)
    false = torch.zeros(6, dtype=torch.bool, device=cfg.device)

    S = cfg.default_step_ticks
    D = cfg.default_dsp_ticks
    first = torch.tensor([1, 1, 0, 1, 1, 1], device=cfg.device)

    for k in range(3 * S):
        s.update(targets, false, false)
        phase = s.current()

        step = k // S
        tick = k % S
        swing = first if step % 2 == 0 else 1 - first

        assert (phase['mode'] == s.WALK).all()
        assert (phase['local_tick'] == tick).all()
        assert (phase['step_index'] == step).all()
        assert (phase['dsp'] == (tick < D)).all()
        assert (phase['ssp'] == (tick >= D)).all()
        check(phase['swing'], swing)

        contacts = torch.ones(
            (6, 2), dtype=torch.bool, device=cfg.device
        )
        if tick >= D:
            contacts[torch.arange(6, device=cfg.device), swing] = False

        check(phase['contact'], contacts)
        assert (phase['step_finished'] == (k > 0 and tick == 0)).all()
        s.advance()

    print('PASS: six gait sequences, DSP, SSP, step events')


def test_stop_and_preview(cfg):
    v = VelocityCommand(cfg, num_envs=6)
    s = ContactScheduler(cfg, num_envs=6)

    targets = gait_targets(cfg)
    S = cfg.default_step_ticks
    T = cfg.ramp_ticks

    request_tick = 3 * S + 3
    ramp_end = request_tick + T
    closing_start = ((ramp_end + S - 1) // S) * S
    stand_tick = closing_start + cfg.closing_steps * S
    end_tick = stand_tick + S

    history = []
    predicted = None

    for k in range(end_tick + 1):
        target = targets if k < request_tick else torch.zeros_like(targets)
        v.set_target(target)
        requested, stopped = v.stop_signals()
        s.update(v.target, requested, stopped)
        phase = s.current()

        # Check the three operating modes.
        expected_mode = (
            s.WALK if k < request_tick else
            s.STOPPING if k < stand_tick else s.STAND
        )
        assert (phase['mode'] == expected_mode).all()

        in_closing = closing_start <= k < stand_tick
        assert (phase['closing_step'] == in_closing).all()

        if k >= stand_tick:
            assert phase['contact'].all()
            assert (phase['swing'] == -1).all()
            assert not phase['ssp'].any()

        # Preview at the instant the stop is requested.
        if k == request_tick:
            H = end_tick - k
            offsets = torch.arange(H + 1, device=cfg.device)
            future_stopped = requested[:, None] & (
                v.elapsed[:, None] + offsets[None, :] >= T
            )

            before = s.current()
            predicted = s.preview(H, v.target, requested, future_stopped)
            after = s.current()

            for name in before:
                check(before[name], after[name])

        # Compare predicted phases with actual scheduler execution.
        if predicted is not None:
            h = k - request_tick
            for name in phase:
                check(phase[name], predicted[name][:, h])

        history.append(phase['contact'].cpu().clone())
        s.advance()
        v.advance()

    print('PASS: ramp to stop, closing step, stand, non-mutating preview')
    print(f'Stop request: {request_tick * cfg.control_dt:.2f} s')
    print(f'Closing step: {closing_start * cfg.control_dt:.2f} s')
    print(f'Stand: {stand_tick * cfg.control_dt:.2f} s')

    return torch.stack(history), request_tick, stand_tick


def test_variable_timing_and_reset(cfg):
    s = ContactScheduler(cfg, num_envs=3)
    targets = gait_targets(cfg)[:3]
    false = torch.zeros(3, dtype=torch.bool, device=cfg.device)

    first = torch.tensor([9, 10, 11], device=cfg.device)
    second = torch.tensor([11, 9, 10], device=cfg.device)

    s.update(targets, false, false, proposed_step_ticks=first)
    check(s.current()['step_ticks'], first)

    for k in range(1, 12):
        s.advance()
        s.update(targets, false, false, proposed_step_ticks=second)

        expected = torch.where(k >= first, second, first)
        check(s.current()['step_ticks'], expected)

    before = s.current()
    s.reset(env_ids=[1])
    after = s.current()

    assert after['mode'][1] == s.STAND
    assert after['contact'][1].all()

    for name in before:
        check(before[name][0], after[name][0])
        check(before[name][2], after[name][2])

    print('PASS: variable step timing and partial reset')


def plot_contacts(cfg, history, request_tick, stand_tick):
    import matplotlib.pyplot as plt

    contacts = history.numpy()
    time = torch.arange(len(history)).numpy() * cfg.control_dt
    names = [
        'Forward', 'Backward', 'Side left',
        'Side right', 'Yaw left', 'Yaw right'
    ]

    fig, axs = plt.subplots(3, 2, figsize=(12, 8), sharex=True)

    for i, ax in enumerate(axs.flat):
        left = contacts[:, i, 0].astype(float)
        right = contacts[:, i, 1].astype(float)

        ax.step(time, left + 1.5, where='post', label='Left')
        ax.step(time, right, where='post', label='Right')

        ax.axvspan(request_tick * cfg.control_dt,
                   stand_tick * cfg.control_dt,
                   color='orange', alpha=0.15, label='Stopping')
        ax.axvspan(stand_tick * cfg.control_dt,
                   time[-1], color='green', alpha=0.12, label='Stand')

        ax.set_title(names[i])
        ax.set_yticks([0, 1, 1.5, 2.5])
        ax.set_yticklabels(['R off', 'R on', 'L off', 'L on'])
        ax.set_ylim(-0.15, 2.7)
        ax.grid(True, alpha=0.25)
        ax.legend(loc='upper right', fontsize=8)

    for ax in axs[-1]:
        ax.set_xlabel('Time [s]')

    fig.suptitle('Contact schedule: WALK - STOPPING - STAND')
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    cfg = BaselineConfig()
    test_walking(cfg)
    history, request, stand = test_stop_and_preview(cfg)
    test_variable_timing_and_reset(cfg)
    print('ALL CONTACT SCHEDULER TESTS PASSED')

    if not args.no_plot:
        plot_contacts(cfg, history, request, stand)


if __name__ == '__main__':
    main()