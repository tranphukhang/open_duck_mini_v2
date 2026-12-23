# Run tests and display plots:
# python -m master_thesis.baseline.tests.test_velocity_command
#
# Run tests without plots:
# python -m master_thesis.baseline.tests.test_velocity_command --no-plot

import argparse
import torch

from ..config import BaselineConfig
from ..velocity_command import VelocityCommand


def check(actual, expected):
    torch.testing.assert_close(actual, expected)


def test_ramp_and_preview(cfg):
    cmd = VelocityCommand(cfg, num_envs=6)
    T = cfg.ramp_ticks
    assert T > 0

    targets = torch.tensor([
        [ 0.04,  0.00,  0.00],
        [-0.04,  0.00,  0.00],
        [ 0.00,  0.04,  0.00],
        [ 0.00, -0.04,  0.00],
        [ 0.00,  0.00,  0.60],
        [ 0.00,  0.00, -0.60],
    ], device=cfg.device, dtype=cfg.dtype)

    cmd.set_target(targets)
    preview = cmd.preview(2 * T)
    assert preview.shape == (6, 2 * T + 1, 3)

    for k in range(2 * T + 1):
        # Repeated commands must not restart the ramp.
        cmd.set_target(targets)
        expected = min(k / T, 1.0) * targets
        check(cmd.current(), expected)
        check(cmd.current(), preview[:, k])
        cmd.advance()

    print("PASS: ramp, preview, repeated command, batch of six gaits")
    return targets


def test_retarget_and_reset(cfg):
    cmd = VelocityCommand(cfg, num_envs=2)
    T = cfg.ramp_ticks

    targets = torch.tensor([
        [0.04, 0.0, 0.0],
        [0.0, 0.04, 0.0],
    ], device=cfg.device, dtype=cfg.dtype)

    cmd.set_target(targets)
    for _ in range(T // 2):
        cmd.advance()

    before = cmd.current().clone()
    changed = -targets[:1]

    # Change only environment 0 during its ramp.
    cmd.set_target(changed, env_ids=[0])
    check(cmd.current(), before)

    for _ in range(T):
        cmd.advance()

    check(cmd.current()[0], changed[0])
    check(cmd.current()[1], targets[1])

    # Reset only environment 0.
    cmd.reset(env_ids=[0])
    check(cmd.current()[0], torch.zeros_like(targets[0]))
    check(cmd.current()[1], targets[1])

    print("PASS: retarget continuity and partial reset")


def test_stop(cfg):
    cmd = VelocityCommand(cfg, num_envs=2)
    T = cfg.ramp_ticks
    targets = torch.tensor([
        [0.04, 0.0, 0.0],
        [0.0, 0.04, 0.0],
    ], device=cfg.device, dtype=cfg.dtype)

    cmd.set_target(targets)
    for _ in range(T):
        cmd.advance()

    cmd.set_target([[0.0, 0.0, 0.0]], env_ids=[0])

    for k in range(T + 1):
        requested, stopped = cmd.stop_signals()
        assert requested.tolist() == [True, False]
        assert stopped.tolist() == [k == T, False]

        check(cmd.current()[0], (1.0 - k / T) * targets[0])
        check(cmd.current()[1], targets[1])

        if k < T:
            cmd.advance()

    print("PASS: stop ramp and stop signals")


def plot_velocity_commands(cfg, targets):
    import matplotlib.pyplot as plt

    cmd = VelocityCommand(cfg, num_envs=6)
    T = cfg.ramp_ticks
    dt = cfg.control_dt

    time = [-dt]
    raw = [torch.zeros_like(targets).cpu()]
    ref = [torch.zeros_like(targets).cpu()]

    for k in range(5 * T + 1):
        if k < 2 * T:
            target = targets
        elif k < 4 * T:
            target = 1.5 * targets
        else:
            target = torch.zeros_like(targets)

        cmd.set_target(target)
        time.append(k * dt)
        raw.append(target.cpu().clone())
        ref.append(cmd.current().cpu().clone())
        cmd.advance()

    raw = torch.stack(raw).numpy()
    ref = torch.stack(ref).numpy()

    names = [
        "Forward", "Backward", "Side left",
        "Side right", "Yaw left", "Yaw right"
    ]
    axes = [0, 0, 1, 1, 2, 2]

    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for i, ax in enumerate(axs.flat):
        component = axes[i]
        ax.step(time, raw[:, i, component], where="post",
                linestyle="--", label="Command")
        ax.plot(time, ref[:, i, component], label="Reference")
        ax.set_title(names[i])
        ax.set_ylabel("m/s" if component < 2 else "rad/s")
        ax.grid(True, alpha=0.3)
        ax.legend()

    for ax in axs[-1]:
        ax.set_xlabel("Time [s]")

    fig.suptitle("Velocity command - R4 ramp")
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    cfg = BaselineConfig()
    targets = test_ramp_and_preview(cfg)
    test_retarget_and_reset(cfg)
    test_stop(cfg)
    print("ALL VELOCITY COMMAND TESTS PASSED")

    if not args.no_plot:
        plot_velocity_commands(cfg, targets)


if __name__ == "__main__":
    main()