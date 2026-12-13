# RL adaptive Capture Point (CP-only v4)

Actor: 26 -> 64 -> 32 -> 2. Critic: 30 -> 128 -> 64 -> 1.
The Actor receives the previous 24 channels plus actual CoM XY relative to scheduled support (SSP stance foot, DSP mean of both measured feet), in world-parallel axes.
The Critic receives the same 26 channels plus four actual/reference contact flags.
Gaussian raw actions -> tanh -> CP gain X/Y in [0, 1].
Fixed baseline: swing height 0.010 m, step duration 0.20 s, minimum step width 0.12 m.
Rewards: XY CoM velocity tracking (+1, sigma=0.1 m/s), gait contact matching (+0.5), failure termination (-100).
No action-rate, torque, orientation or CP-constraint reward; no reward curriculum.
Action rate, torque, angular velocity and CP violations remain diagnostics only.
PPO: adaptive LR, initial LR=3e-4, entropy coefficient=0.01, learnable STD clamped to [0.05, 0.5].
Flat plane only; terrain and reward curriculum modules removed. Existing random push configuration unchanged. Run name adaptive_cp_v4.
Train fresh; previous 22D/26D and 24D/28D checkpoints are incompatible.

    python -m capture_point.rl_mjlab_cp.train --num-envs 1 --max-iterations 1
    python -m capture_point.rl_mjlab_cp.train --num-envs 8 --max-iterations 10
    python -m capture_point.rl_mjlab_cp.train --num-envs 512 --max-iterations 300

Export a specified new checkpoint with the schema-6 exporter:

    python -m capture_point.rl_mjlab_cp.export_policy --checkpoint PATH_TO_NEW_CHECKPOINT
