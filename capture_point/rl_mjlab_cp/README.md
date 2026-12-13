# RL adaptive Capture Point (CP-only v7)

Actor: 22 -> 64 -> 32 -> 2. Critic: 26 -> 128 -> 64 -> 1.
The Actor receives the original 22 channels (DCM error, command, base velocity,
gyro, projected gravity, feet, gait phase and previous requested action).
The Critic receives the same 22 channels plus four actual/reference contact flags.
No separate CoM position or velocity observations. DCM and reward still use CoM data.
One independently sampled target vx in [-0.2, 0.2] m/s per 15 s episode;
smooth startup ramp retained, then constant target until reset.
Gaussian raw actions -> tanh -> CP gain X/Y in [0, 1].
Fixed baseline: swing height 0.010 m, step duration 0.20 s, nominal/minimum step width 0.12 m; fixed CP correction caps X/Y = 0.02/0.02 m.
Rewards: XY CoM velocity tracking (+1, sigma=0.1 m/s), gait contact matching (+0.5), action-rate L2 (-0.005), binary step-width violation (-0.1), binary CP-step-limit violation (-0.1), failure termination (-100).
Action-rate L2 uses both bounded requested actions, with zero cost on the first tick after reset.
Both violation rewards are 0 or 1 before weighting, evaluated each control tick without an adjustment/validity mask or numerical tolerance.
Width is evaluated on the planned candidate after CP saturation but before width clamp; step-limit violation is measured after dead-zone and before saturation (either axis counts once).
No torque or orientation reward; no reward curriculum.
Existing CP diagnostics retain their adjustment mask and event-count tolerance; Episode_Reward logs report the new unmasked binary penalties.
PPO: adaptive LR, initial LR=3e-4, entropy coefficient=0.01, learnable STD clamped to [0.05, 0.5].
Flat plane only; terrain and reward curriculum modules removed. Existing random push configuration unchanged. Run name adaptive_cp_v7.
Train fresh; do not resume earlier experiments (different architecture, observations or task).

    python -m capture_point.rl_mjlab_cp.train --num-envs 1 --max-iterations 1
    python -m capture_point.rl_mjlab_cp.train --num-envs 8 --max-iterations 10
    python -m capture_point.rl_mjlab_cp.train --num-envs 512 --max-iterations 300

Export a specified new checkpoint with the schema-7 exporter:

    python -m capture_point.rl_mjlab_cp.export_policy --checkpoint PATH_TO_NEW_CHECKPOINT
