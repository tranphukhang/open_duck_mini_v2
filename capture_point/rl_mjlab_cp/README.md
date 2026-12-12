# RL adaptive Capture Point (CP-only)

Derived from the RL-CP scaffold at eac12aa. No changes to the original RL package.
Actor: 22 -> 64 -> 64 -> 32 -> 2. Critic: 26 -> 128 -> 128 -> 64 -> 1.
Gaussian raw actions -> tanh -> CP gain X/Y in [0, 1].
Fixed baseline: swing height 0.010 m, step duration 0.20 s, minimum step width 0.10 m.
Previous requested action has two components. Step duration reward is removed.
Other rewards, PPO hyperparameters and curriculum configuration are unchanged.
Training: python -m capture_point.rl_mjlab_cp.train --num-envs 512 --max-iterations 300
Smoke test first: python -m capture_point.rl_mjlab_cp.train --num-envs 1 --max-iterations 1
Checkpoint evaluation: python -m capture_point.rl_mjlab_cp.play --checkpoint latest --headless --vx 0.1 --duration 5
Use only new CP-only checkpoints. Export/deploy to be implemented separately.
