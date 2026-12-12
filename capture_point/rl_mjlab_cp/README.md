# RL-CP development scaffold

Copied from rl_mjlab. Only the experiment and run names have changed.
The action/observation interface is still 4D/24D (critic 28D).
Do not train or deploy until the CP-only conversion and tests are complete.
export_policy.py is intentionally not copied: the original exporter targets rl_deploy.
Planned interface: Actor 22 -> 2, Critic 26 -> 1; fixed swing height and step timing.
