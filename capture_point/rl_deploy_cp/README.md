# CP-only ONNX deployment (schema 7, adaptive_cp_v7)

Input (1,22), output (1,2), float32. Normalization and tanh are inside ONNX.
Only CP gains are adaptive. Height=10 mm, step=200 ms, DSP=40 ms, SSP=160 ms,
nominal/minimum step width=120 mm; CP correction caps X/Y=20/20 mm.
Separate CoM position and velocity observations removed.
Schemas 4, 5 and 6 are intentionally rejected; their files are not deleted.
The tensor/metadata format remains schema 7, but the v7 controller rejects
policies with old CP correction caps. Train a fresh v7 checkpoint before export.
Select the v7 checkpoint explicitly: schema 7 alone cannot distinguish the v6/v7 reward or nominal-width training configuration.

Export on Ubuntu in the MJLab environment (use explicit new checkpoint):

    python -m capture_point.rl_mjlab_cp.export_policy --checkpoint PATH_TO_NEW_CHECKPOINT

Default policy folder: policies/adaptive_cp_v7. Override with --policy-dir.
CPU smoke checks on Windows:

    python -m capture_point.rl_deploy_cp.policy
    python -m capture_point.rl_deploy_cp.adaptive_action
    python -m capture_point.rl_deploy_cp.observations
    python -m capture_point.rl_deploy_cp.run --vx 0.1 --duration 5 --no-gui --no-plot

Compare against the shared Model-based baseline (minimum width 120 mm):

    python -m capture_point.model_based.run --vx 0.1 --duration 15
    python -m capture_point.rl_deploy_cp.run --vx 0.1 --duration 15

ONNX export checks Torch/ORT parity on MJLab observations; the standalone
observation smoke test is not a cross-backend rollout parity test.
