# CP-only ONNX deployment (schema 6, adaptive_cp_v4)

Input (1,26), output (1,2), float32. Normalization and tanh are inside ONNX.
Only CP gains are adaptive. Height=10 mm, step=200 ms, DSP=40 ms, SSP=160 ms,
minimum step width=120 mm. Appended observations: measured world-XY CoM velocity and actual CoM XY relative to scheduled support (SSP stance foot, DSP mean of both measured feet).
Old schema-4 and schema-5 policies are intentionally rejected; their files are not deleted.

Export on Ubuntu in the MJLab environment (use explicit new checkpoint):

    python -m capture_point.rl_mjlab_cp.export_policy --checkpoint PATH_TO_NEW_CHECKPOINT

Default policy folder: policies/adaptive_cp_v4. Override with --policy-dir.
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
