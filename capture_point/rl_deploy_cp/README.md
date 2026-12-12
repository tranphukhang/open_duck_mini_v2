# CP-only ONNX deployment (schema 4)

Actor input (1,22), output (1,2), float32. Normalization and tanh are inside
ONNX. Only CP gains are adaptive. Height=10 mm, step=200 ms, DSP=40 ms,
SSP=160 ms, minimum step width=100 mm. Do not use four-action checkpoints.

Export on Ubuntu in the MJLab environment, after training:

    python -m capture_point.rl_mjlab_cp.export_policy --checkpoint latest

CPU smoke checks on Windows (after transferring the exported policy files):

    python -m capture_point.rl_deploy_cp.policy
    python -m capture_point.rl_deploy_cp.adaptive_action
    python -m capture_point.rl_deploy_cp.observations
    python -m capture_point.rl_deploy_cp.run --vx 0.1 --duration 5 --ramp-up 1 --ramp-down 1 --no-gui --no-plot

Comparison with baseline (same ramps):

    python -m capture_point.rl_deploy_cp.run --vx 0.2 --duration 15 --ramp-up 1 --ramp-down 1
    python -m capture_point.model_based.run --vx 0.2 --duration 15 --ramp-up 1 --ramp-down 1

The generated folder contains no trained policy. Export creates actor.onnx and
metadata.json. The observation smoke test is not cross-backend parity; ONNX
export compares Torch and ORT outputs on real MJLab observations.
