"""Standalone CPU inference for the exported Open Duck Mini Actor.

Input: raw observation (1, 24), float32.
Output: requested action (1, 3), already tanh-bounded.
No MJLab, RSL-RL, or PyTorch dependency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


DEFAULT_POLICY_DIR = Path(__file__).resolve().parent / "policies"


class OnnxPolicy:
    def __init__(self, policy_dir=DEFAULT_POLICY_DIR):
        self.policy_dir = Path(policy_dir).expanduser().resolve()
        self.metadata = json.loads(
            (self.policy_dir / "metadata.json").read_text(encoding="utf-8")
        )
        model = self.metadata["model"]
        if self.metadata["schema_version"] != 1:
            raise ValueError("Unsupported policy metadata schema.")
        if not all(model[k] is True for k in (
            "deterministic", "normalization_in_graph", "tanh_in_graph"
        )):
            raise ValueError("Expected deterministic Actor with normalization and tanh.")
        if model["input"]["shape"] != [1, 24] or model["output"]["shape"] != [1, 3]:
            raise ValueError("Unexpected Actor dimensions.")
        self.model_path = self.policy_dir / model["filename"]
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        if digest != model["sha256"]:
            raise ValueError("ONNX SHA-256 mismatch: verify actor.onnx and metadata.json.")
        self.input_name = model["input"]["name"]
        self.output_name = model["output"]["name"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        for ports, name, shape in (
            (inputs, self.input_name, [1, 24]),
            (outputs, self.output_name, [1, 3]),
        ):
            if len(ports) != 1 or ports[0].name != name or ports[0].shape != shape or ports[0].type != "tensor(float)":
                raise ValueError("ONNX graph input/output contract mismatch.")

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape == (24,):
            x = x.reshape(1, 24)
        if x.shape != (1, 24) or not np.isfinite(x).all():
            raise ValueError("Expected a finite observation with shape (1, 24).")
        y = self.session.run(
            [self.output_name], {self.input_name: np.ascontiguousarray(x)}
        )[0]
        if y.shape != (1, 3) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise RuntimeError("Invalid Actor output.")
        if np.any(np.abs(y) > 1.0 + 1e-6):
            raise RuntimeError("Actor output outside [-1, 1].")
        return y


def main():
    parser = argparse.ArgumentParser(description="Test standalone ONNX Actor on CPU.")
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()
    policy = OnnxPolicy(args.policy_dir)
    # Synthetic input for interface smoke test only; not a robot state.
    obs = np.zeros((1, 24), dtype=np.float32)
    obs[0, 11] = -1.0  # projected gravity z
    obs[0, 19] = 1.0   # cos(gait phase)
    obs[0, 20:23] = policy.metadata["action_mapping"]["reset_previous_action"]
    obs[0, 23] = policy.metadata["action_mapping"]["nominal"][2]
    action = policy(obs)
    repeated = policy(obs)
    np.testing.assert_allclose(action, repeated, atol=1e-7, rtol=0)
    print(f"Model: {policy.model_path}")
    print(f"ONNX Runtime: {ort.__version__}")
    print(f"Providers: {policy.session.get_providers()}")
    print("SHA-256: PASS")
    print(f"Input: {obs.shape} {obs.dtype}")
    print(f"Output: {action.shape} {action.dtype}")
    print(f"Bounded action (synthetic observation): {action[0]}")
    print("PASS: standalone deterministic ONNX CPU inference.")
    print("No additional tanh is required.")


if __name__ == "__main__":
    main()
