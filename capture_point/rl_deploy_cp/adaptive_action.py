"""Schema-5 CP-only ONNX mapping. The network output is already tanh-bounded."""
from __future__ import annotations
import argparse
import numpy as np


class AdaptiveActionMapper:
    def __init__(self, metadata):
        if metadata["schema_version"] != 5:
            raise ValueError("Expected schema 5 (24D observation, 2D action)")
        cfg = metadata["action_mapping"]
        if cfg["order"] != ["cp_gain_x", "cp_gain_y"]:
            raise ValueError("Unexpected CP gain action order")
        if metadata["model"]["tanh_in_graph"] is not True:
            raise ValueError("Expected tanh in ONNX graph")
        self.lower = np.asarray(cfg["lower"], dtype=np.float32)
        self.upper = np.asarray(cfg["upper"], dtype=np.float32)
        self.nominal = np.asarray(cfg["nominal"], dtype=np.float32)
        for x in (self.lower, self.upper, self.nominal):
            if x.shape != (2,) or not np.isfinite(x).all():
                raise ValueError("Invalid 2D gain metadata")
        if (np.any(self.upper <= self.lower) or np.any(self.lower < 0)
                or np.any(self.nominal < self.lower) or np.any(self.nominal > self.upper)):
            raise ValueError("Invalid CP gain bounds")
        self.reset_action = self.validate(cfg["reset_previous_action"])
        np.testing.assert_allclose(self.parameters(self.reset_action)[0], self.nominal,
                                   atol=1e-7, rtol=0)

    def validate(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape == (2,):
            a = a.reshape(1, 2)
        if a.shape != (1, 2) or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0+1e-6):
            raise ValueError("Expected finite bounded action (1,2) in [-1,1]")
        return np.ascontiguousarray(np.clip(a, -1.0, 1.0), dtype=np.float32)

    def parameters(self, action):
        a = self.validate(action)
        return self.lower + np.float32(0.5)*(a+np.float32(1.0))*(self.upper-self.lower)

    def map(self, action):
        return self.parameters(action)


def main():
    from .policy import OnnxPolicy, DEFAULT_POLICY_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()
    mapper = AdaptiveActionMapper(OnnxPolicy(args.policy_dir).metadata)
    for name, action, expected in (
        ("minimum", [-1,-1], mapper.lower),
        ("midpoint", [0,0], (mapper.lower+mapper.upper)/2),
        ("maximum", [1,1], mapper.upper),
        ("reset", mapper.reset_action, mapper.nominal),
    ):
        p = mapper.parameters(action)[0]
        np.testing.assert_allclose(p, expected, atol=1e-7, rtol=0)
        print(f"{name}: Kx={p[0]:.6f} Ky={p[1]:.6f}")
    print("PASS: CP-only bounded action mapping")


if __name__ == "__main__":
    main()
