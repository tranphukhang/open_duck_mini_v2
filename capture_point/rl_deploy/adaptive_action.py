"""Schema-3 bounded action mapping for ONNX CPU deployment.

The first three parameters are continuous; the fourth is integer control ticks.
The actor output is already tanh-bounded. Never apply tanh again.
"""
from __future__ import annotations

import argparse
import math
import numpy as np


class AdaptiveActionMapper:
    def __init__(self, metadata):
        if metadata["schema_version"] != 3:
            raise ValueError("Expected schema 3 (24D observation, 4D action)")
        cfg = metadata["action_mapping"]
        if cfg["order"] != ["cp_gain_x", "cp_gain_y", "swing_height_m", "step_ticks"]:
            raise ValueError("Unexpected action order")
        if metadata["model"]["tanh_in_graph"] is not True:
            raise ValueError("Expected an already tanh-bounded Actor")
        timing = cfg["step_timing"]
        if (timing["unit"] != "control_ticks"
                or timing["rounding"] != "nearest_ties_to_even"
                or timing["update"] != "new_step_boundary_before_footstep_planning"):
            raise ValueError("Unsupported step timing metadata")
        self.dt = float(timing["dt_s"])
        if (not math.isfinite(self.dt) or self.dt <= 0
                or not math.isclose(self.dt, float(metadata["control"]["dt_s"]),
                                    abs_tol=1e-10, rel_tol=0)):
            raise ValueError("Invalid timing control timestep")

        self.lower = np.asarray(cfg["lower"], dtype=np.float32)
        self.upper = np.asarray(cfg["upper"], dtype=np.float32)
        self.nominal = np.asarray(cfg["nominal"], dtype=np.float32)
        for a in (self.lower, self.upper, self.nominal):
            if a.shape != (4,) or not np.isfinite(a).all():
                raise ValueError("Invalid four-parameter metadata")
        if (np.any(self.upper <= self.lower) or np.any(self.nominal < self.lower)
                or np.any(self.nominal > self.upper) or np.any(self.lower[:3] < 0)):
            raise ValueError("Invalid physical parameter bounds")
        ticks = np.array([self.lower[3], self.nominal[3], self.upper[3]])
        if (np.any(ticks != np.rint(ticks)) or ticks[0] < 2
                or 2 * ticks[1] != ticks[0] + ticks[2]):
            raise ValueError("Expected symmetric integer step timing bounds")
        reset = np.asarray(cfg["reset_previous_action"], dtype=np.float32)
        if reset.shape != (4,):
            raise ValueError("Expected 4D reset action")
        self.reset_action = self.validate(reset)
        np.testing.assert_allclose(self.parameters(self.reset_action)[0],
                                   self.nominal, atol=1e-7, rtol=0)

    def validate(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape == (4,):
            a = a.reshape(1, 4)
        if a.shape != (1, 4) or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0 + 1e-6):
            raise ValueError("Expected finite bounded action (1,4) in [-1,1]")
        return np.ascontiguousarray(np.clip(a, -1.0, 1.0), dtype=np.float32)

    def parameters(self, action):
        """Return (1,4) float32 [Kx, Ky, h_m, integer-valued step_ticks]."""
        a = self.validate(action)
        p = self.lower + np.float32(0.5) * (a + np.float32(1.0)) * (self.upper - self.lower)
        # Same operation order and dtype as the Torch training mapper.
        # np.rint and torch.round both use nearest, ties-to-even.
        ticks = np.rint(self.nominal[3] + np.float32(0.5)
                        * (self.upper[3] - self.lower[3]) * a[:, 3])
        p[:, 3] = np.clip(ticks, self.lower[3], self.upper[3])
        return p

    def map(self, action):
        p = self.parameters(action)
        return p[:, :2].copy(), p[:, 2].copy(), p[:, 3].astype(np.int64)


def main():
    from .policy import OnnxPolicy, DEFAULT_POLICY_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()
    mapper = AdaptiveActionMapper(OnnxPolicy(args.policy_dir).metadata)
    for name, action in [("minimum", [-1]*4), ("midpoint", [0]*4),
                         ("maximum", [1]*4), ("reset", mapper.reset_action)]:
        p = mapper.parameters(action)[0]
        print(f"{name:9s}: Kx={p[0]:.6f} Ky={p[1]:.6f} h={1000*p[2]:.3f} mm "
              f"T_step={1000*mapper.dt*p[3]:.1f} ms ({int(p[3])} ticks)")
    np.testing.assert_allclose(mapper.parameters([-1]*4)[0], mapper.lower, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mapper.parameters([1]*4)[0], mapper.upper, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mapper.parameters([0]*4)[0], (mapper.lower+mapper.upper)/2,
                               atol=1e-7, rtol=0)
    # Current schema training range 8..12 includes four exact half-integer ties.
    if tuple(mapper.lower[3:]) == (8,) and tuple(mapper.upper[3:]) == (12,):
        for a, expected in zip([-1, -.75, -.5, -.25, 0, .25, .5, .75, 1],
                               [8, 8, 9, 10, 10, 10, 11, 12, 12]):
            _, _, ticks = mapper.map([0, 0, 0, a])
            assert ticks.dtype == np.int64 and int(ticks[0]) == expected
    print("PASS: 4D bounded action, nominal reset and integer timing (ties-to-even).")


if __name__ == "__main__":
    main()
