"""Map the already tanh-bounded ONNX action to physical parameters."""
from __future__ import annotations

import numpy as np


class AdaptiveActionMapper:
    def __init__(self, metadata):
        cfg = metadata['action_mapping']
        if cfg['order'] != ['cp_gain_x', 'cp_gain_y', 'swing_height_m']:
            raise ValueError('Unexpected action order.')
        if metadata['model']['tanh_in_graph'] is not True:
            raise ValueError('Expected a tanh-bounded ONNX policy.')
        self.lower = np.asarray(cfg['lower'], dtype=np.float32)
        self.upper = np.asarray(cfg['upper'], dtype=np.float32)
        self.nominal = np.asarray(cfg['nominal'], dtype=np.float32)
        self.reset_action = np.asarray(cfg['reset_previous_action'], dtype=np.float32).reshape(1, 3)
        for a in (self.lower, self.upper, self.nominal):
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError('Invalid parameter metadata.')
        if np.any(self.upper <= self.lower) or np.any(self.nominal < self.lower) or np.any(self.nominal > self.upper):
            raise ValueError('Invalid physical parameter bounds.')
        np.testing.assert_allclose(self.parameters(self.reset_action)[0], self.nominal, atol=1e-7, rtol=0)

    def validate(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape == (3,):
            a = a.reshape(1, 3)
        if a.shape != (1, 3) or not np.isfinite(a).all() or np.any(np.abs(a) > 1.0 + 1e-6):
            raise ValueError('Expected finite bounded action (1,3) in [-1,1].')
        # Only guard negligible floating-point overshoot. No second tanh.
        return np.ascontiguousarray(np.clip(a, -1.0, 1.0), dtype=np.float32)

    def parameters(self, action):
        a = self.validate(action)
        return self.lower + np.float32(0.5) * (a + np.float32(1.0)) * (self.upper - self.lower)

    def map(self, action):
        p = self.parameters(action)
        return p[:, :2].copy(), p[:, 2].copy()


def main():
    from .policy import OnnxPolicy
    mapper = AdaptiveActionMapper(OnnxPolicy().metadata)
    for name, action in [('minimum', [-1,-1,-1]), ('midpoint', [0,0,0]), ('maximum', [1,1,1]), ('reset', mapper.reset_action)]:
        p = mapper.parameters(action)[0]
        print(f'{name:9s}: Kx={p[0]:.6f} Ky={p[1]:.6f} h={1000*p[2]:.6f} mm')
    np.testing.assert_allclose(mapper.parameters([-1,-1,-1])[0], mapper.lower, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mapper.parameters([1,1,1])[0], mapper.upper, atol=1e-7, rtol=0)
    np.testing.assert_allclose(mapper.parameters([0,0,0])[0], (mapper.lower+mapper.upper)/2, atol=1e-7, rtol=0)
    print('PASS: bounded action mapping; nominal reset; no second tanh.')


if __name__ == '__main__':
    main()
