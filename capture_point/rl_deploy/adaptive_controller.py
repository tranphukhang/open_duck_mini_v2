"""Single-robot ONNX + WalkController bridge, independent of MJLab.

The caller owns physics and actuators. reset() follows the physical reset;
step() prepares and consumes exactly one model-based tick. It returns the
original WalkOutput, so existing plotting/visualization can be reused.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from .policy import OnnxPolicy, DEFAULT_POLICY_DIR
from .observations import ObservationBuilder
from .adaptive_action import AdaptiveActionMapper
from ..model_based.walk_controller import WalkConfig, WalkController, JOINT_NAMES


class AdaptiveController:
    def __init__(self, model, policy):
        self.model = model
        self.policy = policy
        meta = policy.metadata
        values = dict(meta['control']['walk_config'])
        for key in ('step_gain', 'step_deadzone', 'step_limit'):
            values[key] = tuple(values[key])
        self.config = WalkConfig(**values)
        self.dt = self.config.dt
        self.physics_dt = float(model.opt.timestep)
        self.nsub = int(meta['control']['decimation'])
        if self.nsub < 1 or not math.isclose(self.dt, meta['control']['dt_s'], abs_tol=1e-10, rel_tol=0):
            raise ValueError('Control timestep does not match policy metadata.')
        if not math.isclose(self.physics_dt, meta['control']['physics_dt_s'], abs_tol=1e-10, rel_tol=0) or not math.isclose(self.nsub*self.physics_dt, self.dt, abs_tol=1e-10, rel_tol=0):
            raise ValueError('Physics timestep/decimation does not match training.')
        self.controller = WalkController(model, num_envs=1, config=self.config, device='cpu')
        self.builder = ObservationBuilder(model, meta)
        self.mapper = AdaptiveActionMapper(meta)
        np.testing.assert_allclose(self.mapper.nominal, [*self.config.step_gain, self.config.swing_height], atol=1e-7, rtol=0)
        self.previous_action = self.builder.initial_previous_action()
        self.last_observation = None
        self.last_action = None
        self.last_requested_parameters = None
        self.last_output = None
        self.initialized = False
        self.tick_count = 0

    @torch.no_grad()
    def reset(self, data):
        # Physical reset and actuator.reset() are the caller's responsibility.
        mujoco.mj_forward(self.model, data)
        self.controller.reset(data)
        self.previous_action = self.builder.initial_previous_action()
        self.last_observation = None
        self.last_action = None
        self.last_requested_parameters = None
        self.last_output = None
        self.tick_count = 0
        self.initialized = True

    @torch.no_grad()
    def step(self, data, vx):
        if not self.initialized:
            raise RuntimeError('Call reset(data) after resetting physics/BAM.')
        vx = float(vx)
        lo, hi = self.policy.metadata['control']['vx_range_m_s']
        if not math.isfinite(vx) or not lo-1e-7 <= vx <= hi+1e-7:
            raise ValueError(f'vx must be in [{lo}, {hi}] m/s.')
        # Refresh positions, cvel and sensors at the *current* qpos/qvel.
        # mj_step can leave derived fields at the preceding integration state.
        mujoco.mj_forward(self.model, data)
        state = self.controller.estimator.update(data)
        if not bool(state.valid.all()):
            raise FloatingPointError('Invalid robot state.')
        self.controller.prepare_from_state(state, [vx, 0.0])
        try:
            obs = self.builder.build(data, state, self.controller, vx, self.previous_action)
            action = self.mapper.validate(self.policy(obs))
            gain, height = self.mapper.map(action)
            out = self.controller.step_prepared(cp_gain=gain, swing_height=height)
            if not bool(out.valid.all()) or not bool(torch.isfinite(out.q_cmd).all()):
                raise FloatingPointError('Invalid model-based output.')
        except Exception:
            # A prepared/partly consumed tick cannot be retried safely.
            self.initialized = False
            raise
        self.last_observation = obs.copy()
        self.last_action = action.copy()
        self.last_requested_parameters = self.mapper.parameters(action).copy()
        self.previous_action = action.copy()
        self.last_output = out
        self.tick_count += 1
        return out


def main():
    """Short headless closed-loop smoke test with the original BAM M5 interface."""
    from ..model_based.actuator_interface import ActuatorInterface
    from ..model_based.run_common import initialize_simulation, adaptive_ramp_duration, smoothstep5

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--policy-dir', type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument('--xml', type=Path, default=root/'xmls'/'scene_flat_terrian_v6.xml')
    parser.add_argument('--vx', type=float, default=0.1)
    parser.add_argument('--duration', type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error('duration must be positive and finite')
    policy = OnnxPolicy(args.policy_dir)
    lo, hi = policy.metadata['control']['vx_range_m_s']
    if not math.isfinite(args.vx) or not lo <= args.vx <= hi:
        parser.error(f'vx must be in [{lo}, {hi}]')
    model = mujoco.MjModel.from_xml_path(str(args.xml.resolve()))
    data = mujoco.MjData(model)
    actuator = ActuatorInterface(model, data, JOINT_NAMES)
    initialize_simulation(model, data)
    actuator.reset()
    adaptive = AdaptiveController(model, policy)
    adaptive.reset(data)
    ramp = adaptive_ramp_duration(args.vx, 0.0, adaptive.config.period_phase)
    n = math.ceil(args.duration / adaptive.dt)
    t0 = float(data.time)
    requested, applied = [], []
    latch_count = 0
    base_id = adaptive.builder.base_id
    min_base_z = math.inf
    max_tilt = 0.0
    print(f'Control dt={adaptive.dt:g} s, physics dt={adaptive.physics_dt:g} s, substeps={adaptive.nsub}')
    print(f'BAM delay={actuator.delay_steps} physics steps; target vx={args.vx:g} m/s; ramp={ramp:g} s')
    for k in range(n):
        vx = args.vx * (smoothstep5(k*adaptive.dt/ramp) if ramp > 0 else 1.0)
        previous = adaptive.previous_action.copy()
        h_before = adaptive.controller.applied_swing_height.detach().cpu().numpy().copy()
        out = adaptive.step(data, vx)
        np.testing.assert_allclose(adaptive.last_observation[:,20:23], previous, atol=1e-7, rtol=0)
        np.testing.assert_allclose(adaptive.last_observation[:,23], h_before, atol=1e-7, rtol=0)
        np.testing.assert_allclose(adaptive.previous_action, adaptive.last_action, atol=1e-7, rtol=0)
        req = adaptive.last_requested_parameters[0]
        h = out.swing_height.detach().cpu().numpy()
        started = bool(out.swing_started[0])
        np.testing.assert_allclose(h, [req[2]] if started else h_before, atol=1e-7, rtol=0)
        latch_count += int(started)
        gain = out.cp_gain[0].detach().cpu().numpy()
        np.testing.assert_allclose(gain, req[:2], atol=1e-7, rtol=0)
        requested.append(req.copy())
        applied.append(np.r_[gain, h])
        actuator.set_position_target(out.q_cmd[0].detach().cpu().numpy())
        for _ in range(adaptive.nsub):
            actuator.update()
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise FloatingPointError('Invalid MuJoCo state.')
        mujoco.mj_forward(model, data)
        min_base_z = min(min_base_z, float(data.xpos[base_id,2]))
        tilt = math.degrees(math.acos(float(np.clip(data.xmat[base_id].reshape(3,3)[2,2], -1, 1))))
        max_tilt = max(max_tilt, tilt)
        if tilt > 60.0:
            raise RuntimeError(f'Robot tilt exceeded 60 deg at t={data.time-t0:.3f} s; rollout stopped.')
    np.testing.assert_allclose(data.time-t0, n*adaptive.dt, atol=1e-8, rtol=0)
    for name, arr in [('Requested', requested), ('Applied', applied)]:
        a = np.asarray(arr)
        print(f'{name} min: {a.min(axis=0)}; max: {a.max(axis=0)} (Kx, Ky, height m)')
    print(f'Completed {n} control ticks; SSP height latches={latch_count}; min base z={min_base_z:.4f} m; max tilt={max_tilt:.2f} deg')
    print('PASS: ONNX + observation + action mapping + WalkController + BAM CPU rollout.')
    print('Smoke test only; not cross-backend equivalence or full walking evaluation.')


if __name__ == '__main__':
    main()
