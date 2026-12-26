from collections import deque
from importlib.metadata import distribution, PackageNotFoundError
from pathlib import Path
import sys

# Prefer the local BAM 1.2.0 installation for master_thesis.
# This changes the import path only in the current Python process.
_bam_overlay = Path(__file__).resolve().parents[2] / '.bam12_deps'
if (_bam_overlay / 'bam' / '__init__.py').is_file():
    sys.path.insert(0, str(_bam_overlay))

import bam

import mujoco
import numpy as np
import torch

from bam.model import load_model
from bam.mujoco import MujocoController

from .config import BaselineConfig
from .kinematics import RobotKinematics


class ActuatorInterface:
    """CPU MuJoCo/BAM interface for one V8 robot."""

    ANKLE_NAMES = ('L_ankle', 'R_ankle')
    BAM_REQUIRED_VERSION = '1.2.0'

    @classmethod
    def _validate_bam_version(cls):
        """Reject an incompatible or shadowed BAM installation."""
        try:
            dist = distribution('better-actuator-models')
        except PackageNotFoundError as exc:
            raise RuntimeError('BAM is not installed') from exc

        actual_path = Path(bam.__file__).resolve()
        expected_path = Path(
            dist.locate_file('bam/__init__.py')
        ).resolve()

        if dist.version != cls.BAM_REQUIRED_VERSION:
            raise RuntimeError(
                f'Expected BAM {cls.BAM_REQUIRED_VERSION}, '
                f'found {dist.version}. Imported from: {actual_path}'
            )

        if expected_path.is_file() and actual_path != expected_path:
            raise RuntimeError(
                f'Incorrect BAM import path: {actual_path}. '
                f'Expected: {expected_path}'
            )

    def __init__(self, cfg: BaselineConfig, model: mujoco.MjModel,
                 data: mujoco.MjData):
        self._validate_bam_version()
        self.cfg = cfg
        self.model = model
        self.data = data
        self.joint_names = RobotKinematics.JOINT_NAMES
        self.num_joints = len(self.joint_names)
        self.physics_dt = float(model.opt.timestep)

        if not np.isclose(self.physics_dt, cfg.physics_dt, atol=1e-12, rtol=0):
            raise ValueError('MuJoCo physics timestep does not match config')

        # Resolve joint and actuator indices by name, not assumed order.
        self.act_ids = np.asarray([
            model.actuator(name).id for name in self.joint_names
        ], dtype=int)
        self.joint_ids = np.asarray([
            model.joint(name).id for name in self.joint_names
        ], dtype=int)
        self.qpos_ids = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_ids = model.jnt_dofadr[self.joint_ids].copy()
        self._validate_transmission()

        # Configure command transmission delay.
        delay = cfg.actuator_command_delay
        if not np.isfinite(delay) or delay < 0.0:
            raise ValueError('Invalid actuator command delay')
        self.delay_steps = int(round(delay / self.physics_dt))
        if not np.isclose(delay / self.physics_dt, self.delay_steps,
                          atol=1e-8, rtol=0.0):
            raise ValueError('Delay must be an integer number of physics steps')

        self.q_target = np.zeros(self.num_joints, dtype=np.float64)
        self.q_target_delayed = np.zeros_like(self.q_target)
        self.delay_buffer = deque(maxlen=self.delay_steps + 1)

        # Separate firmware gains for hip/knee and ankle servos.
        ankle_mask = np.asarray([
            name in self.ANKLE_NAMES for name in self.joint_names
        ])
        self.group_indices = {
            'main': np.flatnonzero(~ankle_mask),
            'ankle': np.flatnonzero(ankle_mask),
        }
        if len(self.group_indices['main']) != 8 or len(self.group_indices['ankle']) != 2:
            raise ValueError('Expected eight main joints and two ankle joints')

        self.bam_models = {}
        self.bam_controllers = {}
        self.equivalent_kp = np.empty(self.num_joints, dtype=np.float64)
        torque_limits = []

        for group, kp in (('main', cfg.bam_kp_main), ('ankle', cfg.bam_kp_ankle)):
            if not np.isfinite(kp) or kp <= 0.0:
                raise ValueError(f'Invalid firmware Kp for {group}')

            bam_model = load_model(
                motor_name=cfg.bam_motor_name, model=cfg.bam_model_name
            )
            actuator = bam_model.actuator
            actuator.kp = float(kp)
            actuator.vin = float(cfg.bam_voltage)

            # Compute equivalent unsaturated stiffness and motor torque limit.
            kt = float(bam_model.kt.value)
            resistance = float(bam_model.R.value)
            vin = float(actuator.vin)
            max_pwm = float(actuator.max_pwm)
            kp_equivalent = (
                kt * vin * float(actuator.kp) * float(actuator.error_gain)
                * float(bam_model.error_gain_ratio.value) / resistance
            )
            torque_limit = kt * vin * max_pwm / resistance

            if not np.isfinite(kp_equivalent) or kp_equivalent <= 0.0:
                raise ValueError('Invalid equivalent actuator gain')
            if not np.isfinite(torque_limit) or torque_limit <= 0.0:
                raise ValueError('Invalid torque limit')

            ids = self.group_indices[group]
            self.equivalent_kp[ids] = kp_equivalent
            torque_limits.append(torque_limit)
            self.bam_models[group] = bam_model

        # The motor model and torque saturation are identical for both groups.
        np.testing.assert_allclose(torque_limits, torque_limits[0], atol=1e-10, rtol=0)
        self.torque_limit = torque_limits[0]
        self._validate_motor_limits()

        # Each group has its own BAM controller and firmware state.
        for group, indices in self.group_indices.items():
            names = [self.joint_names[i] for i in indices]
            controller = MujocoController(
                self.bam_models[group], names, model, data
            )
            np.testing.assert_array_equal(controller.act_indexes, self.act_ids[indices])
            np.testing.assert_array_equal(controller.qpos_indexes, self.qpos_ids[indices])
            np.testing.assert_array_equal(controller.dof_indexes, self.dof_ids[indices])
            self.bam_controllers[group] = controller

    def _validate_transmission(self):
        """Check that the XML uses direct-torque hinge actuators."""
        m = self.model
        a = self.act_ids
        j = self.joint_ids

        if len(np.unique(a)) != self.num_joints or len(np.unique(j)) != self.num_joints:
            raise ValueError('Duplicate actuator or joint indices')
        if not np.all(m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError('Expected joint transmissions')
        if not np.array_equal(m.actuator_trnid[a, 0], j):
            raise ValueError('Actuator-to-joint mapping mismatch')
        if not np.all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError('Expected hinge joints')
        if not np.all(m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE):
            raise ValueError('Unexpected actuator dynamics')
        if not np.all(m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED):
            raise ValueError('Expected fixed motor gain')
        if not np.all(m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE):
            raise ValueError('Expected direct torque motors without actuator bias')

        np.testing.assert_allclose(m.actuator_gear[a, 0], 1.0, atol=1e-10, rtol=0)
        np.testing.assert_allclose(m.actuator_gainprm[a, 0], 1.0, atol=1e-10, rtol=0)

    def _validate_motor_limits(self):
        m = self.model
        a = self.act_ids

        if not np.all(m.actuator_forcelimited[a]):
            raise ValueError('V8 requires actuator force limits')
        if np.any(m.actuator_ctrllimited[a]):
            raise ValueError('V8 motors must not use control limits')

        np.testing.assert_allclose(
            m.actuator_forcerange[a, 0], -self.torque_limit,
            atol=1e-6, rtol=0, err_msg='Lower torque limit mismatch'
        )
        np.testing.assert_allclose(
            m.actuator_forcerange[a, 1], self.torque_limit,
            atol=1e-6, rtol=0, err_msg='Upper torque limit mismatch'
        )

    def _send_target(self, positions):
        for group, controller in self.bam_controllers.items():
            for i in self.group_indices[group]:
                controller.set_q_target(self.joint_names[i], float(positions[i]))

    def reset(self):
        """Reset BAM and fill the delay buffer with the current joint pose."""
        q = self.data.qpos[self.qpos_ids].copy()

        for controller in self.bam_controllers.values():
            controller.reset()

        self.model.dof_damping[self.dof_ids] = 0.0
        self.model.dof_frictionloss[self.dof_ids] = 0.0
        self.data.ctrl[self.act_ids] = 0.0
        self.q_target[:] = q
        self.q_target_delayed[:] = q
        self.delay_buffer.clear()

        for _ in range(self.delay_steps + 1):
            self.delay_buffer.append(q.copy())

        self._send_target(q)

    def set_position_target(self, q_target):
        """Receive the ten joint position references at 50 Hz."""
        if torch.is_tensor(q_target):
            q_target = q_target.detach().cpu().numpy()
        q_target = np.asarray(q_target, dtype=np.float64)

        if q_target.shape == (1, self.num_joints):
            q_target = q_target[0]
        if q_target.shape != (self.num_joints,):
            raise ValueError('Expected ten joint position references')
        if not np.isfinite(q_target).all():
            raise FloatingPointError('Non-finite joint position target')

        self.q_target[:] = q_target

    def update(self):
        """Update BAM torques once before each 2 kHz physics step."""
        if len(self.delay_buffer) != self.delay_steps + 1:
            raise RuntimeError('Call reset() before actuator update()')

        # FIFO delay shared by all ten servos.
        self.delay_buffer.append(self.q_target.copy())
        self.q_target_delayed[:] = self.delay_buffer[0]
        self._send_target(self.q_target_delayed)

        for controller in self.bam_controllers.values():
            controller.update()

        if not np.isfinite(self.data.ctrl[self.act_ids]).all():
            raise FloatingPointError('Non-finite BAM torque command')

    def joint_state(self):
        """Measured joint position and velocity for simulation diagnostics."""
        return {
            'position': self.data.qpos[self.qpos_ids].copy(),
            'velocity': self.data.qvel[self.dof_ids].copy(),
            'torque': self.data.actuator_force[self.act_ids].copy(),
        }

    def print_info(self):
        print('ACTUATOR CONFIGURATION - V8')
        print('BAM motor:', self.cfg.bam_motor_name)
        print('BAM model:', self.cfg.bam_model_name.upper())
        print('Voltage:', self.cfg.bam_voltage, 'V')
        for group, indices in self.group_indices.items():
            kp = self.bam_models[group].actuator.kp
            print(f'{group}: {len(indices)} joints, firmware Kp={kp:g}, '
                  f'equivalent Kp={self.equivalent_kp[indices[0]]:.9f} Nm/rad')
        print(f'Torque limit: +/-{self.torque_limit:.9f} Nm')
        print(f'Command delay: {self.cfg.actuator_command_delay*1000:.3f} ms')
        print(f'Delay steps: {self.delay_steps}')