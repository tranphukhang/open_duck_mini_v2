"""BAM M5 actuator interface for Open Duck Mini V6.

The walking controller sends ten joint position targets in the original order.
A shared FIFO models the transmission delay before the two BAM groups.
Each group updates its own motor torques and friction before each physics step.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from bam.model import load_model
from bam.mujoco import MujocoController

from ..actuator_cfg import ANKLE_JOINT_NAMES, KP_FW_MAIN, KP_FW_ANKLE


BAM_MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL_NAME = "m5"
COMMAND_DELAY = 0.005  # s


class ActuatorInterface:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_names,
    ):
        self.model = model
        self.data = data
        self.joint_names = tuple(joint_names)
        self.num_joints = len(self.joint_names)

        if self.num_joints != 10:
            raise ValueError("Expected 10 leg joints")

        self.act_ids = np.asarray(
            [model.actuator(name).id for name in self.joint_names], dtype=int,
        )
        self.joint_ids = np.asarray(
            [model.joint(name).id for name in self.joint_names], dtype=int,
        )
        if np.any(self.act_ids < 0) or len(np.unique(self.act_ids)) != self.num_joints:
            raise ValueError("Invalid actuator indices")
        if np.any(self.joint_ids < 0) or len(np.unique(self.joint_ids)) != self.num_joints:
            raise ValueError("Invalid joint indices")

        self.qpos_ids = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_ids = model.jnt_dofadr[self.joint_ids].copy()
        self._validate_transmission()

        # Targets and delay buffer remain in the original ten-joint order.
        self.q_target = np.zeros(self.num_joints, dtype=np.float64)
        self.q_target_delayed = np.zeros_like(self.q_target)
        self.physics_dt = float(model.opt.timestep)
        self.command_delay = float(COMMAND_DELAY)
        if not np.isfinite(self.command_delay) or self.command_delay < 0.0:
            raise ValueError("Invalid command delay")
        delay_steps_float = self.command_delay / self.physics_dt
        self.delay_steps = int(round(delay_steps_float))
        if not np.isclose(delay_steps_float, self.delay_steps, atol=1e-8, rtol=0.0):
            raise ValueError("Command delay must be an integer multiple of physics timestep")
        self.delay_buffer = deque(maxlen=self.delay_steps + 1)

        # Partition by joint name, never by the ordering of MuJoCo actuator IDs.
        if not set(ANKLE_JOINT_NAMES).issubset(self.joint_names):
            raise ValueError("Expected both ankle joints")
        ankle_mask = np.asarray([n in ANKLE_JOINT_NAMES for n in self.joint_names])
        main_indices = np.flatnonzero(~ankle_mask)
        ankle_indices = np.flatnonzero(ankle_mask)
        if main_indices.size != 8 or ankle_indices.size != 2:
            raise ValueError("Expected eight hip/knee and two ankle joints")

        # Each BAM model owns its own firmware state and gain.
        self.bam_models = {}
        self.bam_controllers = {}
        self.group_indices = {"main": main_indices, "ankle": ankle_indices}
        self.equivalent_kp_by_joint = np.empty(self.num_joints, dtype=np.float64)
        limits = []
        for group, kp_fw in (("main", KP_FW_MAIN), ("ankle", KP_FW_ANKLE)):
            if not np.isfinite(kp_fw) or kp_fw <= 0.0:
                raise ValueError(f"Invalid firmware Kp for {group}")
            bam_model = load_model(motor_name=BAM_MOTOR_NAME, model=BAM_MODEL_NAME)
            bam_model.actuator.kp = float(kp_fw)
            actuator = bam_model.actuator
            kt = float(bam_model.kt.value)
            resistance = float(bam_model.R.value)
            vin = float(actuator.vin)
            max_pwm = float(actuator.max_pwm)
            # Diagnostic equivalent position stiffness in the unsaturated region.
            equivalent_kp = (
                kt * vin * float(actuator.kp) * float(actuator.error_gain)
                * float(bam_model.error_gain_ratio.value) / resistance
            )
            torque_limit = kt * vin * max_pwm / resistance
            if not (np.isfinite(equivalent_kp) and equivalent_kp > 0.0
                    and np.isfinite(torque_limit) and torque_limit > 0.0):
                raise ValueError("Invalid BAM actuator parameters")
            indices = self.group_indices[group]
            self.bam_models[group] = bam_model
            self.equivalent_kp_by_joint[indices] = equivalent_kp
            limits.append(torque_limit)

        # The two groups differ only in firmware gain, not motor limits.
        np.testing.assert_allclose(limits, limits[0], atol=1e-10, rtol=0.0)
        self.torque_limit = limits[0]
        self._validate_motor_limits()

        for group, indices in self.group_indices.items():
            names = [self.joint_names[i] for i in indices]
            controller = MujocoController(
                self.bam_models[group], names, self.model, self.data,
            )
            np.testing.assert_array_equal(controller.act_indexes, self.act_ids[indices])
            np.testing.assert_array_equal(controller.qpos_indexes, self.qpos_ids[indices])
            np.testing.assert_array_equal(controller.dof_indexes, self.dof_ids[indices])
            self.bam_controllers[group] = controller

    # ========================================================
    # ACTUATOR VALIDATION
    # ========================================================

    def _validate_transmission(self):
        m = self.model
        a = self.act_ids
        j = self.joint_ids
        if not np.all(m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError("Expected joint transmissions")
        if not np.array_equal(m.actuator_trnid[a, 0], j):
            raise ValueError("Actuator-to-joint mapping mismatch")
        if not np.all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Expected hinge joints")
        np.testing.assert_allclose(m.actuator_gear[a, 0], 1.0, atol=1e-10, rtol=0.0)
        if not np.all(m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE):
            raise ValueError("Unexpected actuator activation dynamics")
        if not np.all(m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED):
            raise ValueError("Expected fixed actuator gain")
        if not np.all(m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE):
            raise ValueError("V6 requires direct torque motors, without actuator bias")
        np.testing.assert_allclose(m.actuator_gainprm[a, 0], 1.0, atol=1e-10, rtol=0.0)

    def _validate_motor_limits(self):
        m = self.model
        a = self.act_ids
        if not np.all(m.actuator_forcelimited[a]):
            raise ValueError("V6 requires actuator force limits")
        if np.any(m.actuator_ctrllimited[a]):
            raise ValueError("V6 motors must not use control limits")
        np.testing.assert_allclose(
            m.actuator_forcerange[a, 0], -self.torque_limit,
            atol=1e-6, rtol=0.0, err_msg="V6 lower torque limit mismatch",
        )
        np.testing.assert_allclose(
            m.actuator_forcerange[a, 1], self.torque_limit,
            atol=1e-6, rtol=0.0, err_msg="V6 upper torque limit mismatch",
        )

    # ========================================================
    # BAM TARGET AND RESET
    # ========================================================

    def _send_bam_target(self, q_target):
        for group, controller in self.bam_controllers.items():
            for i in self.group_indices[group]:
                controller.set_q_target(self.joint_names[i], float(q_target[i]))

    def reset(self):
        q_home = self.data.qpos[self.qpos_ids].copy()
        for controller in self.bam_controllers.values():
            controller.reset()
        self.model.dof_damping[self.dof_ids] = 0.0
        self.model.dof_frictionloss[self.dof_ids] = 0.0
        self.data.ctrl[self.act_ids] = 0.0
        self.q_target[:] = q_home
        self.q_target_delayed[:] = q_home
        self.delay_buffer.clear()
        for _ in range(self.delay_steps + 1):
            self.delay_buffer.append(q_home.copy())
        self._send_bam_target(q_home)

    # ========================================================
    # HIGH-LEVEL COMMAND (50 Hz) AND PHYSICS UPDATE (2000 Hz)
    # ========================================================

    def set_position_target(self, q_target):
        q_target = np.asarray(q_target, dtype=np.float64)
        if q_target.shape != (self.num_joints,):
            raise ValueError(f"Expected q_target shape ({self.num_joints},), got {q_target.shape}")
        if not np.isfinite(q_target).all():
            raise FloatingPointError("Non-finite joint position target")
        self.q_target[:] = q_target

    def update(self):
        """Update each BAM group once, before the same MuJoCo physics step."""
        if len(self.delay_buffer) != self.delay_steps + 1:
            raise RuntimeError("Call actuator.reset() before update()")
        self.delay_buffer.append(self.q_target.copy())
        self.q_target_delayed[:] = self.delay_buffer[0]
        self._send_bam_target(self.q_target_delayed)
        for controller in self.bam_controllers.values():
            controller.update()
        if not np.isfinite(self.data.ctrl[self.act_ids]).all():
            raise FloatingPointError("Non-finite BAM torque command")

    # ========================================================
    # INFORMATION
    # ========================================================

    def print_info(self):
        actuator = self.bam_models["main"].actuator
        print("\nACTUATOR CONFIGURATION")
        print("-" * 65)
        print("Robot version: V6")
        print("Number of actuators:", self.num_joints)
        print("Actuator: BAM")
        print("Motor:", BAM_MOTOR_NAME)
        print("BAM model:", BAM_MODEL_NAME.upper())
        print("Voltage:", actuator.vin, "V")
        print("Maximum PWM:", actuator.max_pwm)
        for group, indices in self.group_indices.items():
            kp = self.bam_models[group].actuator.kp
            print(f"Firmware Kp ({group}, {indices.size} joints): {kp:g}")
            print(f"Equivalent Kp ({group}): {self.equivalent_kp_by_joint[indices[0]]:.9f} Nm/rad")
        print(f"Torque limit: +/-{self.torque_limit:.9f} Nm")
        print("Armature:", actuator.get_extra_inertia(), "kg*m^2")
        print(f"Command delay: {self.command_delay * 1000:.3f} ms")
        print(f"Command delay steps: {self.delay_steps}")
        print("Control input: motor torque [Nm]")
        print("-" * 65)
