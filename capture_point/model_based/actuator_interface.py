"""BAM M5 actuator interface for Open Duck Mini V6.

The walking controller sends joint position targets in radians.
A FIFO buffer models the command transmission delay before BAM.
BAM updates motor torque and friction before each physics step.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from bam.model import load_model
from bam.mujoco import MujocoController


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
            [model.actuator(name).id for name in self.joint_names],
            dtype=int,
        )

        self.joint_ids = np.asarray(
            [model.joint(name).id for name in self.joint_names],
            dtype=int,
        )

        if (
            np.any(self.act_ids < 0)
            or len(np.unique(self.act_ids)) != self.num_joints
        ):
            raise ValueError("Invalid actuator indices")

        if (
            np.any(self.joint_ids < 0)
            or len(np.unique(self.joint_ids)) != self.num_joints
        ):
            raise ValueError("Invalid joint indices")

        self.qpos_ids = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_ids = model.jnt_dofadr[self.joint_ids].copy()

        self._validate_transmission()

        # ----------------------------------------------------
        # Joint position targets
        # ----------------------------------------------------

        self.q_target = np.zeros(
            self.num_joints,
            dtype=np.float64,
        )

        self.q_target_delayed = np.zeros_like(self.q_target)

        # ----------------------------------------------------
        # Command delay
        # ----------------------------------------------------

        self.physics_dt = float(model.opt.timestep)
        self.command_delay = float(COMMAND_DELAY)

        if (
            not np.isfinite(self.command_delay)
            or self.command_delay < 0.0
        ):
            raise ValueError("Invalid command delay")

        delay_steps_float = (
            self.command_delay / self.physics_dt
        )

        self.delay_steps = int(round(delay_steps_float))

        if not np.isclose(
            delay_steps_float,
            self.delay_steps,
            atol=1e-8,
            rtol=0.0,
        ):
            raise ValueError(
                "Command delay must be an integer "
                "multiple of physics timestep"
            )

        self.delay_buffer = deque(
            maxlen=self.delay_steps + 1
        )

        # ----------------------------------------------------
        # Load BAM M5
        # ----------------------------------------------------

        self.bam_model = load_model(
            motor_name=BAM_MOTOR_NAME,
            model=BAM_MODEL_NAME,
        )

        actuator = self.bam_model.actuator

        kt = float(self.bam_model.kt.value)
        R = float(self.bam_model.R.value)

        vin = float(actuator.vin)
        kp_fw = float(actuator.kp)
        error_gain = float(actuator.error_gain)

        error_gain_ratio = float(
            self.bam_model.error_gain_ratio.value
        )

        max_pwm = float(actuator.max_pwm)

        # Equivalent position stiffness, diagnostic only.

        self.equivalent_kp = (
            kt
            * vin
            * kp_fw
            * error_gain
            * error_gain_ratio
            / R
        )

        self.torque_limit = kt * vin * max_pwm / R

        if not (
            np.isfinite(self.equivalent_kp)
            and self.equivalent_kp > 0.0
            and np.isfinite(self.torque_limit)
            and self.torque_limit > 0.0
        ):
            raise ValueError("Invalid BAM actuator parameters")

        self._validate_motor_limits()

        # BAM initializes the identified armature and
        # updates motor torque and friction at runtime.

        self.bam_controller = MujocoController(
            self.bam_model,
            list(self.joint_names),
            self.model,
            self.data,
        )

        np.testing.assert_array_equal(
            self.bam_controller.act_indexes,
            self.act_ids,
        )

        np.testing.assert_array_equal(
            self.bam_controller.qpos_indexes,
            self.qpos_ids,
        )

        np.testing.assert_array_equal(
            self.bam_controller.dof_indexes,
            self.dof_ids,
        )

    # ========================================================
    # ACTUATOR VALIDATION
    # ========================================================

    def _validate_transmission(self):

        m = self.model
        a = self.act_ids
        j = self.joint_ids

        if not np.all(
            m.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
        ):
            raise ValueError("Expected joint transmissions")

        if not np.array_equal(
            m.actuator_trnid[a, 0],
            j,
        ):
            raise ValueError(
                "Actuator-to-joint mapping mismatch"
            )

        if not np.all(
            m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ):
            raise ValueError("Expected hinge joints")

        np.testing.assert_allclose(
            m.actuator_gear[a, 0],
            1.0,
            atol=1e-10,
            rtol=0.0,
        )

        if not np.all(
            m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE
        ):
            raise ValueError(
                "Unexpected actuator activation dynamics"
            )

        if not np.all(
            m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
        ):
            raise ValueError("Expected fixed actuator gain")

        if not np.all(
            m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE
        ):
            raise ValueError(
                "V6 requires direct torque motors, "
                "without actuator bias"
            )

        np.testing.assert_allclose(
            m.actuator_gainprm[a, 0],
            1.0,
            atol=1e-10,
            rtol=0.0,
        )

    def _validate_motor_limits(self):

        m = self.model
        a = self.act_ids

        if not np.all(m.actuator_forcelimited[a]):
            raise ValueError(
                "V6 requires actuator force limits"
            )

        if np.any(m.actuator_ctrllimited[a]):
            raise ValueError(
                "V6 motors must not use control limits"
            )

        np.testing.assert_allclose(
            m.actuator_forcerange[a, 0],
            -self.torque_limit,
            atol=1e-6,
            rtol=0.0,
            err_msg="V6 lower torque limit mismatch",
        )

        np.testing.assert_allclose(
            m.actuator_forcerange[a, 1],
            self.torque_limit,
            atol=1e-6,
            rtol=0.0,
            err_msg="V6 upper torque limit mismatch",
        )

    # ========================================================
    # BAM TARGET
    # ========================================================

    def _send_bam_target(self, q_target):

        for name, q in zip(
            self.joint_names,
            q_target,
        ):
            self.bam_controller.set_q_target(
                name,
                float(q),
            )

    # ========================================================
    # RESET
    # ========================================================

    def reset(self):

        q_home = self.data.qpos[
            self.qpos_ids
        ].copy()

        self.bam_controller.reset()

        self.model.dof_damping[self.dof_ids] = 0.0
        self.model.dof_frictionloss[self.dof_ids] = 0.0

        self.data.ctrl[self.act_ids] = 0.0

        # Initialize both targets at the home configuration.

        self.q_target[:] = q_home
        self.q_target_delayed[:] = q_home

        # Initialize the entire delay history with q_home.
        # This prevents an artificial zero-position command
        # during the first delay interval.

        self.delay_buffer.clear()

        for _ in range(self.delay_steps + 1):
            self.delay_buffer.append(q_home.copy())

        self._send_bam_target(q_home)

    # ========================================================
    # HIGH-LEVEL POSITION COMMAND — 50 Hz
    # ========================================================

    def set_position_target(self, q_target):

        q_target = np.asarray(
            q_target,
            dtype=np.float64,
        )

        if q_target.shape != (self.num_joints,):
            raise ValueError(
                f"Expected q_target shape "
                f"({self.num_joints},), "
                f"got {q_target.shape}"
            )

        if not np.isfinite(q_target).all():
            raise FloatingPointError(
                "Non-finite joint position target"
            )

        # Store the latest high-level command.
        # Do not send it directly to BAM.

        self.q_target[:] = q_target

    # ========================================================
    # PHYSICS-STEP UPDATE — 2000 Hz
    # ========================================================

    def update(self):

        """Update exactly once before each physics step."""

        if len(self.delay_buffer) != self.delay_steps + 1:
            raise RuntimeError(
                "Call actuator.reset() before update()"
            )

        # 1. Insert the current high-level position command.

        self.delay_buffer.append(
            self.q_target.copy()
        )

        # 2. Retrieve the delayed position command.

        self.q_target_delayed[:] = self.delay_buffer[0]

        # 3. Send the delayed target to BAM.

        self._send_bam_target(
            self.q_target_delayed
        )

        # 4. Update firmware, motor torque and friction.

        self.bam_controller.update()

        if not np.isfinite(
            self.data.ctrl[self.act_ids]
        ).all():
            raise FloatingPointError(
                "Non-finite BAM torque command"
            )

    # ========================================================
    # INFORMATION
    # ========================================================

    def print_info(self):

        actuator = self.bam_model.actuator

        print("\nACTUATOR CONFIGURATION")
        print("-" * 65)

        print("Robot version: V6")
        print("Number of actuators:", self.num_joints)
        print("Actuator: BAM")

        print("Motor:", BAM_MOTOR_NAME)
        print("BAM model:", BAM_MODEL_NAME.upper())

        print("Voltage:", actuator.vin, "V")
        print("Firmware Kp:", actuator.kp)
        print("Maximum PWM:", actuator.max_pwm)

        print(
            f"Equivalent Kp: "
            f"{self.equivalent_kp:.9f} Nm/rad"
        )

        print(
            f"Torque limit: "
            f"+/-{self.torque_limit:.9f} Nm"
        )

        print(
            "Armature:",
            actuator.get_extra_inertia(),
            "kg*m^2",
        )

        print(
            f"Command delay: "
            f"{self.command_delay * 1000:.3f} ms"
        )

        print(
            f"Command delay steps: "
            f"{self.delay_steps}"
        )

        print("Control input: motor torque [Nm]")

        print("-" * 65)