
"""MuJoCo actuator interface for Open Duck Mini V5 and V6.

V5:
    MuJoCo native position actuators.

V6:
    BAM M5 with Feetech STS3215 7.4 V torque actuators.

The walking controller always sends joint position targets.
"""

from __future__ import annotations

import mujoco
import numpy as np


BAM_MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL_NAME = "m5"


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

        # ----------------------------------------------------
        # 1. Resolve MuJoCo indices
        # ----------------------------------------------------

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

        self.qpos_ids = model.jnt_qposadr[
            self.joint_ids
        ].copy()

        self.dof_ids = model.jnt_dofadr[
            self.joint_ids
        ].copy()

        self._validate_transmission()

        # ----------------------------------------------------
        # 2. Detect actuator type
        # ----------------------------------------------------

        self.version = self._detect_version()

        self.bam_model = None
        self.bam_controller = None

        self.servo_kp = None
        self.torque_limit = None

        self.q_target = np.zeros(
            self.num_joints,
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # 3. Initialize actuator model
        # ----------------------------------------------------

        if self.version == "v5":

            self._initialize_position_actuator()

        elif self.version == "v6":

            self._initialize_bam()

        else:

            raise RuntimeError(
                f"Unsupported actuator version: {self.version}"
            )

    # ========================================================
    # ACTUATOR VALIDATION
    # ========================================================

    def _validate_transmission(self):

        model = self.model

        # Each actuator must drive its corresponding hinge joint.
        if not np.all(
            model.actuator_trntype[self.act_ids]
            == mujoco.mjtTrn.mjTRN_JOINT
        ):
            raise ValueError("Expected joint transmissions")

        if not np.array_equal(
            model.actuator_trnid[self.act_ids, 0],
            self.joint_ids,
        ):
            raise ValueError("Actuator-to-joint mapping mismatch")

        if not np.all(
            model.jnt_type[self.joint_ids]
            == mujoco.mjtJoint.mjJNT_HINGE
        ):
            raise ValueError("Expected hinge joints")

        # Both V5 and V6 use direct output-shaft transmission.
        np.testing.assert_allclose(
            model.actuator_gear[self.act_ids, 0],
            1.0,
            atol=1e-10,
            rtol=0.0,
            err_msg="Expected actuator gear = 1",
        )

        # No internal MuJoCo activation dynamics.
        if not np.all(
            model.actuator_dyntype[self.act_ids]
            == mujoco.mjtDyn.mjDYN_NONE
        ):
            raise ValueError(
                "Unexpected actuator activation dynamics"
            )

        # Both supported actuator types use fixed gain.
        if not np.all(
            model.actuator_gaintype[self.act_ids]
            == mujoco.mjtGain.mjGAIN_FIXED
        ):
            raise ValueError("Expected fixed actuator gain")

    # ========================================================
    # DETECT V5 / V6
    # ========================================================

    def _detect_version(self):

        bias_type = self.model.actuator_biastype[
            self.act_ids
        ]

        gain = self.model.actuator_gainprm[
            self.act_ids, 0
        ]

        bias = self.model.actuator_biasprm[
            self.act_ids
        ]

        # Native MuJoCo position actuator:
        #
        # tau = Kp * ctrl - Kp * q - Kv * dq
        #
        # V5 currently uses Kv = 0.

        is_position = (
            np.all(
                bias_type == mujoco.mjtBias.mjBIAS_AFFINE
            )
            and np.all(gain > 0.0)
            and np.allclose(
                bias[:, 0],
                0.0,
                atol=1e-10,
                rtol=0.0,
            )
            and np.allclose(
                bias[:, 1],
                -gain,
                atol=1e-10,
                rtol=0.0,
            )
            and np.allclose(
                bias[:, 2],
                0.0,
                atol=1e-10,
                rtol=0.0,
            )
        )

        # Direct torque motor:
        #
        # tau = ctrl
        #
        # BAM computes the torque command externally.

        is_motor = (
            np.all(
                bias_type == mujoco.mjtBias.mjBIAS_NONE
            )
            and np.allclose(
                gain,
                1.0,
                atol=1e-10,
                rtol=0.0,
            )
        )

        if is_position:

            return "v5"

        if is_motor:

            return "v6"

        raise ValueError(
            "Unsupported actuator configuration. "
            "Expected V5 position actuators "
            "or V6 direct torque motors."
        )

    # ========================================================
    # V5 POSITION ACTUATORS
    # ========================================================

    def _initialize_position_actuator(self):

        gains = self.model.actuator_gainprm[
            self.act_ids, 0
        ]

        # Current load compensation uses a scalar Kp.
        if not np.allclose(
            gains,
            gains[0],
            atol=1e-10,
            rtol=0.0,
        ):
            raise ValueError(
                "All position actuators must use the same Kp"
            )

        self.servo_kp = float(gains[0])

    # ========================================================
    # V6 BAM M5
    # ========================================================

    def _initialize_bam(self):

        # Lazy import:
        # V5 can still run without installing BAM.
        try:

            from bam.model import load_model
            from bam.mujoco import MujocoController

        except ImportError as exc:

            raise ImportError(
                "V6 requires BAM. "
                "Activate the 'bam' environment."
            ) from exc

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

        # Equivalent position-to-torque gain
        # in the unsaturated region.
        self.servo_kp = (
            kt
            * vin
            * kp_fw
            * error_gain
            * error_gain_ratio
            / R
        )

        # Additional symmetric torque limit.
        # This must match the value declared in XML V6.
        self.torque_limit = (
            kt * vin * max_pwm / R
        )

        if not (
            np.isfinite(self.servo_kp)
            and self.servo_kp > 0.0
            and np.isfinite(self.torque_limit)
            and self.torque_limit > 0.0
        ):
            raise ValueError("Invalid BAM actuator parameters")

        self._validate_bam_motor_limits()

        # Initialize BAM for all 10 joints.
        #
        # MujocoController sets the identified armature
        # and updates damping/friction during simulation.
        self.bam_controller = MujocoController(
            self.bam_model,
            list(self.joint_names),
            self.model,
            self.data,
        )

        # Check the internal BAM index order.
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

    def _validate_bam_motor_limits(self):

        model = self.model

        # The XML force limiter must be enabled.
        if not np.all(
            model.actuator_forcelimited[self.act_ids]
        ):
            raise ValueError(
                "V6 requires actuator force limits"
            )

        # Do not add another control-input saturation.
        if np.any(
            model.actuator_ctrllimited[self.act_ids]
        ):
            raise ValueError(
                "V6 motors must not use control limits"
            )

        # Validate the torque limits without modifying XML.
        np.testing.assert_allclose(
            model.actuator_forcerange[self.act_ids, 0],
            -self.torque_limit,
            atol=1e-6,
            rtol=0.0,
            err_msg="V6 lower torque limit mismatch",
        )

        np.testing.assert_allclose(
            model.actuator_forcerange[self.act_ids, 1],
            self.torque_limit,
            atol=1e-6,
            rtol=0.0,
            err_msg="V6 upper torque limit mismatch",
        )

    # ========================================================
    # RESET
    # ========================================================

    def reset(self):

        # Reset the actuator to the current joint configuration.
        q_home = self.data.qpos[
            self.qpos_ids
        ].copy()

        if self.version == "v6":

            self.bam_controller.reset()

            # Restore the neutral runtime friction parameters.
            # BAM updates them on the next physics step.
            self.model.dof_damping[
                self.dof_ids
            ] = 0.0

            self.model.dof_frictionloss[
                self.dof_ids
            ] = 0.0

            self.data.ctrl[
                self.act_ids
            ] = 0.0

        self.set_position_target(q_home)

    # ========================================================
    # HIGH-LEVEL POSITION COMMAND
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

        self.q_target[:] = q_target

        if self.version == "v5":

            # MuJoCo ctrl represents joint position [rad].
            self.data.ctrl[
                self.act_ids
            ] = self.q_target

        else:

            # BAM receives position targets [rad].
            # BAM update() will write motor torque to data.ctrl.
            for name, q in zip(
                self.joint_names,
                self.q_target,
            ):

                self.bam_controller.set_q_target(
                    name,
                    float(q),
                )

    # ========================================================
    # PHYSICS-STEP UPDATE
    # ========================================================

    def update(self):

        if self.version == "v6":

            # Update firmware, motor torque and friction.
            # Call exactly once before each mj_step().
            self.bam_controller.update()

            if not np.isfinite(
                self.data.ctrl[self.act_ids]
            ).all():
                raise FloatingPointError(
                    "Non-finite BAM torque command"
                )

        # V5 requires no external update:
        # MuJoCo computes the position actuator force internally.

    # ========================================================
    # INFORMATION
    # ========================================================

    def print_info(self):

        print("\nACTUATOR CONFIGURATION")
        print("-" * 65)

        print("Robot version:", self.version.upper())
        print("Number of actuators:", self.num_joints)

        print(
            f"Equivalent Kp: "
            f"{self.servo_kp:.9f} Nm/rad"
        )

        if self.version == "v5":

            print("Actuator: MuJoCo native position")
            print("Control input: joint position [rad]")

        else:

            actuator = self.bam_model.actuator

            print("Actuator: BAM")
            print("Motor:", BAM_MOTOR_NAME)
            print("BAM model:", BAM_MODEL_NAME.upper())

            print("Voltage:", actuator.vin, "V")
            print("Firmware Kp:", actuator.kp)
            print("Maximum PWM:", actuator.max_pwm)

            print(
                f"Torque limit: "
                f"+/-{self.torque_limit:.9f} Nm"
            )

            print(
                "Armature:",
                actuator.get_extra_inertia(),
                "kg*m^2",
            )

            print("Control input: motor torque [Nm]")

        print("-" * 65)
