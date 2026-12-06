
"""Test BAM STS3215 M5 on Open Duck Mini V6."""

from pathlib import Path

import mujoco
import numpy as np

from bam.model import load_model
from bam.mujoco import MujocoController


ROOT = Path(__file__).resolve().parents[1]

XML_PATH = ROOT / "xmls/scene_flat_terrian_v6.xml"

MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL = "m5"

DURATION = 4.0
AMPLITUDE = np.deg2rad(5.0)
FREQUENCY = 0.5

JOINT_NAMES = [
    "L_hip_yaw",
    "L_hip_roll",
    "L_hip_pitch",
    "L_knee",
    "L_ankle",
    "R_hip_yaw",
    "R_hip_roll",
    "R_hip_pitch",
    "R_knee",
    "R_ankle",
]


def main():

    # ========================================================
    # 1. Load MuJoCo model
    # ========================================================

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    dt = model.opt.timestep

    # Disable gravity for actuator testing only.
    model.opt.gravity[:] = 0.0

    print("MuJoCo version:", mujoco.__version__)
    print("Physics timestep:", dt)
    print("Number of actuators:", model.nu)

    # ========================================================
    # 2. Load BAM model
    # ========================================================

    bam_model = load_model(
        motor_name=MOTOR_NAME,
        model=BAM_MODEL,
    )

    print("[PASS] BAM model loaded:", BAM_MODEL.upper())

    # ========================================================
    # 3. Initialize BAM controller
    # ========================================================

    controller = MujocoController(
        bam_model,
        JOINT_NAMES,
        model,
        data,
    )

    qpos_ids = controller.qpos_indexes
    dof_ids = controller.dof_indexes
    act_ids = controller.act_indexes

    assert len(qpos_ids) == 10
    assert len(dof_ids) == 10
    assert len(act_ids) == 10

    print("[PASS] BAM initialized for 10 actuators")

    # ========================================================
    # 4. Reset robot
    # ========================================================

    home_id = model.key("home").id

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        home_id,
    )

    # Raise robot above the ground.
    data.qpos[2] = 1.0

    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    mujoco.mj_forward(model, data)

    controller.reset()

    q_home = data.qpos[qpos_ids].copy()

    for name, q in zip(JOINT_NAMES, q_home):
        controller.set_q_target(name, float(q))

    # ========================================================
    # 5. Check actuator parameters
    # ========================================================

    expected_armature = bam_model.actuator.get_extra_inertia()

    np.testing.assert_allclose(
        model.dof_armature[dof_ids],
        expected_armature,
    )

    print("[PASS] BAM armature applied")

    print("\nACTUATOR PARAMETERS")
    print("-" * 55)

    print("Motor:", MOTOR_NAME)
    print("Friction model:", BAM_MODEL.upper())
    print("Firmware Kp:", bam_model.actuator.kp)
    print("Input voltage:", bam_model.actuator.vin)
    print("Armature:", expected_armature)

    # ========================================================
    # 6. Allocate simulation logs
    # ========================================================

    n_steps = int(round(DURATION / dt))

    q_ref_log = np.zeros((n_steps, 10))
    q_log = np.zeros((n_steps, 10))
    dq_log = np.zeros((n_steps, 10))

    torque_log = np.zeros((n_steps, 10))
    friction_log = np.zeros((n_steps, 10))
    damping_log = np.zeros((n_steps, 10))

    # ========================================================
    # 7. Simulation loop
    # ========================================================

    print("\nRunning actuator test...")

    for k in range(n_steps):

        t = data.time

        # Desired joint trajectory.
        delta_q = AMPLITUDE * np.sin(
            2.0 * np.pi * FREQUENCY * t
        )

        q_target = q_home + delta_q

        # Send desired positions to BAM.
        for name, q in zip(JOINT_NAMES, q_target):
            controller.set_q_target(name, float(q))

        # Save states before stepping.
        q_ref_log[k] = q_target
        q_log[k] = data.qpos[qpos_ids]
        dq_log[k] = data.qvel[dof_ids]

        # BAM computes motor torque and friction.
        controller.update()

        torque_log[k] = data.ctrl[act_ids]
        friction_log[k] = model.dof_frictionloss[dof_ids]
        damping_log[k] = model.dof_damping[dof_ids]

        # MuJoCo solves the multibody dynamics.
        mujoco.mj_step(model, data)

        # Runtime checks.
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
        assert np.all(np.isfinite(data.ctrl))

        assert np.all(np.isfinite(friction_log[k]))
        assert np.all(friction_log[k] >= 0.0)

        assert np.all(np.isfinite(damping_log[k]))
        assert np.all(damping_log[k] >= 0.0)

        assert data.ncon == 0, "Unexpected contact"

        # Check torque transmission with gear = 1.
        np.testing.assert_allclose(
            data.qfrc_actuator[dof_ids],
            torque_log[k],
            rtol=1e-6,
            atol=1e-8,
        )

    # Detect unexpected simulation reset.
    assert np.isclose(data.time, DURATION)

    print("[PASS] Simulation completed")
    print("[PASS] All states are finite")
    print("[PASS] No contact during actuator test")
    print("[PASS] Direct torque transmission")

    # ========================================================
    # 8. Evaluation
    # ========================================================

    error = q_ref_log - q_log

    rmse = np.sqrt(
        np.mean(error**2, axis=0)
    )

    max_torque = np.max(
        np.abs(torque_log), axis=0
    )

    max_velocity = np.max(
        np.abs(dq_log), axis=0
    )

    print("\nJOINT TRACKING RESULTS")
    print("-" * 75)

    print(
        f"{'Joint':<16}"
        f"{'RMSE [deg]':>15}"
        f"{'Max torque [Nm]':>20}"
        f"{'Max vel [rad/s]':>20}"
    )

    for i, name in enumerate(JOINT_NAMES):

        print(
            f"{name:<16}"
            f"{np.rad2deg(rmse[i]):>15.4f}"
            f"{max_torque[i]:>20.4f}"
            f"{max_velocity[i]:>20.4f}"
        )

    # Confirm that every joint actually moved.
    assert np.all(max_velocity > 1e-5)

    print("\nFRICTION PARAMETERS")
    print("-" * 55)

    print("Damping min:", np.min(damping_log))
    print("Damping max:", np.max(damping_log))
    print("Frictionloss min:", np.min(friction_log))
    print("Frictionloss max:", np.max(friction_log))

    print("\n[PASS] ALL BAM V6 ACTUATOR CHECKS COMPLETED")


if __name__ == "__main__":
    main()
