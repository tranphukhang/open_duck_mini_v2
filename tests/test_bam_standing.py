
"""Standing test for Open Duck Mini V6 with BAM M5."""

from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from bam.model import load_model
from bam.mujoco import MujocoController


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

XML_PATH = ROOT / "xmls/scene_flat_terrian_v6.xml"

MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL = "m5"

DURATION = 10.0
GUI_DT = 0.02

# Diagnostic fall thresholds.
MIN_BASE_HEIGHT = 0.15
MAX_TILT_DEG = 45.0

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


# ============================================================
# BASE ORIENTATION
# ============================================================

def get_roll_pitch(data):

    # MuJoCo quaternion convention: [w, x, y, z].
    w, x, y, z = data.qpos[3:7]

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w * y - z * x),
            -1.0,
            1.0,
        )
    )

    return np.rad2deg(roll), np.rad2deg(pitch)


# ============================================================
# CONTACT FORCE AND ZMP
# ============================================================

def get_contact_state(model, data, floor_id, left_id, right_id):

    force_left = np.zeros(3)
    force_right = np.zeros(3)

    force_total = np.zeros(3)
    moment_total = np.zeros(3)

    wrench = np.zeros(6)

    for i in range(data.ncon):

        contact = data.contact[i]

        geom1 = contact.geom1
        geom2 = contact.geom2

        if geom1 == floor_id:
            foot_id = geom2
            sign = 1.0

        elif geom2 == floor_id:
            foot_id = geom1
            sign = -1.0

        else:
            continue

        if foot_id not in (left_id, right_id):
            continue

        # Contact wrench expressed in the contact frame.
        mujoco.mj_contactForce(
            model,
            data,
            i,
            wrench,
        )

        # Transform contact wrench into the world frame.
        rotation = contact.frame.reshape(3, 3)

        force_world = sign * rotation.T @ wrench[:3]
        torque_world = sign * rotation.T @ wrench[3:]

        if foot_id == left_id:
            force_left += force_world

        elif foot_id == right_id:
            force_right += force_world

        force_total += force_world

        # Contact moment about the world origin.
        moment_total += (
            np.cross(contact.pos, force_world)
            + torque_world
        )

    # Actual ZMP on the horizontal ground plane z = 0.
    zmp = np.full(2, np.nan)

    if force_total[2] > 1e-6:

        zmp[0] = -moment_total[1] / force_total[2]
        zmp[1] = moment_total[0] / force_total[2]

    return force_left, force_right, zmp


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Load robot model
    # --------------------------------------------------------

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    dt = model.opt.timestep

    # Keep normal gravity.
    model.opt.gravity[:] = [0.0, 0.0, -9.81]

    n_substeps = max(
        1,
        int(round(GUI_DT / dt)),
    )

    n_steps = int(round(DURATION / dt))

    robot_mass = np.sum(model.body_mass)

    floor_id = model.geom("floor").id
    left_id = model.geom("left_foot_collision").id
    right_id = model.geom("right_foot_collision").id

    print("=" * 70)
    print("OPEN DUCK MINI V6 - BAM STANDING TEST")
    print("=" * 70)

    print("MuJoCo version:", mujoco.__version__)
    print("Robot mass:", robot_mass, "kg")
    print("Robot weight:", robot_mass * 9.81, "N")
    print("Physics timestep:", dt, "s")
    print("Physics substeps per GUI frame:", n_substeps)
    print("Number of actuators:", model.nu)

    # --------------------------------------------------------
    # 2. Initialize BAM
    # --------------------------------------------------------

    bam_model = load_model(
        motor_name=MOTOR_NAME,
        model=BAM_MODEL,
    )

    controller = MujocoController(
        bam_model,
        JOINT_NAMES,
        model,
        data,
    )

    qpos_ids = controller.qpos_indexes
    dof_ids = controller.dof_indexes
    act_ids = controller.act_indexes

    assert len(act_ids) == 10

    print("\nBAM PARAMETERS")
    print("-" * 70)

    print("Motor:", MOTOR_NAME)
    print("Model:", BAM_MODEL.upper())
    print("Voltage:", bam_model.actuator.vin, "V")
    print("Firmware Kp:", bam_model.actuator.kp)
    print("Armature:", bam_model.actuator.get_extra_inertia())

    # --------------------------------------------------------
    # 3. Reset to home keyframe
    # --------------------------------------------------------

    home_id = model.key("home").id

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        home_id,
    )

    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    mujoco.mj_forward(model, data)

    controller.reset()

    q_home = data.qpos[qpos_ids].copy()

    # Constant position target.
    # No gravity or contact wrench compensation.
    for name, q in zip(JOINT_NAMES, q_home):

        controller.set_q_target(name, float(q))

    print("\n[PASS] Robot initialized at home keyframe")
    print("[PASS] BAM position targets initialized")

    # --------------------------------------------------------
    # 4. Allocate logs
    # --------------------------------------------------------

    q_log = []
    torque_log = []
    friction_log = []

    height_log = []
    roll_log = []
    pitch_log = []

    force_left_log = []
    force_right_log = []
    zmp_log = []

    time_log = []

    step_count = 0
    next_print_time = 1.0

    status = "COMPLETED"

    # --------------------------------------------------------
    # 5. Launch MuJoCo GUI
    # --------------------------------------------------------

    print("\nStarting standing simulation...\n")

    print(
        f"{'Time [s]':>9}"
        f"{'Base z [m]':>13}"
        f"{'Roll [deg]':>13}"
        f"{'Pitch [deg]':>13}"
        f"{'Fz L [N]':>12}"
        f"{'Fz R [N]':>12}"
    )

    print("-" * 72)

    with mujoco.viewer.launch_passive(model, data) as viewer:

        # Initial camera settings.
        with viewer.lock():

            viewer.cam.lookat[:] = [0.0, 0.0, 0.20]
            viewer.cam.distance = 0.85
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -15.0

        # ----------------------------------------------------
        # 6. Simulation loop
        # ----------------------------------------------------

        while viewer.is_running() and step_count < n_steps:

            wall_start = time.perf_counter()
            sim_start = data.time

            current_substeps = min(
                n_substeps,
                n_steps - step_count,
            )

            for _ in range(current_substeps):

                # BAM computes motor torque and friction.
                controller.update()

                # Store motor torque and friction.
                torque_log.append(
                    data.ctrl[act_ids].copy()
                )

                friction_log.append(
                    model.dof_frictionloss[dof_ids].copy()
                )

                # Solve multibody and contact dynamics.
                mujoco.mj_step(model, data)

                step_count += 1

                # Numerical safety check.
                if (
                    not np.all(np.isfinite(data.qpos))
                    or not np.all(np.isfinite(data.qvel))
                    or not np.all(np.isfinite(data.ctrl))
                    or not np.isclose(
                        data.time,
                        step_count * dt,
                        atol=1e-8,
                        rtol=0.0,
                    )
                ):

                    status = "NUMERICAL ERROR"
                    break

                q_log.append(
                    data.qpos[qpos_ids].copy()
                )

            if status == "NUMERICAL ERROR":
                break

            # Recompute contact data at the sampled state.
            mujoco.mj_forward(model, data)

            # ------------------------------------------------
            # 7. Read robot state
            # ------------------------------------------------

            base_height = float(data.qpos[2])

            roll, pitch = get_roll_pitch(data)

            force_left, force_right, zmp = get_contact_state(
                model,
                data,
                floor_id,
                left_id,
                right_id,
            )

            time_log.append(data.time)

            height_log.append(base_height)
            roll_log.append(roll)
            pitch_log.append(pitch)

            force_left_log.append(force_left.copy())
            force_right_log.append(force_right.copy())

            zmp_log.append(zmp.copy())

            # Print state every one second.
            if data.time + 1e-9 >= next_print_time:

                print(
                    f"{data.time:>9.2f}"
                    f"{base_height:>13.4f}"
                    f"{roll:>13.3f}"
                    f"{pitch:>13.3f}"
                    f"{force_left[2]:>12.3f}"
                    f"{force_right[2]:>12.3f}"
                )

                next_print_time += 1.0

            # ------------------------------------------------
            # 8. Check standing condition
            # ------------------------------------------------

            if (
                base_height < MIN_BASE_HEIGHT
                or abs(roll) > MAX_TILT_DEG
                or abs(pitch) > MAX_TILT_DEG
            ):

                status = "FALL DETECTED"

                print(
                    f"\n[FAIL] Fall detected at "
                    f"t = {data.time:.3f} s"
                )

                viewer.sync()
                break

            # Update GUI.
            viewer.sync()

            # Run at approximately real-time speed.
            elapsed_wall = time.perf_counter() - wall_start
            elapsed_sim = data.time - sim_start

            remaining = elapsed_sim - elapsed_wall

            if remaining > 0.0:
                time.sleep(remaining)

        # Detect early GUI closure.
        if (
            step_count < n_steps
            and status == "COMPLETED"
        ):

            status = "STOPPED BY USER"

        # ----------------------------------------------------
        # 9. Evaluate results
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("STANDING TEST RESULTS")
        print("=" * 70)

        print("Status:", status)
        print("Simulated time:", data.time, "s")
        print("Physics steps:", step_count)

        if height_log:

            height_log = np.asarray(height_log)
            roll_log = np.asarray(roll_log)
            pitch_log = np.asarray(pitch_log)

            force_left_log = np.asarray(force_left_log)
            force_right_log = np.asarray(force_right_log)

            zmp_log = np.asarray(zmp_log)

            print("\nBASE STABILITY")
            print("-" * 70)

            print(f"Initial base height: {0.275:.6f} m")
            print(f"Final base height:   {height_log[-1]:.6f} m")
            print(f"Minimum base height: {np.min(height_log):.6f} m")

            print(
                f"Final height error:  "
                f"{(height_log[-1] - 0.275) * 1000:.3f} mm"
            )

            print(
                f"Maximum |roll|:      "
                f"{np.max(np.abs(roll_log)):.4f} deg"
            )

            print(
                f"Maximum |pitch|:     "
                f"{np.max(np.abs(pitch_log)):.4f} deg"
            )

            print("\nCONTACT FORCES")
            print("-" * 70)

            fz_left = force_left_log[-1, 2]
            fz_right = force_right_log[-1, 2]

            print(f"Final Fz left:   {fz_left:.4f} N")
            print(f"Final Fz right:  {fz_right:.4f} N")
            print(f"Final total Fz:  {fz_left + fz_right:.4f} N")
            print(f"Robot weight:    {robot_mass * 9.81:.4f} N")

            print("\nACTUAL ZMP")
            print("-" * 70)

            if np.all(np.isfinite(zmp_log[-1])):

                print(f"Final ZMP x: {zmp_log[-1, 0]:.6f} m")
                print(f"Final ZMP y: {zmp_log[-1, 1]:.6f} m")

            else:
                print("Final ZMP: undefined (no valid support force)")

        if q_log:

            q_log = np.asarray(q_log)
            torque_log = np.asarray(torque_log)
            friction_log = np.asarray(friction_log)

            error = q_home[None, :] - q_log

            rmse = np.rad2deg(
                np.sqrt(np.mean(error**2, axis=0))
            )

            final_error = np.rad2deg(error[-1])

            final_torque = torque_log[-1]

            max_torque = np.max(
                np.abs(torque_log),
                axis=0,
            )

            print("\nJOINT TRACKING RESULTS")
            print("-" * 80)

            print(
                f"{'Joint':<16}"
                f"{'RMSE [deg]':>14}"
                f"{'Final err [deg]':>17}"
                f"{'Final T [Nm]':>16}"
                f"{'Max |T| [Nm]':>16}"
            )

            for i, name in enumerate(JOINT_NAMES):

                print(
                    f"{name:<16}"
                    f"{rmse[i]:>14.4f}"
                    f"{final_error[i]:>17.4f}"
                    f"{final_torque[i]:>16.4f}"
                    f"{max_torque[i]:>16.4f}"
                )

            print("\nFRICTION PARAMETERS")
            print("-" * 70)

            print(
                "Damping min:",
                np.min(model.dof_damping[dof_ids]),
            )

            print(
                "Damping max:",
                np.max(model.dof_damping[dof_ids]),
            )

            print(
                "Frictionloss min:",
                np.min(friction_log),
            )

            print(
                "Frictionloss max:",
                np.max(friction_log),
            )

        # ----------------------------------------------------
        # 10. Final status
        # ----------------------------------------------------

        print("\n" + "=" * 70)

        if status == "COMPLETED":

            print("[PASS] Standing test completed")
            print("[PASS] No fall detected within test duration")

        elif status == "FALL DETECTED":

            print("[FAIL] Robot could not maintain standing")

        elif status == "NUMERICAL ERROR":

            print("[FAIL] Numerical instability detected")

        else:

            print("[INFO] Simulation stopped by user")

        print("=" * 70)

        # Keep GUI open without advancing simulation time.
        if viewer.is_running():

            print("\nSimulation paused at the final state.")
            print("Close the MuJoCo window to exit.")

            while viewer.is_running():

                viewer.sync()
                time.sleep(0.02)


if __name__ == "__main__":
    main()
