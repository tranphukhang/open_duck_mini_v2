"""Standing test for Open Duck Mini V6 with BAM M5 and fixed home targets.

The test verifies the nominal forward kinematics and runs standing under gravity.
It records actual joint tracking, actuator torque, contact force and ZMP.
"""
from pathlib import Path
from contextlib import nullcontext
import argparse
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from bam.model import load_model
from bam.mujoco import MujocoController

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture_point.model_based.robot_kinematics import RobotKinematics

XML_PATH = ROOT / "xmls/scene_flat_terrian_v6.xml"
MOTOR_NAME = "feetech_sts3215_7_4V"
BAM_MODEL = "m5"
DURATION = 10.0
GUI_DT = 0.02
GRAVITY = 9.81
MIN_BASE_HEIGHT = 0.15
MAX_TILT_DEG = 45.0
JOINT_NAMES = [
    "L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee", "L_ankle",
    "R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee", "R_ankle",
]


def parse_args():
    parser = argparse.ArgumentParser(description="BAM M5 standing test")
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0.0:
        parser.error("--duration must be positive and finite")
    return args


def compute_equivalent_kp(bam_model):
    actuator = bam_model.actuator
    return float(
        bam_model.kt.value * actuator.vin * actuator.kp
        * actuator.error_gain * bam_model.error_gain_ratio.value / bam_model.R.value
    )


@torch.no_grad()
def compute_standing_reference(model, data, q_home):
    """Verify FK at the exact home pose; the projected CoM is diagnostic only."""
    kin = RobotKinematics(model=model, device="cpu")
    base_id = model.body("base_link").id
    base_pos = torch.tensor(data.xpos[base_id].copy(), dtype=torch.float32).reshape(1, 3)
    base_rot = torch.tensor(data.xmat[base_id].copy(), dtype=torch.float32).reshape(1, 3, 3)
    q_ref = torch.tensor(q_home, dtype=torch.float32).reshape(1, 10)
    ks = kin.forward_kinematics(base_pos, base_rot, q_ref)
    site_ids = [model.site("L6_IK").id, model.site("R6_IK").id]
    np.testing.assert_allclose(
        ks.site_pos[0].cpu().numpy(), data.site_xpos[site_ids], atol=1e-6, rtol=0.0,
    )
    com_ref = ks.com[0].cpu().numpy().astype(np.float64)
    return com_ref, com_ref[:2].copy()


def get_roll_pitch(data):
    w, x, y, z = data.qpos[3:7]
    roll = np.arctan2(2.0 * (w*x + y*z), 1.0 - 2.0 * (x*x + y*y))
    pitch = np.arcsin(np.clip(2.0 * (w*y - z*x), -1.0, 1.0))
    return np.rad2deg(roll), np.rad2deg(pitch)


def get_contact_state(model, data, floor_id, left_id, right_id):
    """Actual foot-ground forces and world-XY ZMP about the floor at z=0."""
    force_left = np.zeros(3)
    force_right = np.zeros(3)
    force_total = np.zeros(3)
    moment_total = np.zeros(3)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        geom1, geom2 = contact.geom1, contact.geom2
        if geom1 == floor_id:
            foot_id, sign = geom2, 1.0
        elif geom2 == floor_id:
            foot_id, sign = geom1, -1.0
        else:
            continue
        if foot_id not in (left_id, right_id):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        rotation = contact.frame.reshape(3, 3)
        force_world = sign * rotation.T @ wrench[:3]
        torque_world = sign * rotation.T @ wrench[3:]
        if foot_id == left_id:
            force_left += force_world
        else:
            force_right += force_world
        force_total += force_world
        moment_total += np.cross(contact.pos, force_world) + torque_world
    zmp = np.full(2, np.nan)
    if force_total[2] > 1e-6:
        zmp[0] = -moment_total[1] / force_total[2]
        zmp[1] = moment_total[0] / force_total[2]
    return force_left, force_right, zmp


def print_results(model, data, logs, q_home, zmp_ref, robot_mass,
                  initial_height, dof_ids, status, step_count):
    print("\n" + "=" * 80)
    print("STANDING TEST RESULTS")
    print("=" * 80)
    print("Status:", status)
    print("Simulated time:", data.time, "s")
    print("Physics steps:", step_count)
    if logs["height"]:
        height = np.asarray(logs["height"])
        roll = np.asarray(logs["roll"])
        pitch = np.asarray(logs["pitch"])
        force_left = np.asarray(logs["force_left"])
        force_right = np.asarray(logs["force_right"])
        zmp = np.asarray(logs["zmp"])

        print("\nBASE STABILITY")
        print("-" * 70)
        print(f"Initial base height: {initial_height:.6f} m")
        print(f"Final base height:   {height[-1]:.6f} m")
        print(f"Minimum sampled z:   {height.min():.6f} m")
        print(f"Final height error:  {(height[-1] - initial_height)*1000:.3f} mm")
        print(f"Maximum |roll|:  {np.max(np.abs(roll)):.4f} deg")
        print(f"Maximum |pitch|: {np.max(np.abs(pitch)):.4f} deg")
        print(f"Final roll:      {roll[-1]:.4f} deg")
        print(f"Final pitch:     {pitch[-1]:.4f} deg")

        print("\nCONTACT FORCES")
        print("-" * 70)
        fz_left, fz_right = force_left[-1, 2], force_right[-1, 2]
        print(f"Final Fz left:   {fz_left:.4f} N")
        print(f"Final Fz right:  {fz_right:.4f} N")
        print(f"Final total Fz:  {fz_left + fz_right:.4f} N")
        print(f"Robot weight:    {robot_mass * GRAVITY:.4f} N")

        print("\nZMP TRACKING (nominal CoM projection as static reference)")
        print("-" * 70)
        print(f"Reference ZMP x: {zmp_ref[0]:.6f} m")
        print(f"Reference ZMP y: {zmp_ref[1]:.6f} m")
        if np.all(np.isfinite(zmp[-1])):
            zmp_error = zmp[-1] - zmp_ref
            print(f"Final ZMP x:     {zmp[-1, 0]:.6f} m")
            print(f"Final ZMP y:     {zmp[-1, 1]:.6f} m")
            print(f"Final ZMP error: {np.linalg.norm(zmp_error)*1000:.4f} mm")
        else:
            print("Final ZMP: undefined")

    if logs["q"]:
        q_log = np.asarray(logs["q"])
        torque_raw = np.asarray(logs["torque_raw"])
        torque_applied = np.asarray(logs["torque_applied"])
        friction_log = np.asarray(logs["friction"])
        error = q_home[None, :] - q_log
        rmse = np.rad2deg(np.sqrt(np.mean(error**2, axis=0)))
        rmse_total = np.rad2deg(np.sqrt(np.mean(error**2)))
        final_error = np.rad2deg(error[-1])
        max_torque = np.max(np.abs(torque_applied), axis=0)
        print("\nJOINT TRACKING RESULTS")
        print("-" * 85)
        print(f"{'Joint':<16}{'RMSE [deg]':>14}{'Final err [deg]':>17}"
              f"{'Final T [Nm]':>16}{'Max |T| [Nm]':>16}")
        for i, name in enumerate(JOINT_NAMES):
            print(f"{name:<16}{rmse[i]:>14.4f}{final_error[i]:>17.4f}"
                  f"{torque_applied[-1, i]:>16.4f}{max_torque[i]:>16.4f}")
        print(f"\nOverall joint RMSE: {rmse_total:.6f} deg")
        print(f"Mean joint RMSE:    {rmse.mean():.6f} deg")
        print(f"Final error norm:   {np.linalg.norm(final_error):.6f} deg")

        saturated = np.abs(torque_raw - torque_applied) > 1e-6
        print("\nTORQUE SATURATION")
        print("-" * 70)
        print("Maximum raw BAM torque:", np.max(np.abs(torque_raw)), "Nm")
        print("Maximum applied torque:", np.max(np.abs(torque_applied)), "Nm")
        print(f"Saturation ratio: {100.0 * saturated.mean():.6f}%")

        print("\nFRICTION PARAMETERS")
        print("-" * 70)
        print("Damping min:", np.min(model.dof_damping[dof_ids]))
        print("Damping max:", np.max(model.dof_damping[dof_ids]))
        print("Frictionloss min:", friction_log.min())
        print("Frictionloss max:", friction_log.max())

    print("\n" + "=" * 80)
    if status == "COMPLETED":
        print("[PASS] Standing test completed")
        print("[PASS] No fall detected within test duration")
    elif status == "FALL DETECTED":
        print("[FAIL] Robot could not maintain standing")
    elif status == "NUMERICAL ERROR":
        print("[FAIL] Numerical instability detected")
    else:
        print("[INFO] Simulation stopped by user")
    print("=" * 80)


def main():
    args = parse_args()
    torch.set_num_threads(1)

    # 1. Load MuJoCo V6.
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    model.opt.gravity[:] = [0.0, 0.0, -GRAVITY]
    dt = float(model.opt.timestep)
    n_substeps = max(1, int(round(GUI_DT / dt)))
    n_steps = int(round(args.duration / dt))
    if n_steps < 1:
        raise ValueError("Duration is shorter than physics timestep")
    robot_mass = float(np.sum(model.body_mass))
    floor_id = model.geom("floor").id
    left_id = model.geom("left_foot_collision").id
    right_id = model.geom("right_foot_collision").id

    # 2. Initialize the identified BAM M5 actuator model.
    bam_model = load_model(motor_name=MOTOR_NAME, model=BAM_MODEL)
    controller = MujocoController(bam_model, JOINT_NAMES, model, data)
    qpos_ids = controller.qpos_indexes
    dof_ids = controller.dof_indexes
    act_ids = np.asarray(controller.act_indexes)
    kp_eq = compute_equivalent_kp(bam_model)
    torque_limit = (bam_model.kt.value * bam_model.actuator.vin
                    * bam_model.actuator.max_pwm / bam_model.R.value)
    # Verify the torque limits declared in XML V6.
    assert len(act_ids) == 10
    assert np.all(model.actuator_forcelimited[act_ids])
    np.testing.assert_allclose(model.actuator_forcerange[act_ids, 0], -torque_limit,
                               atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(model.actuator_forcerange[act_ids, 1], torque_limit,
                               atol=1e-6, rtol=0.0)

    # 3. Reset robot to home; preserve the original standing-test ordering.
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    controller.reset()
    q_home = data.qpos[qpos_ids].copy()
    initial_height = float(data.qpos[2])

    print("=" * 80)
    print("OPEN DUCK MINI V6 - BAM STANDING TEST")
    print("=" * 80)
    print("MuJoCo version:", mujoco.__version__)
    print("PyTorch version:", torch.__version__)
    print("Robot mass:", robot_mass, "kg")
    print("Robot weight:", robot_mass * GRAVITY, "N")
    print("Physics timestep:", dt, "s")
    print("Number of actuators:", model.nu)
    print("Simulation duration:", args.duration, "s")
    print("\nBAM PARAMETERS")
    print("-" * 70)
    print("Motor:", MOTOR_NAME)
    print("Model:", BAM_MODEL.upper())
    print("Voltage:", bam_model.actuator.vin, "V")
    print("Firmware Kp:", bam_model.actuator.kp)
    print(f"Equivalent Kp: {kp_eq:.9f} Nm/rad")
    print(f"Torque limit: +/-{torque_limit:.9f} Nm")

    # 4. Exact fixed home target, as in the previous baseline test.
    com_ref, zmp_ref = compute_standing_reference(model, data, q_home)
    assert q_home.shape == (10,)
    assert np.all(np.isfinite(q_home))
    print("[PASS] Forward kinematics verified")
    print("Reference CoM:", com_ref)
    print("Reference ZMP:", zmp_ref)
    for name, q in zip(JOINT_NAMES, q_home):
        controller.set_q_target(name, float(q))

    # 5. Allocate logs.
    logs = {key: [] for key in ("q", "torque_raw", "torque_applied", "friction",
                               "height", "roll", "pitch", "force_left", "force_right",
                               "zmp", "time")}
    step_count = 0
    next_print_time = 1.0
    status = "COMPLETED"

    # 6. Initialize GUI.
    viewer_ctx = nullcontext(None) if args.no_gui else mujoco.viewer.launch_passive(model, data)
    print("\nStarting standing simulation...\n")
    print(f"{'Time [s]':>9}{'Base z [m]':>13}{'Roll [deg]':>13}"
          f"{'Pitch [deg]':>13}{'Fz L [N]':>12}{'Fz R [N]':>12}")
    print("-" * 72)
    with viewer_ctx as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.0, 0.0, 0.20]
                viewer.cam.distance = 0.85
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -15.0

        # 7. Simulation loop.
        while step_count < n_steps and (viewer is None or viewer.is_running()):
            wall_start = time.perf_counter()
            sim_start = data.time
            current_substeps = min(n_substeps, n_steps - step_count)
            for _ in range(current_substeps):
                controller.update()
                raw_torque = data.ctrl[act_ids].copy()
                friction = model.dof_frictionloss[dof_ids].copy()
                if not (np.isfinite(raw_torque).all() and np.isfinite(friction).all()):
                    status = "NUMERICAL ERROR"
                    break
                mujoco.mj_step(model, data)
                step_count += 1
                if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                        or not np.isfinite(data.qfrc_actuator[dof_ids]).all()
                        or not np.isclose(data.time, step_count * dt, atol=1e-8, rtol=0.0)):
                    status = "NUMERICAL ERROR"
                    break
                logs["q"].append(data.qpos[qpos_ids].copy())
                logs["torque_raw"].append(raw_torque)
                logs["torque_applied"].append(data.qfrc_actuator[dof_ids].copy())
                logs["friction"].append(friction)
            if status == "NUMERICAL ERROR":
                break

            # Preserve the original standing-test contact measurement.
            mujoco.mj_forward(model, data)
            base_height = float(data.qpos[2])
            roll, pitch = get_roll_pitch(data)
            force_left, force_right, zmp = get_contact_state(model, data, floor_id, left_id, right_id)
            logs["time"].append(data.time)
            logs["height"].append(base_height)
            logs["roll"].append(roll)
            logs["pitch"].append(pitch)
            logs["force_left"].append(force_left.copy())
            logs["force_right"].append(force_right.copy())
            logs["zmp"].append(zmp.copy())

            if data.time + 1e-9 >= next_print_time:
                print(f"{data.time:>9.2f}{base_height:>13.4f}{roll:>13.3f}"
                      f"{pitch:>13.3f}{force_left[2]:>12.3f}{force_right[2]:>12.3f}")
                next_print_time += 1.0

            # 8. Fall detection (sampled at GUI_DT, also in headless mode).
            if base_height < MIN_BASE_HEIGHT or abs(roll) > MAX_TILT_DEG or abs(pitch) > MAX_TILT_DEG:
                status = "FALL DETECTED"
                print(f"\n[FAIL] Fall detected at t = {data.time:.3f} s")
                if viewer is not None:
                    viewer.sync()
                break

            if viewer is not None:
                viewer.sync()
                remaining = (data.time - sim_start) - (time.perf_counter() - wall_start)
                if remaining > 0.0:
                    time.sleep(remaining)

        if step_count < n_steps and status == "COMPLETED":
            status = "STOPPED BY USER"
        print_results(model, data, logs, q_home, zmp_ref, robot_mass,
                      initial_height, dof_ids, status, step_count)
        if viewer is not None and viewer.is_running():
            print("\nSimulation paused at the final state.")
            print("Close the MuJoCo window to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)


if __name__ == "__main__":
    main()
