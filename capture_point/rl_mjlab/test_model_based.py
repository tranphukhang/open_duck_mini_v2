from __future__ import annotations

import argparse
import math
import time

import torch

from .env import ModelBasedEnv
from .terrain_cfg import TERRAIN_MODES, out_of_terrain_patch
from .env_cfg import get_contact_switch_cfg, MAX_BODY_TILT_DEG
from .observations import FOOT_CONTACT_SENSOR_NAME
from .robot_cfg import FOOT_GEOM_NAMES
from .adaptive_action import SWING_HEIGHT_MIN, SWING_HEIGHT_MAX

from .env_cfg import (
    get_env_cfg,
    GROUND_FRICTION,
)

from .robot_cfg import (
    ROBOT_NAME,
    JOINT_NAMES,
    BAM_MOTOR_NAME,
    BAM_MODEL_NAME,
    COMMAND_DELAY_STEPS,
)

from ..model_based.walk_controller import WalkConfig

from ..model_based.velocity_preview import VelocityPreview, adaptive_ramp_duration


# ============================================================
# 1. COMMAND LINE ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Test Model-Based V6 + BAM M5 in MJLab."
    )

    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--vx",
        type=float,
        default=0.06,
    )

    parser.add_argument(
        "--vy",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--terrain", choices=TERRAIN_MODES, default="flat",
    )
    parser.add_argument(
        "--swing-height-mm", type=float, default=10.0,
        help="Fixed model-based swing amplitude in mm (5 to 20).",
    )
    parser.add_argument(
        "--contact-metrics", action="store_true",
        help="Enable foot-contact sensor for fixed-height comparison; omit for throughput tests.",
    )

    return parser.parse_args()


# ============================================================
# 2. SIMULATION TEST
# ============================================================

@torch.no_grad()
def run(args):

    if args.num_envs < 1:
        raise ValueError("num-envs must be positive.")

    if not all(
        math.isfinite(x)
        for x in (args.duration, args.vx, args.vy)
    ):
        raise ValueError("Invalid simulation arguments.")

    if args.duration <= 0.0:
        raise ValueError("duration must be positive.")

    swing_height = args.swing_height_mm * 1e-3
    if not (math.isfinite(swing_height) and SWING_HEIGHT_MIN <= swing_height <= SWING_HEIGHT_MAX):
        raise ValueError(
            f"--swing-height-mm must be between "
            f"{SWING_HEIGHT_MIN * 1000:g} and "
            f"{SWING_HEIGHT_MAX * 1000:g}."
        )
    walk_cfg = WalkConfig(swing_height=swing_height)

    env_cfg = get_env_cfg(
        num_envs=args.num_envs,
        manual_commands=True,
        terrain_mode=args.terrain,
    )

    if args.contact_metrics:
        # Manual mode normally disables contact sensors. Enable the existing
        # switch sensor only for the contact study, without adding rewards.
        env_cfg.scene.sensors = (*env_cfg.scene.sensors, get_contact_switch_cfg())

    ramp_duration = adaptive_ramp_duration(
        args.vx,
        args.vy,
        walk_cfg.period_phase,
    )

    if 2.0 * ramp_duration > args.duration:
        raise ValueError(
            "Simulation duration is too short "
            "for the velocity ramp."
        )

    env = ModelBasedEnv(
        cfg=env_cfg,
        device=args.device,
        walk_config=walk_cfg,
    )

    try:

        env.reset()

        contact_sensor = None
        if args.contact_metrics:
            contact_sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
            names = [name.rsplit("/", 1)[-1] for name in contact_sensor.primary_names]
            if len(names) != 2 or set(names) != set(FOOT_GEOM_NAMES):
                raise RuntimeError(f"Unexpected foot-contact sensor names: {names}")
            contact_ids = torch.tensor([names.index(name) for name in FOOT_GEOM_NAMES],
                                       dtype=torch.long, device=env.device)

        manager = env.model_based_manager
        controller = manager.controller

        robot = env.scene[ROBOT_NAME]

        model = env.sim.mj_model

        num_steps = math.ceil(
            args.duration / env.step_dt
        )

        # ----------------------------------------------------
        # 3. ACTUATOR AND JOINT INDICES
        # ----------------------------------------------------

        joint_ids = manager.adapter.joint_ids

        actuator_ids = [
            model.actuator(
                f"{ROBOT_NAME}/{name}"
            ).id
            for name in JOINT_NAMES
        ]

        global_joint_ids = [
            model.joint(
                f"{ROBOT_NAME}/{name}"
            ).id
            for name in JOINT_NAMES
        ]

        dof_ids = model.jnt_dofadr[
            global_joint_ids
        ]

        # All generated terrain geoms belong to the static terrain body.
        terrain_body_id = model.body("terrain").id
        floor_ids = (model.geom_bodyid == terrain_body_id).nonzero()[0]
        if floor_ids.size == 0:
            raise RuntimeError("No collision geoms on terrain body.")

        # ----------------------------------------------------
        # 4. INITIAL STATE
        # ----------------------------------------------------

        initial_state = manager.adapter.read_robot_state()

        initial_com = initial_state.com_pos.clone()

        min_base_height = initial_state.base_pos[
            :, 2
        ].clone()

        left_patch = torch.zeros(args.num_envs, dtype=torch.bool, device=env.device)

        failed = torch.zeros_like(left_patch)
        active = torch.ones_like(left_patch)
        if args.contact_metrics:
            swing_samples = torch.zeros(args.num_envs, dtype=torch.long, device=env.device)
            unexpected_contact = torch.zeros_like(swing_samples)
            support_samples = torch.zeros_like(swing_samples)
            missing_contact = torch.zeros_like(swing_samples)

        max_tilt = torch.zeros(
            args.num_envs,
            device=env.device,
        )

        invalid_count = torch.zeros(
            args.num_envs,
            dtype=torch.long,
            device=env.device,
        )

        max_joint_torque = torch.zeros(
            (args.num_envs, len(JOINT_NAMES)),
            device=env.device,
        )

        joint_error_squared_sum = torch.zeros_like(
            max_joint_torque
        )

        velocity_error_squared_sum = torch.zeros(
            (args.num_envs, 2),
            device=env.device,
        )

        # Accumulate the left-endpoint command integral without per-tick GPU sync.
        command_distance = torch.zeros((), dtype=torch.float64, device=env.device)
        target_velocity = torch.tensor(
            [[args.vx, args.vy]], dtype=torch.float32, device=env.device,
        ).expand(args.num_envs, -1)

        # ----------------------------------------------------
        # 5. INITIAL INFORMATION
        # ----------------------------------------------------

        print("\n" + "=" * 65)
        print("MODEL-BASED WALKING TEST")
        print("=" * 65)

        print("Robot version: V6")
        print("Device:", env.device)
        print("Number of environments:", env.num_envs)

        print("Physics dt:", env.physics_dt)
        print("Control dt:", env.step_dt)
        print("Decimation:", env.cfg.decimation)

        print("Duration:", args.duration)
        print("Target velocity:", [args.vx, args.vy])
        print("Ramp duration:", ramp_duration)

        print("Total mass:", controller.kin.total_mass)
        print("LIPM height:", controller.lipm_height)

        print("\n===== MODEL-BASED CONFIGURATION =====")

        print("Step period:", walk_cfg.period_phase)
        print("Double support:", walk_cfg.double_support)
        print("CP gain:", walk_cfg.step_gain)
        print("Swing height:", walk_cfg.swing_height)
        print("MPC horizon:", walk_cfg.horizon)

        print("\n===== BAM ACTUATOR CONFIGURATION =====")

        print("Motor:", BAM_MOTOR_NAME)
        print("BAM model:", BAM_MODEL_NAME.upper())

        print(
            "Command delay steps:",
            COMMAND_DELAY_STEPS,
        )

        print(
            "Configured command delay [ms]:",
            COMMAND_DELAY_STEPS
            * env.physics_dt
            * 1000.0,
        )

        print("Armature [kg*m^2]:")
        print(model.dof_armature[dof_ids])

        print("Motor gear:")
        print(model.actuator_gear[actuator_ids, 0])

        print("Motor force limited:")
        print(model.actuator_forcelimited[actuator_ids])

        print("Motor control limited:")
        print(model.actuator_ctrllimited[actuator_ids])

        print("\n===== TERRAIN CONFIGURATION =====")

        print("Terrain:", args.terrain)
        print("Terrain geom count:", floor_ids.size)
        print("Configured friction:", GROUND_FRICTION)
        print("Compiled friction values:", sorted({tuple(x) for x in model.geom_friction[floor_ids]}))
        print("Contact dimensions:", sorted(set(model.geom_condim[floor_ids].tolist())))
        print("Priorities:", sorted(set(model.geom_priority[floor_ids].tolist())))

        opt = model.opt

        print("\n===== COMPILED PHYSICS OPTIONS =====")

        print("Timestep:", opt.timestep)
        print("Integrator:", opt.integrator)
        print("Solver:", opt.solver)
        print("Cone:", opt.cone)
        print("Tolerance:", opt.tolerance)
        print("Solver iterations:", opt.iterations)
        print("CCD iterations:", opt.ccd_iterations)
        print("Gravity:", opt.gravity)
        print("Enable flags:", opt.enableflags)
        print("Disable flags:", opt.disableflags)

        # ----------------------------------------------------
        # 6. SIMULATION LOOP
        # ----------------------------------------------------

        if torch.device(env.device).type == "cuda":
            torch.cuda.synchronize(env.device)

        start_time = time.perf_counter()

        for k in range(num_steps):

            t = k * env.step_dt

            # Same known ramp-up/hold/ramp-down preview as the CPU runner.
            preview = VelocityPreview.from_motion(
                target_velocity=target_velocity,
                elapsed=target_velocity.new_full((args.num_envs,), t),
                duration=args.duration,
                ramp_up=ramp_duration,
                ramp_down=ramp_duration,
            )
            cmd = preview.velocity_at(0.0)

            # One Model-Based tick and 40 physics substeps.
            env.step_model_based(preview)

            output = manager.output

            state = manager.adapter.read_robot_state()
            if args.terrain != "flat":
                left_patch |= out_of_terrain_patch(env)

            # ------------------------------------------------
            # State validity
            # ------------------------------------------------

            invalid_count += (
                ~output.valid | ~state.valid
            ).long()

            min_base_height = torch.minimum(
                min_base_height,
                state.base_pos[:, 2],
            )

            tilt = torch.acos(
                state.base_rot[:, 2, 2].clamp(
                    -1.0, 1.0
                )
            )

            max_tilt = torch.maximum(
                max_tilt,
                tilt,
            )

            # Track completion independently of the manual-mode termination manager.
            # The benchmark deliberately does not reset environments mid-rollout.
            failed |= (~output.valid | ~state.valid | ~torch.isfinite(tilt)
                       | (tilt > math.radians(MAX_BODY_TILT_DEG)))
            active &= ~(failed | left_patch)
            if contact_sensor is not None:
                found = contact_sensor.data.found
                if found is None:
                    raise RuntimeError("Foot contact sensor requires the found field.")
                actual = found[:, contact_ids] > 0
                expected = output.contact.bool()
                swing_mask = (~expected) & active[:, None]
                support_mask = expected & active[:, None]
                swing_samples += swing_mask.sum(dim=1)
                unexpected_contact += (swing_mask & actual).sum(dim=1)
                support_samples += support_mask.sum(dim=1)
                missing_contact += (support_mask & ~actual).sum(dim=1)

            # ------------------------------------------------
            # Joint position tracking
            # ------------------------------------------------

            q_actual = robot.data.joint_pos[
                :, joint_ids
            ]

            q_error = manager.q_mb - q_actual

            joint_error_squared_sum += (
                q_error.square()
            )

            # ------------------------------------------------
            # CoM velocity tracking
            # ------------------------------------------------

            velocity_error = (
                cmd - state.com_vel[:, :2]
            )

            velocity_error_squared_sum += (
                velocity_error.square()
            )

            # ------------------------------------------------
            # Actual joint torque
            # ------------------------------------------------

            joint_torque = robot.data.qfrc_actuator[
                :, joint_ids
            ]

            max_joint_torque = torch.maximum(
                max_joint_torque,
                joint_torque.abs(),
            )

            command_distance += (
                cmd[0, 0].to(torch.float64) * env.step_dt
            )

            # ------------------------------------------------
            # Verify actuator signals
            # ------------------------------------------------

            if k == 0 or k == num_steps - 1:

                # High-level position command [rad].

                actual_target = robot.data.joint_pos_target[
                    :, joint_ids
                ]

                torch.testing.assert_close(
                    actual_target,
                    manager.q_mb,
                    atol=1e-6,
                    rtol=0.0,
                )

                # Motor control input [Nm].

                actual_ctrl = env.sim.data.ctrl[
                    :, actuator_ids
                ]

                if not torch.isfinite(actual_ctrl).all():
                    raise FloatingPointError(
                        "Non-finite BAM motor torque."
                    )

                if not torch.isfinite(joint_torque).all():
                    raise FloatingPointError(
                        "Non-finite actual joint torque."
                    )

            # ------------------------------------------------
            # Print once per second
            # ------------------------------------------------

            if (
                (k + 1)
                % round(1.0 / env.step_dt)
                == 0
            ):

                print(
                    f"t = {(k + 1) * env.step_dt:6.2f} s | "
                    f"base z = "
                    f"{state.base_pos[:, 2].mean().item():.4f} m | "
                    f"max torque = "
                    f"{max_joint_torque.max().item():.4f} Nm | "
                    f"valid = "
                    f"{output.valid.sum().item()}/{args.num_envs}"
                )

        if torch.device(env.device).type == "cuda":
            torch.cuda.synchronize(env.device)

        elapsed = time.perf_counter() - start_time

        # ----------------------------------------------------
        # 7. FINAL RESULTS
        # ----------------------------------------------------

        final_state = manager.adapter.read_robot_state()

        displacement = (
            final_state.com_pos - initial_com
        )

        joint_rmse = torch.sqrt(
            joint_error_squared_sum / num_steps
        )

        velocity_rmse = torch.sqrt(
            velocity_error_squared_sum / num_steps
        )

        expected_ticks = torch.full_like(
            controller.scheduler.tick,
            num_steps,
        )

        assert torch.equal(
            controller.scheduler.tick,
            expected_ticks,
        ), "Controller timestep mismatch."

        print("\n" + "=" * 65)
        print("FINAL RESULTS")
        print("=" * 65)

        print("Controller ticks:")
        print(controller.scheduler.tick)

        print("Initial CoM:")
        print(initial_com)

        print("Final CoM:")
        print(final_state.com_pos)

        print("CoM displacement:")
        print(displacement)

        print(
            "Commanded X distance:",
            command_distance.item(),
        )

        print("Minimum base height:")
        print(min_base_height)

        print("Maximum body tilt [deg]:")
        print(torch.rad2deg(max_tilt))

        print("CoM velocity RMSE [m/s]:")
        print(velocity_rmse)

        print("Joint position RMSE [deg]:")

        mean_joint_rmse_deg = torch.rad2deg(
            joint_rmse.mean(dim=0)
        )

        for name, rmse in zip(
            JOINT_NAMES,
            mean_joint_rmse_deg,
        ):
            print(
                f"  {name:15s}: "
                f"{rmse.item():.6f}"
            )

        print("Maximum sampled absolute joint torque [Nm]:")

        peak_torque = max_joint_torque.amax(dim=0)

        for name, torque in zip(
            JOINT_NAMES,
            peak_torque,
        ):
            print(
                f"  {name:15s}: "
                f"{torque.item():.6f}"
            )

        print("Environments that reached patch boundary:", int(left_patch.sum().item()))
        if bool(left_patch.any()):
            print("WARNING: manual benchmark left its assigned patch; shorten duration or lower speed.")

        print("Environments exceeding tilt/validity criterion:", int(failed.sum().item()))
        print("Environments completing inside patch without failure:", int(active.sum().item()), "/", args.num_envs)
        if contact_sensor is not None:
            n_swing = int(swing_samples.sum().item())
            n_support = int(support_samples.sum().item())
            n_unexpected = int(unexpected_contact.sum().item())
            n_missing = int(missing_contact.sum().item())
            print("\n===== SAMPLED CONTACT METRICS (BEFORE FIRST FAILURE/BOUNDARY) =====")
            print("Swing foot-ticks:", n_swing)
            print("Unexpected swing contact foot-ticks:", n_unexpected)
            print("Unexpected swing contact ratio:", n_unexpected / n_swing if n_swing else float("nan"))
            print("Support foot-ticks:", n_support)
            print("Missing support contact foot-ticks:", n_missing)
            print("Missing support contact ratio:", n_missing / n_support if n_support else float("nan"))

        print("Invalid state count:")
        print(invalid_count)

        print("Final joint position:")
        print(
            robot.data.joint_pos[:, joint_ids]
        )

        print(
            "Simulation wall time:",
            elapsed,
            "s",
        )

        print(
            "Control steps per second:",
            num_steps / elapsed,
        )

        print(
            "Environment transitions per second:",
            args.num_envs * num_steps / elapsed,
        )

        print(
            "Real-time factor:",
            num_steps * env.step_dt / elapsed,
        )

        assert final_state.valid.all()

        assert (invalid_count == 0).all()

        assert torch.isfinite(joint_rmse).all()

        assert torch.isfinite(velocity_rmse).all()

        assert torch.isfinite(max_joint_torque).all()

        print(
            "\nModel-Based V6 + BAM M5 "
            "simulation completed."
        )

    finally:

        env.close()


if __name__ == "__main__":

    args = parse_args()

    run(args)
