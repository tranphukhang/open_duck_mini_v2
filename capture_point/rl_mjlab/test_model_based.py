from __future__ import annotations

import argparse
import math
import time

import torch

from .env import ModelBasedEnv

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

    walk_cfg = WalkConfig()

    env_cfg = get_env_cfg(
        num_envs=args.num_envs,
        manual_commands=True,
    )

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

        floor_id = model.geom("terrain").id

        # ----------------------------------------------------
        # 4. INITIAL STATE
        # ----------------------------------------------------

        initial_state = manager.adapter.read_robot_state()

        initial_com = initial_state.com_pos.clone()

        min_base_height = initial_state.base_pos[
            :, 2
        ].clone()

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

        print("Configured friction:", GROUND_FRICTION)
        print("Compiled friction:", model.geom_friction[floor_id])
        print("Contact dimension:", model.geom_condim[floor_id])
        print("Priority:", model.geom_priority[floor_id])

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
