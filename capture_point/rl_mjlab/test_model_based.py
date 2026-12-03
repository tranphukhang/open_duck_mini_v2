from __future__ import annotations

import argparse
import math
import time

import torch

from .env import ModelBasedEnv
from .env_cfg import get_env_cfg
from .robot_cfg import ROBOT_NAME, JOINT_NAMES

from ..model_based.walk_controller import WalkConfig

from ..model_based.run_common import (
    adaptive_ramp_duration,
    velocity_reference,
)


# ============================================================
# 1. COMMAND LINE ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Test Model-Based walking in MJLab."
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
        "--mode",
        choices=(
            "baseline",
            "gravity_compensation",
            "gravity_wrench_compensation",
        ),
        default="gravity_wrench_compensation",
    )

    return parser.parse_args()


# ============================================================
# 2. SIMULATION TEST
# ============================================================

@torch.no_grad()
def run(args):

    if args.num_envs < 1:
        raise ValueError("num_envs must be positive.")

    if not all(
        math.isfinite(x)
        for x in (args.duration, args.vx, args.vy)
    ):
        raise ValueError("Invalid simulation arguments.")

    if args.duration <= 0.0:
        raise ValueError("duration must be positive.")

    walk_cfg = WalkConfig(
        compensation_mode=args.mode,
    )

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

        num_steps = math.ceil(
            args.duration / env.step_dt
        )

        # ----------------------------------------------------
        # 3. INITIAL STATE
        # ----------------------------------------------------

        initial_state = manager.adapter.read_robot_state()

        initial_com = initial_state.com_pos.clone()

        min_base_height = initial_state.base_pos[:, 2].clone()

        max_tilt = torch.zeros(
            args.num_envs,
            device=env.device,
        )

        invalid_count = torch.zeros(
            args.num_envs,
            dtype=torch.long,
            device=env.device,
        )

        command_distance = 0.0

        # Actuator indices in Model-Based joint order.

        actuator_ids = [
            env.sim.mj_model.actuator(
                f"{ROBOT_NAME}/{name}"
            ).id
            for name in JOINT_NAMES
        ]

        # ----------------------------------------------------
        # 4. INITIAL INFORMATION
        # ----------------------------------------------------

        print("\n" + "=" * 65)

        print("MODEL-BASED WALKING TEST")

        print("=" * 65)

        print("Device:", env.device)
        print("Number of environments:", env.num_envs)
        print("Compensation mode:", args.mode)
        print("Physics dt:", env.physics_dt)
        print("Control dt:", env.step_dt)
        print("Decimation:", env.cfg.decimation)
        print("Duration:", args.duration)
        print("Target velocity:", [args.vx, args.vy])
        print("Ramp duration:", ramp_duration)
        print("Total mass:", controller.kin.total_mass)
        print("LIPM height:", controller.lipm_height)

        opt = env.sim.mj_model.opt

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
        # 5. SIMULATION LOOP
        # ----------------------------------------------------

        if torch.device(env.device).type == "cuda":
            torch.cuda.synchronize(env.device)

        start_time = time.perf_counter()

        for k in range(num_steps):

            t = k * env.step_dt

            # Use the same velocity profile as the CPU
            # Model-Based simulation.

            cmd_list = velocity_reference(
                t=t,
                vx=args.vx,
                vy=args.vy,
                duration=args.duration,
                ramp_up=ramp_duration,
                ramp_down=ramp_duration,
            )

            cmd = torch.tensor(
                cmd_list,
                dtype=torch.float32,
                device=env.device,
            ).unsqueeze(0).expand(args.num_envs, -1)

            # One Model-Based tick and 40 physics substeps.

            env.step_model_based(cmd)

            output = manager.output

            state = manager.adapter.read_robot_state()

            # ------------------------------------------------
            # Diagnostics
            # ------------------------------------------------

            invalid_count += (
                ~output.valid | ~state.valid
            ).long()

            min_base_height = torch.minimum(
                min_base_height,
                state.base_pos[:, 2],
            )

            # Angle between body z-axis and world z-axis.

            tilt = torch.acos(
                state.base_rot[:, 2, 2].clamp(-1.0, 1.0)
            )

            max_tilt = torch.maximum(
                max_tilt,
                tilt,
            )

            command_distance += (
                cmd_list[0] * env.step_dt
            )

            # Verify the actual actuator command.

            if k == 0 or k == num_steps - 1:

                actual_ctrl = env.sim.data.ctrl[
                    :, actuator_ids
                ]

                torch.testing.assert_close(
                    actual_ctrl,
                    manager.q_mb,
                    atol=1e-6,
                    rtol=0.0,
                )

            # Print once per second.

            if (k + 1) % round(1.0 / env.step_dt) == 0:

                print(
                    f"t = {(k + 1) * env.step_dt:6.2f} s | "
                    f"base z = "
                    f"{state.base_pos[:, 2].mean().item():.4f} m | "
                    f"valid = "
                    f"{output.valid.sum().item()}/{args.num_envs}"
                )

        if torch.device(env.device).type == "cuda":
            torch.cuda.synchronize(env.device)

        elapsed = time.perf_counter() - start_time

        # ----------------------------------------------------
        # 6. FINAL RESULTS
        # ----------------------------------------------------

        final_state = manager.adapter.read_robot_state()

        displacement = (
            final_state.com_pos - initial_com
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

        print("Controller ticks:", controller.scheduler.tick)

        print("Initial CoM:")
        print(initial_com)

        print("Final CoM:")
        print(final_state.com_pos)

        print("CoM displacement:")
        print(displacement)

        print("Commanded X distance:", command_distance)

        print("Minimum base height:")
        print(min_base_height)

        print("Maximum body tilt [deg]:")
        print(torch.rad2deg(max_tilt))

        print("Invalid state count:")
        print(invalid_count)

        print("Final joint position:")
        print(robot.data.joint_pos)

        print("Simulation wall time:", elapsed, "s")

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

        print("\nModel-Based simulation completed.")

    finally:
        env.close()


if __name__ == "__main__":

    args = parse_args()

    run(args)