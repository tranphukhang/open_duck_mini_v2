from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..model_based.walk_plotter import (
    WalkPlotter,
    SUPPORT_NORMAL_FORCE_THRESHOLD_N,
    SUPPORT_OUTER_PADDING,
)

from .robot_cfg import (
    ROBOT_NAME,
    JOINT_NAMES,
    FOOT_GEOM_NAMES,
    FOOT_SITE_NAMES,
    COM_POS_SENSOR_NAME,
    COM_VEL_SENSOR_NAME,
)

from .env_cfg import ACTION_SCALE


# ============================================================
# 1. LOGGER CONFIGURATION
# ============================================================

LOG_ROOT = Path(__file__).resolve().parent / "logs"

CONTACT_SENSOR_NAME = "feet_wrench"

NORMAL_FORCE_THRESHOLD_N = (
    SUPPORT_NORMAL_FORCE_THRESHOLD_N
)


def get_contact_wrench_cfg() -> ContactSensorCfg:

    return ContactSensorCfg(
        name=CONTACT_SENSOR_NAME,

        primary=ContactMatch(
            mode="geom",
            pattern=FOOT_GEOM_NAMES,
            entity=ROBOT_NAME,
        ),

        secondary=ContactMatch(
            mode="body",
            pattern="terrain",
        ),

        fields=(
            "found",
            "force",
            "torque",
            "pos",
        ),

        reduce="netforce",

        num_slots=1,
    )


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def to_numpy(value):

    if isinstance(value, torch.Tensor):

        return (
            value.detach()
            .cpu()
            .numpy()
            .copy()
        )

    return np.asarray(value).copy()


def quaternion_to_rpy_deg(quaternion):

    q = np.asarray(
        quaternion,
        dtype=np.float64,
    )

    q = q / np.linalg.norm(q)

    w, x, y, z = q

    roll = np.arctan2(
        2.0 * (w*x + y*z),
        1.0 - 2.0 * (x*x + y*y),
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w*y - z*x),
            -1.0,
            1.0,
        )
    )

    yaw = np.arctan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z),
    )

    return np.rad2deg(
        [roll, pitch, yaw]
    )


# ============================================================
# 3. WALK LOGGER
# ============================================================

class WalkLogger:
    """Record synchronized walking data at 50 Hz."""

    def __init__(
        self,
        env,
        *,
        mode: str,
        vx: float,
        seed: int,
        checkpoint: Path | None = None,
    ) -> None:

        if env.num_envs != 1:

            raise ValueError(
                "WalkLogger currently supports one environment."
            )

        self.env = env

        self.robot = env.scene[ROBOT_NAME]

        self.manager = env.model_based_manager

        self.sensor = env.scene[CONTACT_SENSOR_NAME]

        self.dt = env.step_dt

        self.sample_count = 0

        self.episode_id = 0

        self.closed = False

        # ----------------------------------------------------
        # 3.1. RESOLVE JOINT INDICES
        # ----------------------------------------------------

        robot_joint_names = tuple(
            self.robot.joint_names
        )

        self.joint_ids = [
            robot_joint_names.index(name)
            for name in JOINT_NAMES
        ]

        # ----------------------------------------------------
        # 3.2. RESOLVE CONTACT SENSOR INDICES
        # ----------------------------------------------------

        primary_names = self.sensor.primary_names

        self.foot_ids = []

        for geom_name in FOOT_GEOM_NAMES:

            matches = [
                i
                for i, name in enumerate(primary_names)
                if (
                    name == geom_name
                    or name.endswith("/" + geom_name)
                )
            ]

            if len(matches) != 1:

                raise RuntimeError(
                    f"Cannot resolve contact sensor: "
                    f"{geom_name}"
                )

            self.foot_ids.append(matches[0])

        # ----------------------------------------------------
        # 3.3. RESOLVE FOOT SITE INDICES
        # ----------------------------------------------------

        model = env.sim.mj_model

        self.site_ids = [
            int(
                model.site(
                    f"{ROBOT_NAME}/{name}"
                ).id
            )
            for name in FOOT_SITE_NAMES
        ]

        self.floor_geom_id = int(
            model.geom("terrain").id
        )

        # ----------------------------------------------------
        # 3.4. CENTER OF MASS SENSORS
        # ----------------------------------------------------

        self.com_pos_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_POS_SENSOR_NAME}"
        ]

        self.com_vel_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"
        ]

        # ----------------------------------------------------
        # 3.5. OUTPUT DIRECTORY
        # ----------------------------------------------------

        timestamp = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S_%f"
        )

        self.output_dir = (
            LOG_ROOT
            / f"{timestamp}_{mode}_vx_{vx:.3f}"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        # ----------------------------------------------------
        # 3.6. OPEN CSV FILES
        # ----------------------------------------------------

        self.states_file = (
            self.output_dir / "states.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8",
        )

        self.polygon_file = (
            self.output_dir / "support_polygon.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8",
        )

        self.cycle_file = (
            self.output_dir / "walking_limit_cycle.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8",
        )

        self.states_writer = None

        self.polygon_writer = csv.writer(
            self.polygon_file
        )

        self.cycle_writer = csv.writer(
            self.cycle_file
        )

        self.polygon_writer.writerow([
            "sample_index",
            "time_s",
            "vertex_index",
            "x_w_m",
            "y_w_m",
            "episode_id",
        ])

        self.cycle_writer.writerow(
            ["sample_index", "time_s"]
            + [
                f"{name}_rad"
                for name in JOINT_NAMES
            ]
            + [
                f"{name}_rad_s"
                for name in JOINT_NAMES
            ]
            + ["episode_id"]
        )

        # ----------------------------------------------------
        # 3.7. METADATA
        # ----------------------------------------------------

        self.metadata = {
            "mode": mode,
            "checkpoint": (
                str(checkpoint)
                if checkpoint is not None
                else None
            ),
            "seed": seed,
            "vx_target_m_s": vx,
            "vy_target_m_s": 0.0,
            "control_dt_s": self.dt,
            "action_scale": ACTION_SCALE,
            "action_clipping": False,
            "joint_names": list(JOINT_NAMES),
            "foot_order": ["left", "right"],
            "contact_threshold_n": (
                NORMAL_FORCE_THRESHOLD_N
            ),
            "support_outer_padding_m": (
                SUPPORT_OUTER_PADDING
            ),
            "compensation_mode": (
                self.manager.controller.compensation_mode
            ),
            "state_sample_time": "t_k before physics",
            "planned_reference_time": "t_k+1",
            "reward_interval": "[t_k, t_k+1]",
            "contact_source": (
                "MJLab GPU netforce contact sensor"
            ),
        }

        self.write_metadata()

        print(
            f"[LOGGER] Output directory: "
            f"{self.output_dir}"
        )

    # ========================================================
    # 4. READ CONTACT WRENCH AND SUPPORT POLYGON
    # ========================================================

    def read_contact_support(self):

        wrench = self.sensor.data

        order = self.foot_ids

        found = to_numpy(
            wrench.found[0, order]
        ) > 0

        # MJLab netforce with foot as primary:
        # negate foot-on-ground wrench to obtain GRF.

        force_w = -to_numpy(
            wrench.force[0, order, :]
        ).astype(np.float64)

        torque_w = -to_numpy(
            wrench.torque[0, order, :]
        ).astype(np.float64)

        wrench_pos_w = to_numpy(
            wrench.pos[0, order, :]
        ).astype(np.float64)

        # ----------------------------------------------------
        # 4.1. MEASURED FOOT SITES
        # ----------------------------------------------------

        foot_sites_w = to_numpy(
            self.env.sim.data.site_xpos[
                0, self.site_ids, :
            ]
        ).astype(np.float64)

        foot_rotations_w = to_numpy(
            self.env.sim.data.site_xmat[
                0, self.site_ids
            ]
        ).reshape(2, 3, 3)

        floor_z = float(
            self.env.sim.data.geom_xpos[
                0, self.floor_geom_id, 2
            ].item()
        )

        # ----------------------------------------------------
        # 4.2. REMOVE INACTIVE CONTACTS
        # ----------------------------------------------------

        finite = (
            np.isfinite(force_w).all(axis=-1)
            & np.isfinite(torque_w).all(axis=-1)
            & np.isfinite(wrench_pos_w).all(axis=-1)
        )

        if np.any(found & ~finite):

            raise FloatingPointError(
                "Non-finite measured contact wrench."
            )

        loaded = found & finite

        force_w[~loaded] = 0.0

        torque_w[~loaded] = 0.0

        wrench_pos_w[~loaded] = (
            foot_sites_w[~loaded]
        )

        # ----------------------------------------------------
        # 4.3. SHIFT MOMENTS TO FOOT FRAME ORIGINS
        # ----------------------------------------------------

        moment_site_w = (
            torque_w
            + np.cross(
                wrench_pos_w - foot_sites_w,
                force_w,
            )
        )

        # ----------------------------------------------------
        # 4.4. SUPPORT POLYGON AND ZMP
        # ----------------------------------------------------

        # Reuse the same support geometry and signed
        # distance convention as the Model-Based plotter.

        (
            active,
            padded_polygon,
            vertex_count,
            zmp_support_w,
            zmp_margin,
        ) = WalkPlotter._support_diagnostics(
            foot_forces=force_w,
            foot_moments=moment_site_w,
            foot_sites=foot_sites_w,
            foot_rotations=foot_rotations_w,
            floor_z=floor_z,
        )

        polygon = (
            padded_polygon[:vertex_count].copy()
        )

        # ----------------------------------------------------
        # 4.5. ZMP USING ALL MEASURED FOOT CONTACTS
        # ----------------------------------------------------

        origin_w = np.array(
            [0.0, 0.0, floor_z]
        )

        total_force = force_w.sum(axis=0)

        total_moment = (
            moment_site_w
            + np.cross(
                foot_sites_w - origin_w,
                force_w,
            )
        ).sum(axis=0)

        zmp_all_w = np.full(
            2,
            np.nan,
        )

        if (
            total_force[2]
            > NORMAL_FORCE_THRESHOLD_N
        ):

            zmp_all_w = (
                np.array([
                    -total_moment[1],
                    total_moment[0],
                ])
                / total_force[2]
            )

        return {
            "contact": active,
            "force_w": force_w,
            "moment_site_w": moment_site_w,
            "foot_sites_w": foot_sites_w,
            "polygon": polygon,
            "zmp_support_w": zmp_support_w,
            "zmp_all_w": zmp_all_w,
            "zmp_margin": zmp_margin,
            "total_force_w": total_force,
            "total_moment_w": total_moment,
        }

    # ========================================================
    # 5. CAPTURE STATE AND CONTROL BEFORE PHYSICS
    # ========================================================

    @torch.no_grad()
    def capture_before_step(
        self,
        action: torch.Tensor,
    ):

        output = self.manager.output

        if output is None:

            raise RuntimeError(
                "Model-Based reference is not available."
            )

        # ----------------------------------------------------
        # 5.1. TIME
        # ----------------------------------------------------

        sample_index = self.sample_count + 1

        time_s = self.sample_count * self.dt

        gait_time_s = float(
            output.cp_time[0].item()
        )

        episode_step = int(
            self.env.episode_length_buf[0].item()
        )

        # ----------------------------------------------------
        # 5.2. ROBOT STATE
        # ----------------------------------------------------

        data = self.robot.data

        q = to_numpy(
            data.joint_pos[0, self.joint_ids]
        )

        dq = to_numpy(
            data.joint_vel[0, self.joint_ids]
        )

        quaternion = to_numpy(
            data.root_link_quat_w[0]
        )

        roll, pitch, yaw = (
            quaternion_to_rpy_deg(quaternion)
        )

        omega_b = to_numpy(
            data.root_link_ang_vel_b[0]
        )

        com_pos_w = to_numpy(
            self.com_pos_sensor.data[0]
        )

        com_vel_w = to_numpy(
            self.com_vel_sensor.data[0]
        )

        # ----------------------------------------------------
        # 5.3. VELOCITY COMMAND
        # ----------------------------------------------------

        velocity_ref = to_numpy(
            self.env.velocity_command[0]
        )

        # ----------------------------------------------------
        # 5.4. MODEL-BASED AND RESIDUAL ACTION
        # ----------------------------------------------------

        q_mb = to_numpy(
            self.manager.q_mb[0]
        )

        q_ik = to_numpy(
            output.q_ik[0]
        )

        delta_q_load = to_numpy(
            output.delta_q_load[0]
        )

        tau_load = to_numpy(
            output.tau_load[0]
        )

        action_rl = to_numpy(
            action[0]
        )

        delta_q_rl = (
            ACTION_SCALE * action_rl
        )

        q_cmd = (
            q_mb + delta_q_rl
        )

        # ----------------------------------------------------
        # 5.5. PLANNED REFERENCES AT NEXT TIME
        # ----------------------------------------------------

        com_des_p = to_numpy(
            output.com_des[0]
        )

        feet_des_p = to_numpy(
            output.feet_des[0]
        )

        contact_plan = to_numpy(
            output.contact[0]
        ).astype(bool)

        zmp_ref_p = to_numpy(
            output.zmp_ref[0, 0]
        )

        zmp_mpc_p = to_numpy(
            output.zmp[0]
        )

        contact_force_pred = to_numpy(
            output.contact_forces_pred[0]
        )

        contact_moment_pred = to_numpy(
            output.contact_moments_pred[0]
        )

        # ----------------------------------------------------
        # 5.6. MEASURED CONTACT AND ZMP
        # ----------------------------------------------------

        contact = self.read_contact_support()

        actual_contact = contact["contact"]

        polygon = contact["polygon"]

        zmp_support_w = (
            contact["zmp_support_w"]
        )

        zmp_all_w = contact["zmp_all_w"]

        zmp_margin = contact["zmp_margin"]

        # ----------------------------------------------------
        # 5.7. REFERENCE-FOOT ANCHORING
        # ----------------------------------------------------

        # Model-Based uses planning frame {P}.
        # Express the current measured CoM using the
        # planned supporting feet of the current command.

        com_actual_p = np.full(
            3,
            np.nan,
        )

        if contact_plan.any():

            com_relative_to_feet = (
                com_pos_w[None, :]
                - contact["foot_sites_w"]
            )

            com_actual_p = (
                feet_des_p[contact_plan]
                + com_relative_to_feet[contact_plan]
            ).mean(axis=0)

        # Horizontal translation from W to the
        # support-anchored planning coordinates.

        anchor_xy = (
            com_actual_p[:2]
            - com_pos_w[:2]
        )

        zmp_support_p = (
            zmp_support_w + anchor_xy
        )

        # ----------------------------------------------------
        # 5.8. BUILD STATE RECORD
        # ----------------------------------------------------

        row = {

            "sample_index": sample_index,

            "time_s": time_s,

            "time_next_s": time_s + self.dt,

            "episode_id": self.episode_id,

            "episode_time_s": episode_step * self.dt,

            "gait_time_s": gait_time_s,

            "vx_desired_m_s": velocity_ref[0],

            "vx_actual_m_s": com_vel_w[0],

            "vy_desired_m_s": velocity_ref[1],

            "vy_actual_m_s": com_vel_w[1],

            "vz_actual_m_s": com_vel_w[2],

            "roll_deg": roll,

            "pitch_deg": pitch,

            "yaw_deg": yaw,

            "wx_rad_s": omega_b[0],

            "wy_rad_s": omega_b[1],

            "wz_rad_s": omega_b[2],

            "contact_left": int(actual_contact[0]),

            "contact_right": int(actual_contact[1]),

            "contact_plan_left_next": (
                int(contact_plan[0])
            ),

            "contact_plan_right_next": (
                int(contact_plan[1])
            ),

            "support_phase": int(
                actual_contact.sum()
            ),

            "support_phase_plan_next": int(
                contact_plan.sum()
            ),

            "zmp_x_w_m": zmp_support_w[0],

            "zmp_y_w_m": zmp_support_w[1],

            "zmp_all_x_w_m": zmp_all_w[0],

            "zmp_all_y_w_m": zmp_all_w[1],

            "zmp_x_p_m": zmp_support_p[0],

            "zmp_y_p_m": zmp_support_p[1],

            "zmp_ref_x_p_next_m": zmp_ref_p[0],

            "zmp_ref_y_p_next_m": zmp_ref_p[1],

            "zmp_mpc_x_p_next_m": zmp_mpc_p[0],

            "zmp_mpc_y_p_next_m": zmp_mpc_p[1],

            "zmp_support_margin_m": zmp_margin,

            "zmp_valid": int(
                np.isfinite(zmp_support_w).all()
            ),

            "polygon_vertex_count": len(polygon),

            "model_based_valid": int(
                output.valid[0].item()
            ),
        }

        # ----------------------------------------------------
        # 5.9. COM POSITION
        # ----------------------------------------------------

        for i, axis in enumerate(("x", "y", "z")):

            row[f"com_{axis}_w_m"] = (
                com_pos_w[i]
            )

            row[f"com_{axis}_p_m"] = (
                com_actual_p[i]
            )

            row[f"com_des_{axis}_p_next_m"] = (
                com_des_p[i]
            )

        # ----------------------------------------------------
        # 5.10. JOINT STATE AND CONTROL COMMANDS
        # ----------------------------------------------------

        for i, name in enumerate(JOINT_NAMES):

            row[f"{name}_rad"] = q[i]

            row[f"{name}_deg"] = (
                np.rad2deg(q[i])
            )

            row[f"{name}_rad_s"] = dq[i]

            row[f"{name}_mb_rad"] = q_mb[i]

            row[f"{name}_ik_rad"] = q_ik[i]

            row[f"{name}_delta_load_rad"] = (
                delta_q_load[i]
            )

            row[f"{name}_tau_load_nm"] = (
                tau_load[i]
            )

            row[f"{name}_action_rl"] = (
                action_rl[i]
            )

            row[f"{name}_delta_rl_rad"] = (
                delta_q_rl[i]
            )

            row[f"{name}_delta_rl_deg"] = (
                np.rad2deg(delta_q_rl[i])
            )

            row[f"{name}_cmd_rad"] = q_cmd[i]

        # ----------------------------------------------------
        # 5.11. CONTACT FORCES AND MOMENTS
        # ----------------------------------------------------

        for i, side in enumerate(
            ("left", "right")
        ):

            for j, axis in enumerate(
                ("x", "y", "z")
            ):

                row[f"{side}_f{axis}_w_n"] = (
                    contact["force_w"][i, j]
                )

                row[f"{side}_M{axis}_site_w_nm"] = (
                    contact["moment_site_w"][i, j]
                )

                row[f"{side}_f{axis}_pred_next_n"] = (
                    contact_force_pred[i, j]
                )

                row[f"{side}_M{axis}_pred_next_nm"] = (
                    contact_moment_pred[i, j]
                )

                row[f"{side}_foot_{axis}_w_m"] = (
                    contact["foot_sites_w"][i, j]
                )

                row[f"{side}_foot_des_{axis}_p_next_m"] = (
                    feet_des_p[i, j]
                )

        # ----------------------------------------------------
        # 5.12. TOTAL GROUND REACTION WRENCH
        # ----------------------------------------------------

        for j, axis in enumerate(
            ("x", "y", "z")
        ):

            row[f"total_f{axis}_w_n"] = (
                contact["total_force_w"][j]
            )

            row[f"total_M{axis}_floor_origin_w_nm"] = (
                contact["total_moment_w"][j]
            )

        return {
            "row": row,
            "polygon": polygon,
            "q": q,
            "dq": dq,
            "q_cmd": q_cmd,
        }

    # ========================================================
    # 6. RECORD REWARD AND TERMINATION AFTER PHYSICS
    # ========================================================

    @torch.no_grad()
    def record_after_step(
        self,
        snapshot,
        reward: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:

        row = snapshot["row"]

        polygon = snapshot["polygon"]

        q = snapshot["q"]

        dq = snapshot["dq"]

        done = bool(dones[0].item())

        # ----------------------------------------------------
        # 6.1. REWARD COMPONENTS
        # ----------------------------------------------------

        row["reward_total"] = float(
            reward[0].item()
        )

        rm = self.env.reward_manager

        for name in rm.active_terms:

            row[f"reward_{name}"] = float(
                rm.get_term(name)[0].item()
            )

        # ----------------------------------------------------
        # 6.2. TERMINATION COMPONENTS
        # ----------------------------------------------------

        tm = self.env.termination_manager

        row["done"] = int(done)

        row["terminated"] = int(
            tm.terminated[0].item()
        )

        row["time_out"] = int(
            tm.time_outs[0].item()
        )

        for name in tm.active_terms:

            row[f"termination_{name}"] = int(
                tm.get_term(name)[0].item()
            )

        # ----------------------------------------------------
        # 6.3. VALIDATE APPLIED JOINT COMMAND
        # ----------------------------------------------------

        if not done:

            action_term = (
                self.env.action_manager.get_term(
                    "residual_action"
                )
            )

            q_cmd_applied = to_numpy(
                action_term.q_cmd[0]
            )

            np.testing.assert_allclose(
                q_cmd_applied,
                snapshot["q_cmd"],
                atol=1e-6,
                rtol=1e-5,
            )

        # ----------------------------------------------------
        # 6.4. WRITE STATES.CSV
        # ----------------------------------------------------

        if self.states_writer is None:

            self.states_writer = csv.DictWriter(
                self.states_file,
                fieldnames=list(row.keys()),
            )

            self.states_writer.writeheader()

        self.states_writer.writerow(row)

        # ----------------------------------------------------
        # 6.5. WRITE SUPPORT_POLYGON.CSV
        # ----------------------------------------------------

        for j, (x, y) in enumerate(
            polygon,
            start=1,
        ):

            self.polygon_writer.writerow([
                row["sample_index"],
                row["time_s"],
                j,
                x,
                y,
                row["episode_id"],
            ])

        # ----------------------------------------------------
        # 6.6. WRITE WALKING_LIMIT_CYCLE.CSV
        # ----------------------------------------------------

        self.cycle_writer.writerow([
            row["sample_index"],
            row["time_s"],
            *q.tolist(),
            *dq.tolist(),
            row["episode_id"],
        ])

        self.sample_count += 1

        # Start a new episode after automatic reset.

        if done:

            self.episode_id += 1

        # Flush every one second of simulation.

        if self.sample_count % 50 == 0:

            self.flush()

    # ========================================================
    # 7. FILE MANAGEMENT
    # ========================================================

    def flush(self) -> None:

        self.states_file.flush()

        self.polygon_file.flush()

        self.cycle_file.flush()

    def write_metadata(self) -> None:

        metadata = {
            **self.metadata,
            "sample_count": self.sample_count,
            "simulation_time_s": (
                self.sample_count * self.dt
            ),
        }

        with (
            self.output_dir / "metadata.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
            )

    def close(self) -> None:

        if self.closed:

            return

        self.flush()

        self.states_file.close()

        self.polygon_file.close()

        self.cycle_file.close()

        self.write_metadata()

        self.closed = True

        print(
            f"[LOGGER] Saved {self.sample_count} samples."
        )

        print(
            f"[LOGGER] Simulation time: "
            f"{self.sample_count * self.dt:.3f} s"
        )

        print(
            f"[CSV] {self.output_dir / 'states.csv'}"
        )

        print(
            f"[CSV] {self.output_dir / 'support_polygon.csv'}"
        )

        print(
            f"[CSV] {self.output_dir / 'walking_limit_cycle.csv'}"
        )

        print(
            f"[JSON] {self.output_dir / 'metadata.json'}"
        )


# ============================================================
# 8. LOGGING ENVIRONMENT WRAPPER
# ============================================================

class LoggingVecEnvWrapper(RslRlVecEnvWrapper):
    """Add CSV logging without modifying ModelBasedEnv."""

    def __init__(
        self,
        env,
        *,
        mode: str,
        vx: float,
        seed: int,
        checkpoint: Path | None,
    ) -> None:

        self.walk_logger = None

        super().__init__(
            env,
            clip_actions=None,
        )

        self.walk_logger = WalkLogger(
            self.unwrapped,
            mode=mode,
            vx=vx,
            seed=seed,
            checkpoint=checkpoint,
        )

    @torch.no_grad()
    def step(
        self,
        actions: torch.Tensor,
    ):

        # Capture the exact Model-Based reference
        # and residual action before advancing physics.

        snapshot = (
            self.walk_logger.capture_before_step(
                actions
            )
        )

        obs, reward, dones, extras = (
            super().step(actions)
        )

        self.walk_logger.record_after_step(
            snapshot=snapshot,
            reward=reward,
            dones=dones,
        )

        return (
            obs,
            reward,
            dones,
            extras,
        )

    def reset(self):

        result = super().reset()

        # Track manual resets from the native viewer.

        if (
            self.walk_logger is not None
            and self.walk_logger.sample_count > 0
        ):

            self.walk_logger.episode_id += 1

        return result

    def close_logger(self) -> None:

        if self.walk_logger is not None:

            self.walk_logger.close()

    def close(self) -> None:

        try:

            self.close_logger()

        finally:

            super().close()