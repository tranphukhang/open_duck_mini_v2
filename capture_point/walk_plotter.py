
"""Ghi dữ liệu trong RAM và hiển thị đồ thị Open Duck Mini V2.

Sử dụng cho:
    run_walk_load_on.py
    run_walk_load_off.py

Không ghi CSV, PNG hoặc các tệp kết quả.

Đồng bộ thời điểm lấy mẫu:
    out = controller.step(data, cmd)
    data.ctrl[...] = out.q_cmd[0]

    for ...:
        mujoco.mj_step(model, data)

    plotter.record(out, data, cmd)

Dữ liệu tham chiếu và thực tế được lấy tại t[k+1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


JOINT_NAMES = (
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
)


# ============================================================
# Data structure
# ============================================================

@dataclass
class WalkPlotData:

    time: np.ndarray

    # CoM position in planning frame {P}
    com_plan: np.ndarray
    com_actual: np.ndarray

    # CoM velocity
    velocity_ref: np.ndarray
    velocity_actual: np.ndarray

    # Joint position
    joint_ref_ik: np.ndarray
    joint_actual: np.ndarray

    # DCM in planning frame {P}
    dcm_plan: np.ndarray
    dcm_actual: np.ndarray


# ============================================================
# Walk Plotter
# ============================================================

class WalkPlotter:

    def __init__(
        self,
        controller: Any,
        env_index: int = 0,
        case_name: str = "LOAD ON",
    ):

        if not controller.initialized:
            raise ValueError(
                "Phải gọi controller.reset() trước WalkPlotter()."
            )

        if not 0 <= env_index < controller.n:
            raise ValueError(
                "env_index vượt khỏi batch của controller."
            )

        self.controller = controller
        self.env_index = int(env_index)
        self.case_name = str(case_name)

        model = controller.model

        # Địa chỉ qpos của 10 khớp.
        self.qpos_addresses = np.array(
            [
                int(model.jnt_qposadr[model.joint(j).id])
                for j in JOINT_NAMES
            ],
            dtype=int,
        )

        # Thông số LIPM.
        self.lipm_height = float(controller.lipm_height)
        self.omega = float(controller.capture_point.omega)

        if not np.isfinite(self.omega) or self.omega <= 0:
            raise ValueError(
                "omega LIPM phải hữu hạn và dương."
            )

        # Lưu dữ liệu trong RAM.
        self._samples: list[
            dict[str, np.ndarray | float]
        ] = []

        self.figures = []

    # ========================================================
    # Convert Torch/NumPy to independent NumPy array
    # ========================================================

    @staticmethod
    def _to_numpy(value):

        if hasattr(value, "detach"):
            return value.detach().cpu().numpy().copy()

        return np.asarray(value).copy()

    # ========================================================
    # Record simulation data
    # ========================================================

    def record(
        self,
        output: Any,
        data: Any,
        velocity_cmd: Any,
    ) -> None:

        """
        Ghi dữ liệu sau khi MuJoCo tiến đến t[k+1].

        output:
            WalkOutput từ controller.step().

        data:
            MuJoCo MjData sau mj_step().

        velocity_cmd:
            Vận tốc đặt [vx, vy].
        """

        ds = (
            list(data)
            if isinstance(data, (tuple, list))
            else [data]
        )

        if len(ds) != self.controller.n:
            raise ValueError(
                "Số lượng MjData khác num_envs của controller."
            )

        i = self.env_index
        d = ds[i]

        # ----------------------------------------------------
        # 1. Reference velocity from user command
        # ----------------------------------------------------

        cmd = np.asarray(
            self._to_numpy(velocity_cmd),
            dtype=np.float64,
        )

        if cmd.shape == (2,):
            cmd_i = cmd

        elif cmd.shape == (self.controller.n, 2):
            cmd_i = cmd[i]

        else:
            raise ValueError(
                "velocity_cmd phải có kích thước (2,) hoặc (B,2)."
            )

        # ----------------------------------------------------
        # 2. Ground Truth after physics step
        # ----------------------------------------------------

        gt = self.controller.estimator.update(ds)

        if not bool(gt.valid[i].item()):
            raise FloatingPointError(
                "Ground Truth không hữu hạn khi ghi đồ thị."
            )

        # ----------------------------------------------------
        # 3. Express actual CoM in planning coordinates
        # ----------------------------------------------------

        # Sử dụng vị trí chân tham chiếu tại t[k+1].
        # Không sử dụng planner.feet_start tại đầu bước.
        #
        # Điều này giúp đồng bộ vị trí bàn chân với trạng
        # thái tiếp xúc tại thời điểm chuyển SSP -> DSP.

        feet_plan = output.feet_des[i]

        support = output.contact[i].to(
            dtype=feet_plan.dtype
        )

        weight_sum = float(support.sum().item())

        if weight_sum < 1:
            raise ValueError(
                "Không có chân hỗ trợ theo Contact Scheduler."
            )

        # CoM thực tế quy chiếu theo vị trí chân hỗ trợ
        # trong hệ tọa độ lập kế hoạch {P}.
        actual_in_plan = (
            (
                (
                    feet_plan
                    + gt.com_relative_to_feet[i]
                )
                * support[:, None]
            ).sum(dim=0)
            / support.sum()
        )

        # ----------------------------------------------------
        # 4. CoM position
        # ----------------------------------------------------

        com_plan = np.asarray(
            self._to_numpy(output.com_des[i]),
            dtype=np.float64,
        )

        com_actual = np.asarray(
            self._to_numpy(actual_in_plan),
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # 5. CoM velocity
        # ----------------------------------------------------

        vel_actual = np.asarray(
            self._to_numpy(gt.com_vel[i, :2]),
            dtype=np.float64,
        )

        # MPC đã cập nhật com_state đến t[k+1].
        vel_plan = np.asarray(
            self._to_numpy(
                self.controller.com_state[i, :, 1]
            ),
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # 6. DCM calculation
        # ----------------------------------------------------

        # DCM = CoM_xy + CoM_velocity_xy / omega
        #
        # Không sử dụng output.dcm_error vì đại lượng
        # này được tính tại t[k], trước khi physics chạy.

        dcm_plan = (
            com_plan[:2]
            + vel_plan / self.omega
        )

        dcm_actual = (
            com_actual[:2]
            + vel_actual / self.omega
        )

        # ----------------------------------------------------
        # 7. Joint position
        # ----------------------------------------------------

        # Nghiệm IK trước khi bù tải.
        q_ik = np.asarray(
            self._to_numpy(output.q_ik[i]),
            dtype=np.float64,
        )

        # Góc khớp thực tế sau mj_step().
        q_actual = np.asarray(
            d.qpos[self.qpos_addresses],
            dtype=np.float64,
        ).copy()

        # ----------------------------------------------------
        # 8. Check finite values
        # ----------------------------------------------------

        arrays = (
            cmd_i,
            com_plan,
            com_actual,
            vel_actual,
            vel_plan,
            dcm_plan,
            dcm_actual,
            q_ik,
            q_actual,
        )

        if not all(
            np.isfinite(a).all() for a in arrays
        ):
            raise FloatingPointError(
                "Giá trị không hữu hạn khi ghi dữ liệu."
            )

        # ----------------------------------------------------
        # 9. Save sample
        # ----------------------------------------------------

        self._samples.append(
            {
                "time": float(d.time),

                "com_plan": com_plan.copy(),
                "com_actual": com_actual.copy(),

                "velocity_ref": cmd_i.copy(),
                "velocity_actual": vel_actual.copy(),

                "joint_ref_ik": q_ik.copy(),
                "joint_actual": q_actual.copy(),

                "dcm_plan": dcm_plan.copy(),
                "dcm_actual": dcm_actual.copy(),
            }
        )

    # ========================================================
    # Number of samples
    # ========================================================

    @property
    def n_samples(self) -> int:

        return len(self._samples)

    # ========================================================
    # Export data from RAM
    # ========================================================

    def get_data(self) -> WalkPlotData:

        if not self._samples:
            raise RuntimeError(
                "Chưa có dữ liệu. Hãy gọi record() sau mj_step()."
            )

        s = self._samples

        return WalkPlotData(

            time=np.asarray(
                [x["time"] for x in s],
                dtype=np.float64,
            ),

            com_plan=np.stack(
                [x["com_plan"] for x in s]
            ),

            com_actual=np.stack(
                [x["com_actual"] for x in s]
            ),

            velocity_ref=np.stack(
                [x["velocity_ref"] for x in s]
            ),

            velocity_actual=np.stack(
                [x["velocity_actual"] for x in s]
            ),

            joint_ref_ik=np.stack(
                [x["joint_ref_ik"] for x in s]
            ),

            joint_actual=np.stack(
                [x["joint_actual"] for x in s]
            ),

            dcm_plan=np.stack(
                [x["dcm_plan"] for x in s]
            ),

            dcm_actual=np.stack(
                [x["dcm_actual"] for x in s]
            ),
        )

    # ========================================================
    # Plot two signals
    # ========================================================

    @staticmethod
    def _plot_pair(
        ax,
        t,
        ref,
        actual,
        title,
        unit,
        ref_label,
        actual_label,
    ):

        ax.plot(
            t,
            ref,
            linewidth=1.8,
            label=ref_label,
        )

        ax.plot(
            t,
            actual,
            linewidth=1.3,
            label=actual_label,
            alpha=0.88,
        )

        ax.set_title(title)
        ax.set_xlabel("Thời gian (s)")
        ax.set_ylabel(unit)

        ax.grid(True, alpha=0.3)

        # Cố định legend, tránh tính toán lại vị trí tối ưu
        # mỗi khi figure được render.
        ax.legend(
            fontsize=8,
            loc="upper right",
        )

    # ========================================================
    # Create figures
    # ========================================================

    def make_figures(self):

        import matplotlib.pyplot as plt

        a = self.get_data()
        t = a.time

        # ====================================================
        # FIGURE 1: CoM position and velocity
        # ====================================================

        fig1, axes1 = plt.subplots(
            3,
            2,
            figsize=(13.5, 10),
            sharex=True,
        )

        fig1.suptitle(
            f"{self.case_name} | CoM và vận tốc | "
            f"h_LIPM = {self.lipm_height:.4f} m",
            fontweight="bold",
        )

        # CoM X
        self._plot_pair(
            axes1[0, 0],
            t,
            a.com_plan[:, 0],
            a.com_actual[:, 0],
            "x_CoM: kế hoạch / thực tế",
            "x (m)",
            "x_CoM_plan",
            "x_CoM_actual",
        )

        # CoM Y
        self._plot_pair(
            axes1[0, 1],
            t,
            a.com_plan[:, 1],
            a.com_actual[:, 1],
            "y_CoM: kế hoạch / thực tế",
            "y (m)",
            "y_CoM_plan",
            "y_CoM_actual",
        )

        # CoM Z
        self._plot_pair(
            axes1[1, 0],
            t,
            a.com_plan[:, 2],
            a.com_actual[:, 2],
            "z_CoM: cao độ đặt / thực tế",
            "z (m)",
            "z_CoM_plan",
            "z_CoM_actual",
        )

        # Velocity X
        self._plot_pair(
            axes1[1, 1],
            t,
            a.velocity_ref[:, 0],
            a.velocity_actual[:, 0],
            "Velocity X: lệnh / CoM thực tế",
            "vx (m/s)",
            "velocity_x_ref",
            "velocity_x_actual",
        )

        # Velocity Y
        self._plot_pair(
            axes1[2, 0],
            t,
            a.velocity_ref[:, 1],
            a.velocity_actual[:, 1],
            "Velocity Y: lệnh / CoM thực tế",
            "vy (m/s)",
            "velocity_y_ref",
            "velocity_y_actual",
        )

        axes1[2, 1].axis("off")

        fig1.tight_layout(
            rect=(0, 0, 1, 0.95)
        )

        # ====================================================
        # FIGURE 2: Joint positions
        # ====================================================

        fig2, axes2 = plt.subplots(
            5,
            2,
            figsize=(14, 13.5),
            sharex=True,
        )

        fig2.suptitle(
            f"{self.case_name} | "
            "Góc khớp: IK reference / MuJoCo actual\n"
            "Load ON: q_cmd = q_IK + delta_q_load",
            fontweight="bold",
        )

        q_ik_deg = np.rad2deg(
            a.joint_ref_ik
        )

        q_actual_deg = np.rad2deg(
            a.joint_actual
        )

        for j, name in enumerate(JOINT_NAMES):

            ax = axes2.flat[j]

            self._plot_pair(
                ax,
                t,
                q_ik_deg[:, j],
                q_actual_deg[:, j],
                name,
                "Góc (deg)",
                "joint_ref_IK",
                "joint_actual",
            )

        fig2.tight_layout(
            rect=(0, 0, 1, 0.94)
        )

        # ====================================================
        # FIGURE 3: DCM
        # ====================================================

        fig3, axes3 = plt.subplots(
            1,
            2,
            figsize=(13, 4.5),
            sharex=True,
        )

        fig3.suptitle(
            f"{self.case_name} | DCM: kế hoạch / thực tế | "
            f"omega = {self.omega:.4f} s^-1",
            fontweight="bold",
        )

        # DCM X
        self._plot_pair(
            axes3[0],
            t,
            a.dcm_plan[:, 0],
            a.dcm_actual[:, 0],
            "DCM X: kế hoạch / thực tế",
            "DCM X (m)",
            "DCM_x_plan",
            "DCM_x_actual",
        )

        # DCM Y
        self._plot_pair(
            axes3[1],
            t,
            a.dcm_plan[:, 1],
            a.dcm_actual[:, 1],
            "DCM Y: kế hoạch / thực tế",
            "DCM Y (m)",
            "DCM_y_plan",
            "DCM_y_actual",
        )

        fig3.tight_layout(
            rect=(0, 0, 1, 0.92)
        )

        # ====================================================
        # Return all figures
        # ====================================================

        self.figures = [
            fig1,
            fig2,
            fig3,
        ]

        return self.figures

    # ========================================================
    # Show figures
    # ========================================================

    def show(self, block: bool = True):

        import matplotlib.pyplot as plt

        self.make_figures()

        plt.show(block=block)

        if not block:

            # Khởi động event loop cho Matplotlib.
            plt.pause(0.1)

        return self.figures
