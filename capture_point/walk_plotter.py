"""RAM-only plotting for the three Open Duck Mini V2 compensation experiments.

Called by run_common.py after each physics interval. Matplotlib is imported
only when figures are created, after the MuJoCo viewer has closed.

Positions: support-anchored planning coordinates, consistent with run_common.
DCM: planned CoM + MPC velocity/omega; actual anchored CoM + GT velocity/omega.
The plotted DCM is not output.dcm_error, which belongs to the previous tick.
No filtering, shifting, CSV export or image saving is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

JOINT_NAMES = (
    "L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee", "L_ankle",
    "R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee", "R_ankle",
)

CASE_NAMES = {
    "baseline": "Baseline",
    "gravity_compensation": "Gravity Compensation",
    "gravity_wrench_compensation": "Gravity & Wrench Compensation",
}


@dataclass
class WalkPlotData:
    """One row per control interval; angles in rad, torques in N*m."""
    time: np.ndarray
    com_plan: np.ndarray             # (T,3), m
    com_actual: np.ndarray           # (T,3), support-anchored, m
    velocity_ref: np.ndarray         # (T,2), user command, m/s
    velocity_actual: np.ndarray      # (T,2), GT CoM, m/s
    joint_ref_ik: np.ndarray         # (T,10), before compensation
    joint_actual: np.ndarray         # (T,10), measured joint angle
    dcm_plan: np.ndarray             # (T,2), m
    dcm_actual: np.ndarray           # (T,2), m
    velocity_plan: np.ndarray        # (T,2), MPC velocity, m/s
    joint_cmd: np.ndarray            # (T,10), final clipped/held command
    delta_q_load: np.ndarray         # (T,10), theoretical offset before clipping
    tau_gravity: np.ndarray          # (T,10), used gravity term
    tau_contact: np.ndarray          # (T,10), external contact torque, NOT negated
    tau_load: np.ndarray             # (T,10), unscaled tau_g - tau_contact
    tau_actual: np.ndarray           # (T,10), actuator torque at last physics substep, N*m
    contact: np.ndarray              # (T,2), planned support flags
    zmp_plan: np.ndarray             # (T,2), LIPM-MPC ZMP, m
    valid: np.ndarray                # (T,), controller validity flag
    compensation_mode: np.ndarray    # (T,), mode for each recorded sample


class WalkPlotter:
    def __init__(self, controller: Any, env_index: int = 0,
                 case_name: str | None = None):
        if not controller.initialized:
            raise ValueError("Call controller.reset() before WalkPlotter().")
        if not 0 <= env_index < controller.n:
            raise ValueError("env_index outside controller batch")
        self.controller = controller
        self.env_index = int(env_index)
        mode = controller.compensation_mode
        self.case_name = str(case_name if case_name is not None else CASE_NAMES[mode])
        model = controller.model
        self.qpos_addresses = np.array([
            int(model.jnt_qposadr[model.joint(j).id]) for j in JOINT_NAMES
        ], dtype=int)
        # qfrc_actuator is indexed by DOF (nv), not by qpos (nq).
        self.dof_addresses = np.array([
            int(model.jnt_dofadr[model.joint(j).id]) for j in JOINT_NAMES
        ], dtype=int)
        # Read each actuator's force limits from the loaded MJCF.
        # For the current one-actuator-per-hinge model, joint torque is
        # actuator force multiplied by the signed transmission gear.
        self.torque_limits = np.full((len(JOINT_NAMES), 2), np.nan)
        for j, name in enumerate(JOINT_NAMES):
            aid = int(model.actuator(name).id)
            jid = int(model.joint(name).id)
            if int(model.actuator_trnid[aid, 0]) != jid:
                raise ValueError(f"Actuator {name} does not drive the expected joint")
            if bool(model.actuator_forcelimited[aid]):
                force_range = np.asarray(model.actuator_forcerange[aid], dtype=float)
                gear = float(model.actuator_gear[aid, 0])
                self.torque_limits[j] = np.sort(gear * force_range)

        self.lipm_height = float(controller.lipm_height)
        self.omega = float(controller.capture_point.omega)
        if not np.isfinite(self.omega) or self.omega <= 0:
            raise ValueError("LIPM omega must be finite and positive")
        self._samples: list[dict[str, Any]] = []
        self.figures = []

    @staticmethod
    def _to_numpy(value):
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy().copy()
        return np.asarray(value).copy()

    @classmethod
    def _float_array(cls, value):
        return np.asarray(cls._to_numpy(value), dtype=np.float64)

    def record(self, output: Any, data: Any, velocity_cmd: Any) -> None:
        """Record one sample after physics, using the immediately preceding output."""
        ds = list(data) if isinstance(data, (tuple, list)) else [data]
        if len(ds) != self.controller.n:
            raise ValueError("MjData count differs from num_envs")
        i = self.env_index
        d = ds[i]
        cmd = self._float_array(velocity_cmd)
        if cmd.shape == (2,):
            cmd_i = cmd
        elif cmd.shape == (self.controller.n, 2):
            cmd_i = cmd[i]
        else:
            raise ValueError("velocity_cmd must have shape (2,) or (B,2)")

        gt = self.controller.estimator.update(ds)
        if not bool(gt.valid[i].item()):
            raise FloatingPointError("Non-finite Ground Truth")

        # Same reference-foot anchoring as run_common.py, at t[k+1].
        # Use planned support, not measured collision/contact flags.
        feet_plan = output.feet_des[i]
        support = output.contact[i].to(dtype=feet_plan.dtype)
        if float(support.sum().item()) < 1:
            raise ValueError("No planned supporting foot")
        actual_in_plan = (
            ((feet_plan + gt.com_relative_to_feet[i]) * support[:, None]).sum(dim=0)
            / support.sum()
        )
        com_plan = self._float_array(output.com_des[i])
        com_actual = self._float_array(actual_in_plan)
        vel_actual = self._float_array(gt.com_vel[i, :2])
        vel_plan = self._float_array(self.controller.com_state[i, :, 1])
        dcm_plan = com_plan[:2] + vel_plan / self.omega
        dcm_actual = com_actual[:2] + vel_actual / self.omega

        # q_cmd is the actual command delivered by the runner; q_ik is the
        # uncompensated target. Theoretical delta_q may differ from q_cmd-q_ik
        # because the controller applies joint limits or holds the last command.
        sample = {
            "time": float(d.time),
            "com_plan": com_plan,
            "com_actual": com_actual,
            "velocity_ref": cmd_i.copy(),
            "velocity_actual": vel_actual,
            "joint_ref_ik": self._float_array(output.q_ik[i]),
            "joint_actual": self._float_array(d.qpos[self.qpos_addresses]),
            "dcm_plan": dcm_plan,
            "dcm_actual": dcm_actual,
            "velocity_plan": vel_plan,
            "joint_cmd": self._float_array(output.q_cmd[i]),
            "delta_q_load": self._float_array(output.delta_q_load[i]),
            "tau_gravity": self._float_array(output.tau_gravity[i]),
            "tau_contact": self._float_array(output.tau_contact[i]),
            "tau_load": self._float_array(output.tau_load[i]),
            # Actuator torque computed in the last mj_step, not net joint load.
            "tau_actual": self._float_array(d.qfrc_actuator[self.dof_addresses]),
            "contact": self._to_numpy(output.contact[i]).astype(bool),
            "zmp_plan": self._float_array(output.zmp[i]),
            "valid": bool(output.valid[i].item()),
            "compensation_mode": str(output.compensation_mode),
        }
        for key, value in sample.items():
            if key != "compensation_mode" and not np.isfinite(value).all():
                raise FloatingPointError(f"Non-finite plot data: {key}")
        self._samples.append(sample)

    @property
    def n_samples(self) -> int:
        return len(self._samples)

    def get_data(self) -> WalkPlotData:
        """Return independent NumPy arrays; no file I/O."""
        if not self._samples:
            raise RuntimeError("No data; call record() after mj_step().")
        return WalkPlotData(**{
            key: np.stack([sample[key] for sample in self._samples])
            for key in WalkPlotData.__dataclass_fields__
        })

    @staticmethod
    def _style_axis(ax, title, unit):
        ax.set(title=title, xlabel="Thời gian (s)", ylabel=unit)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    def _plot_limit_lines(self, ax, j):
        """Draw the actuator's lower/upper torque bounds, if force-limited."""
        lower, upper = self.torque_limits[j]
        if not np.isfinite([lower, upper]).all():
            return
        ax.axhline(upper, color="black", linestyle="--", linewidth=1.1,
                   alpha=0.8, label="Torque limit")
        ax.axhline(lower, color="black", linestyle="--", linewidth=1.1,
                   alpha=0.8, label="_nolegend_")

    @classmethod
    def _plot_pair(cls, ax, t, ref, actual, title, unit, ref_label, actual_label):
        ax.plot(t, ref, linewidth=1.8, label=ref_label)
        ax.plot(t, actual, linewidth=1.3, label=actual_label, alpha=0.88)
        cls._style_axis(ax, title, unit)

    def make_figures(self):
        import matplotlib.pyplot as plt

        a = self.get_data()
        t = a.time
        # Do not leave duplicate figures when show() is called again.
        for fig in self.figures:
            plt.close(fig)

        # Figure 1: original CoM and velocity plots. Command and MPC velocity
        # are distinct; retain the former and add the latter as a dashed line.
        fig1, axes1 = plt.subplots(3, 2, figsize=(13.5, 10), sharex=True,
                                  constrained_layout=False)
        fig1.suptitle(f"{self.case_name} | CoM và vận tốc | h_LIPM = {self.lipm_height:.4f} m",
                      fontweight="bold")
        for j, (ax, name) in enumerate(zip(
                [axes1[0, 0], axes1[0, 1], axes1[1, 0]], "xyz")):
            self._plot_pair(ax, t, a.com_plan[:, j], a.com_actual[:, j],
                            f"{name}_CoM: kế hoạch / thực tế", f"{name} (m)",
                            f"{name}_CoM_plan", f"{name}_CoM_actual")
        for j, (ax, name) in enumerate(zip([axes1[1, 1], axes1[2, 0]], "xy")):
            ax.plot(t, a.velocity_ref[:, j], linewidth=1.8, label=f"v{name}_ref (lệnh)")
            ax.plot(t, a.velocity_actual[:, j], linewidth=1.3, label=f"v{name}_actual")
            ax.plot(t, a.velocity_plan[:, j], "--", linewidth=1.2, label=f"v{name}_MPC")
            self._style_axis(ax, f"Velocity {name.upper()}", f"v{name} (m/s)")
        axes1[2, 1].axis("off")
        fig1.tight_layout(rect=(0, 0, 1, 0.95))

        # Figure 2: joint tracking against both the IK target and actual command.
        fig2, axes2 = plt.subplots(5, 2, figsize=(14, 13.5), sharex=True,
                                  constrained_layout=False)
        fig2.suptitle(f"{self.case_name} | Góc khớp: IK / lệnh gửi / thực tế",
                      fontweight="bold")
        q_ik = np.rad2deg(a.joint_ref_ik)
        q_cmd = np.rad2deg(a.joint_cmd)
        q_actual = np.rad2deg(a.joint_actual)
        same_target = np.array_equal(a.joint_ref_ik, a.joint_cmd)
        for j, name in enumerate(JOINT_NAMES):
            ax = axes2.flat[j]
            ax.plot(t, q_ik[:, j], linewidth=1.8,
                    label="q_IK = q_cmd" if same_target else "q_IK")
            ax.plot(t, q_actual[:, j], linewidth=1.3, label="q_actual")
            if not same_target:
                ax.plot(t, q_cmd[:, j], "--", linewidth=1.2, label="q_cmd")
            self._style_axis(ax, name, "Góc (deg)")
        for ax in axes2[:-1, :].flat:
            ax.set_xlabel("")
        fig2.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        # Figure 3: no extra filtering or sample offset.
        fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True,
                                  constrained_layout=False)
        fig3.suptitle(f"{self.case_name} | DCM | omega = {self.omega:.4f} s^-1",
                      fontweight="bold")
        for j, name in enumerate("xy"):
            self._plot_pair(axes3[j], t, a.dcm_plan[:, j], a.dcm_actual[:, j],
                            f"DCM {name.upper()}: kế hoạch / thực tế",
                            f"DCM {name.upper()} (m)", f"DCM_{name}_plan", f"DCM_{name}_actual")
        fig3.tight_layout(rect=(0, 0, 1, 0.92))

        # Figure 4: only the terms selected by the compensation mode, before
        # alpha scaling and clipping. No line is a measured actuator torque.
        fig4, axes4 = plt.subplots(5, 2, figsize=(14, 13.5), sharex=True,
                                  constrained_layout=False)
        fig4.suptitle(f"{self.case_name} | Mô-men bù tải (chưa nhân alpha)\n"
                      "tau_load = tau_gravity - tau_contact; thành phần không dùng = 0",
                      fontweight="bold")
        for j, name in enumerate(JOINT_NAMES):
            ax = axes4.flat[j]
            ax.plot(t, a.tau_gravity[:, j], linewidth=1.5, label="tau_gravity")
            ax.plot(t, -a.tau_contact[:, j], linewidth=1.3, label="-tau_contact")
            ax.plot(t, a.tau_load[:, j], "--", linewidth=1.6, label="tau_load")
            # Reference only: tau_load is unscaled feedforward, not total torque.
            self._plot_limit_lines(ax, j)
            self._style_axis(ax, name, "Mô-men (N·m)")
        for ax in axes4[:-1, :].flat:
            ax.set_xlabel("")
        fig4.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.2)

        # Figure 5: actual actuator torque, independent of compensation mode.
        # Pair left/right joints by row without changing the stored joint order.
        fig5, axes5 = plt.subplots(5, 2, figsize=(14, 12), sharex=True,
                                  constrained_layout=False)
        fig5.suptitle(f"{self.case_name} | Mô-men thực tế do servo tạo ra",
                      fontweight="bold")
        for j, name in enumerate(JOINT_NAMES):
            ax = axes5[j % 5, j // 5]
            ax.plot(t, a.tau_actual[:, j], linewidth=1.5, label="tau_actual")
            ax.axhline(0, color="0.5", linewidth=0.8, linestyle=":")
            self._plot_limit_lines(ax, j)
            self._style_axis(ax, name, "Mô-men (N·m)")
            if j % 5 != 4:
                ax.set_xlabel("")
        fig5.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        self.figures = [fig1, fig2, fig3, fig4, fig5]
        return self.figures

    def show(self, block: bool = True):
        import matplotlib.pyplot as plt
        self.make_figures()
        # run_common invokes this after the viewer context has exited.
        # Matplotlib owns its event loop; no plt.pause or viewer.sync here.
        plt.show(block=block)
        return self.figures
