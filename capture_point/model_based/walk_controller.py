"""Gait controller for Open Duck Mini V2, 50 Hz.

Pipeline: batched GT tensors -> Scheduler -> Footstep/reanchor/CP -> ZMP/LIPM-MPC
          -> Swing -> Whole-Body IK -> Load Compensation.

All references use {P}, with axes parallel to MuJoCo {W}.
No direct MPC state feedback. GT affects CP and reanchor_x only.
No mj_step() here: the runner advances physics between controller ticks.
Reset reads base pose and joint angles once; WBIK warm start is uncompensated.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import math
import torch

from .contact_scheduler import ContactScheduler
from .footstep_planner import FootstepPlanner
from .capture_point import CapturePoint
from .zmp_generator import ZMPGenerator
from .lipm_mpc import LIPMMPC
from .swing_trajectory import SwingTrajectoryGenerator
from .robot_kinematics import RobotKinematics
from .whole_body_IK import WholeBodyIK
from .load_compensation import (
    LoadCompensation, LoadCompensationParams,
    CompensationMode, COMPENSATION_MODES,
)
from .state_estimate import GroundTruthStateEstimator, GroundTruthState, RobotState


JOINT_NAMES = (
    "L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee", "L_ankle",
    "R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee", "R_ankle",
)


@dataclass
class WalkConfig:
    dt: float = 0.02
    period_phase: float = 0.4
    double_support: float = 0.1
    swing_height: float = 0.01
    horizon: int = 80
    num_footsteps: int = 14

    # CP landing correction and ZMP/LIPM-MPC; no direct MPC state feedback.
    step_gain: tuple[float, float] = (0.3, 0.3)
    step_deadzone: tuple[float, float] = (0.005, 0.005)  # m, after CP gain
    step_limit: tuple[float, float] = (0.10, 0.10)
    min_step_width: float = 0.12
    zmp_offset_x: float = 0.005
    zmp_offset_y_out: float = 0.007
    q_zmp: float = 1.0
    q_vel: float = 1e-3
    r_jerk: float = 1e-6
    reanchor_x: bool = True

    ik_initial_iterations: int = 8
    ik_warm_iterations: int = 1

    # Feedforward load compensation parameters.
    load_gain: float = 1.0        # alpha: 0..1
    servo_kp: float = 13.37       # N*m/rad, MJCF v5
    cop_moment: bool = True
    gravity: float = 9.81

    # Select one of the three experimental cases. Default is full compensation.
    compensation_mode: CompensationMode = "gravity_wrench_compensation"

    def __post_init__(self):
        if self.dt <= 0 or self.period_phase <= 0:
            raise ValueError("dt and period_phase must be > 0")
        if not (0 < self.double_support < 0.5):
            raise ValueError("double_support must be in (0, 0.5)")
        if self.horizon < 2 or self.num_footsteps < 4:
            raise ValueError("horizon >= 2 and num_footsteps >= 4 are required")
        if self.ik_initial_iterations < 1 or self.ik_warm_iterations < 1:
            raise ValueError("IK iteration counts must be >= 1")
        if not (0.0 <= self.load_gain <= 1.0):
            raise ValueError("load_gain must lie in [0, 1]")
        if self.servo_kp <= 0 or self.gravity <= 0:
            raise ValueError("servo_kp and gravity must be positive")
        if self.compensation_mode not in COMPENSATION_MODES:
            raise ValueError(f"Invalid compensation_mode {self.compensation_mode!r}; "
                             f"expected one of {COMPENSATION_MODES}")


@dataclass
class WalkOutput:
    """Outputs for command at t_(k+1), all batched. Foot order L,R."""
    q_cmd: torch.Tensor           # (B,10), commanded rad, clipped to joint limits
    q_ik: torch.Tensor            # (B,10), WBIK before load compensation
    delta_q_load: torch.Tensor    # (B,10), un-clipped offset rad; zero in baseline
    tau_load: torch.Tensor        # (B,10), N*m; zero in baseline
    com_des: torch.Tensor         # (B,3), planned CoM in {P}
    feet_des: torch.Tensor        # (B,2,3), planned feet at t_(k+1) in {P}
    contact: torch.Tensor         # (B,2), planned contact at t_(k+1)
    zmp: torch.Tensor             # (B,2), MPC-estimated ZMP at t_(k+1)
    zmp_ref: torch.Tensor         # (B,N,2), ZMP preview for MPC
    dcm_error: torch.Tensor       # (B,2), measured - planned at t_k
    reanchor_dx: torch.Tensor     # (B,), shift of planned x at new step
    j_now: torch.Tensor          # (B,), step index at t_k
    valid: torch.Tensor          # (B,), finite GT and IK result

    # Inactive terms are zero, not measured physical loads.
    compensation_mode: CompensationMode
    tau_gravity: torch.Tensor     # (B,10), gravity compensation
    tau_contact: torch.Tensor     # (B,10), external contact torque
    contact_forces_pred: torch.Tensor  # (B,2,3), predicted GRF in {P}, N; L,R
    total_force_pred: torch.Tensor     # (B,3), predicted total GRF in {P}, N
    contact_moments_pred: torch.Tensor # (B,2,3), external moment at IK sites, N*m
    contact_moment_sites_pred: torch.Tensor # (B,2,3), IK foot site positions in {P}, m

    # CP diagnostics at t_k (before MPC and physics), in metres.
    cp_time: torch.Tensor           # (B,), scheduler time at calculation
    cp_raw: torch.Tensor            # (B,2), K_CP * DCM error
    cp_deadzone: torch.Tensor       # (B,2), after dead zone
    cp_limited: torch.Tensor        # (B,2), after saturation
    cp_landing_offset: torch.Tensor # (B,2), stored landing minus nominal
    cp_adjust_allowed: torch.Tensor # (B,), landing update permitted this tick

    # Adaptive parameters used by this command. No joint-space residual.
    cp_gain: torch.Tensor          # (B,2)
    swing_height: torch.Tensor     # (B,), latched amplitude in m
    swing_started: torch.Tensor    # (B,), planned DSP -> SSP transition


class WalkController:
    """Orchestrate existing gait modules without rewriting their algorithms.

    Use WalkConfig(compensation_mode="baseline") or
    "gravity_compensation" or "gravity_wrench_compensation".
    Runtime mode selection: ctrl.set_compensation_mode(mode).
    """

    def __init__(
        self,
        model,
        num_envs: int = 1,
        config: Optional[WalkConfig] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.model = model
        self.n = int(num_envs)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.cfg = config if config is not None else WalkConfig()
        c = self.cfg

        self.kin = RobotKinematics(model, device=self.device)
        self.estimator = GroundTruthStateEstimator(model, device=self.device)
        self.scheduler = ContactScheduler(
            dt=c.dt, period_phase=c.period_phase,
            double_support=c.double_support, num_envs=self.n, device=self.device,
        )
        self.planner = FootstepPlanner(
            num_envs=self.n, period_phase=c.period_phase,
            num_footsteps=c.num_footsteps, device=self.device,
        )
        self.zmp_generator = ZMPGenerator(
            zmp_offset_x=c.zmp_offset_x, zmp_offset_y_out=c.zmp_offset_y_out,
            horizon=c.horizon,
        )
        self.swing = SwingTrajectoryGenerator(
            period_phase=c.period_phase, double_support=c.double_support,
            swing_height=c.swing_height,
        )
        self.ik = WholeBodyIK(self.kin)
        self.load_comp = LoadCompensation(
            self.kin,
            LoadCompensationParams(
                gravity=c.gravity, load=c.load_gain, servo_kp=c.servo_kp,
                cop_moment=c.cop_moment, zmp_offset_out=c.zmp_offset_y_out,
            ),
        )
        self.capture_point: CapturePoint | None = None
        self.mpc: LIPMMPC | None = None
        self.lipm_height: float | None = None
        self.initialized = False
        self.set_compensation_mode(c.compensation_mode)
        self._joint_qpos_adr = [
            int(model.jnt_qposadr[model.joint(name).id]) for name in JOINT_NAMES
        ]

        self.com_state: torch.Tensor | None = None
        self.com_z: torch.Tensor | None = None
        self.q_home: torch.Tensor | None = None
        self.foot_rot0: torch.Tensor | None = None
        self.ik_base_pos: torch.Tensor | None = None
        self.ik_base_rot: torch.Tensor | None = None
        self.ik_q: torch.Tensor | None = None
        self.ik_ks = None
        self.last_step: torch.Tensor | None = None
        self.contact: torch.Tensor | None = None
        self.last_q_cmd: torch.Tensor | None = None
        self._first_ik: torch.Tensor | None = None  # (B,), diagnostic mask
        # CPU metadata changes only at reset boundaries; no GPU scalar reads
        # or dynamic index extraction in the control tick.
        self._pending_initial: set[int] = set()
        self._initial_ids: torch.Tensor | None = None
        self._warm_ids: torch.Tensor | None = None

        # Two-stage tick: prepare the planning frame and observation at t_k,
        # then apply the policy's parameters before CP/MPC/Swing/IK.
        self._prepared_tick = None
        self.com_position_error = torch.zeros(self.n, 2, device=self.device)
        self.com_velocity_error = torch.zeros_like(self.com_position_error)
        self.applied_cp_gain = torch.tensor(c.step_gain, dtype=torch.float32,
                                          device=self.device).expand(self.n, 2).clone()
        self.applied_swing_height = torch.full((self.n,), c.swing_height,
                                               dtype=torch.float32, device=self.device)

    def set_compensation_mode(self, mode: CompensationMode) -> None:
        """Select one of the three modes without resetting the gait state."""
        if mode not in COMPENSATION_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {COMPENSATION_MODES}")
        self.compensation_mode = mode

    @staticmethod
    def _remove_yaw(foot_rot: torch.Tensor) -> torch.Tensor:
        """Remove world-z yaw; match author's remove_yaw(ks.site_rot)."""
        yaw = torch.atan2(foot_rot[..., 1, 0], foot_rot[..., 0, 0])
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        zero, one = torch.zeros_like(cs), torch.ones_like(cs)
        rz = torch.stack((
            cs, sn, zero,
            -sn, cs, zero,
            zero, zero, one,
        ), dim=-1).reshape(*yaw.shape, 3, 3)
        return rz @ foot_rot

    def _data_list(self, data):
        ds = list(data) if isinstance(data, (list, tuple)) else [data]
        if len(ds) != self.n:
            raise ValueError(f"Expected {self.n} MuJoCo MjData objects, got {len(ds)}")
        return ds

    def _command(self, cmd) -> torch.Tensor:
        """Accept (2,) or (B,2) desired horizontal velocity in m/s."""
        val = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)
        if val.shape == (2,):
            val = val.unsqueeze(0).expand(self.n, -1)
        if val.shape != (self.n, 2):
            raise ValueError(f"cmd must have shape (2,) or ({self.n},2)")
        finite = torch.isfinite(val).all(dim=1)
        # Preserve the legacy CPU error behavior. On CUDA, isolate a bad
        # command to its own environment without synchronizing every tick.
        if val.device.type == "cpu" and not bool(finite.all()):
            raise ValueError("cmd must be finite")
        return torch.where(finite[:, None], val, torch.zeros_like(val)), finite

    def _check_state(self, state: GroundTruthState, *, full=False):
        """Validate the tensor interface without reading GPU values on the CPU."""
        shapes = {"com_pos": (self.n, 3), "com_vel": (self.n, 3),
                  "feet_pos": (self.n, 2, 3), "com_relative_to_feet": (self.n, 2, 3),
                  "valid": (self.n,)}
        if full:
            shapes.update(base_pos=(self.n, 3), base_rot=(self.n, 3, 3),
                          joint_pos=(self.n, 10))
        for name, shape in shapes.items():
            x = getattr(state, name)
            dtype = torch.bool if name == "valid" else torch.float32
            # torch.device('cuda') has no index; use actual scheduler device.
            if (not isinstance(x, torch.Tensor) or x.shape != shape or
                    x.device != self.scheduler.t.device or x.dtype != dtype):
                raise ValueError(f"state.{name} must be {shape}, {dtype}, on {self.scheduler.t.device}")

    def _build_mpc(self, h: float):
        self.lipm_height = h
        self.capture_point = CapturePoint(
            com_height=h, step_gain=self.cfg.step_gain,
            step_limit=self.cfg.step_limit,
            step_deadzone=self.cfg.step_deadzone,
            min_step_width=self.cfg.min_step_width, device=self.device,
        )
        self.mpc = LIPMMPC(
            com_height=h, dt=self.cfg.dt, horizon=self.cfg.horizon,
            q_zmp=self.cfg.q_zmp, q_vel=self.cfg.q_vel,
            r_jerk=self.cfg.r_jerk, device=self.device,
        )
        self.mpc.build_model()
        self.mpc.build_state_prediction()
        self.mpc.build_output_prediction()
        self.mpc.precompute_gains()

    @staticmethod
    def _slice_kin_state(ks, ids):
        """KinState is a dataclass whose fields are all batched tensors."""
        return type(ks)(**{f.name: getattr(ks, f.name)[ids] for f in fields(ks)})

    @staticmethod
    def _assign_kin_state(dst, ids, src):
        for f in fields(dst):
            getattr(dst, f.name)[ids] = getattr(src, f.name)

    def _prepare_ik_groups(self, *, full=False, ids=None):
        """Cache index groups once per reset, not once per control tick.

        Reset IDs may originate on CUDA; copying them to CPU here is an
        intentional reset-time synchronization. Multiple resets before the
        next tick accumulate in the pending set.
        """
        if full:
            self._pending_initial = set(range(self.n))
        else:
            self._pending_initial.update(ids.detach().cpu().tolist())
        count = len(self._pending_initial)
        if count == 0 or count == self.n:
            self._initial_ids = self._warm_ids = None
        else:
            initial = sorted(self._pending_initial)
            warm = [i for i in range(self.n) if i not in self._pending_initial]
            self._initial_ids = torch.tensor(initial, dtype=torch.long, device=self.device)
            self._warm_ids = torch.tensor(warm, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def reset(self, data, q_home=None) -> None:
        """Legacy MuJoCo reset: full batch, re-identify the nominal LIPM height."""
        ds = self._data_list(data)
        state = self.estimator.read_robot_state(ds, self._joint_qpos_adr, q_home=q_home)
        self.reset_from_state(state)

    @torch.no_grad()
    def reset_from_state(self, state: RobotState, env_ids=None, q_home=None, *,
                         lipm_height: float | None = None) -> None:
        """Reset from full-batch tensors, independently for selected envs.

        state always has B=self.n rows, including during a partial reset.
        env_ids=None resets all rows and rebuilds shared MPC/CP (legacy behavior).
        First initialization must be full. For a full reset, lipm_height can
        explicitly specify the shared nominal height. Partial resets retain it.
        q_home, if supplied, is a full-batch (B,10) IK seed; only selected rows
        are used. All poses must be in one stationary frame per env with axes
        parallel to world. MJLab adapters may subtract their env origins.
        """
        self._check_state(state, full=True)
        full = env_ids is None
        if self._prepared_tick is not None and not full:
            raise RuntimeError("Finish the prepared tick before partial reset")
        if full:
            self._prepared_tick = None
        if not full and not self.initialized:
            raise RuntimeError("Initialize the full batch before a partial reset")
        if not full and lipm_height is not None:
            raise ValueError("Partial reset cannot change shared LIPM height")
        if full:
            ids = torch.arange(self.n, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
            if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("env_ids must be a 1-D integer index array")
            ids = ids.long()
            if ids.numel() == 0:
                return
            if bool(((ids < 0) | (ids >= self.n)).any()) or ids.unique().numel() != ids.numel():
                raise ValueError("env_ids must be unique and in range")

        if not bool(state.valid[ids].all()):
            raise ValueError("Invalid Ground Truth during reset")
        base_pos = state.base_pos[ids].clone()
        base_rot = state.base_rot[ids].clone()
        if q_home is None:
            q0 = state.joint_pos[ids].clone()
        else:
            q0_full = torch.as_tensor(q_home, dtype=torch.float32, device=self.device)
            if q0_full.shape == (10,) and self.n == 1:
                q0_full = q0_full.unsqueeze(0)
            if q0_full.shape != (self.n, 10):
                raise ValueError(f"q_home must have shape ({self.n},10)")
            q0 = q0_full[ids].clone()
        if not bool(torch.isfinite(q0).all()):
            raise ValueError("q_home is non-finite")
        ks = self.kin.forward_kinematics(base_pos, base_rot, q0)
        h_batch = state.com_pos[ids, 2] - state.feet_pos[ids, :, 2].mean(dim=1)
        if not bool(torch.isfinite(h_batch).all()) or bool((h_batch <= 0).any()):
            raise ValueError("CoM must be higher than the mean foot site")
        com0 = torch.zeros(ids.numel(), 2, 3, device=self.device)
        com0[:, :, 0] = state.com_pos[ids, :2]
        foot_rot0 = self._remove_yaw(ks.site_rot)

        self.applied_cp_gain[ids] = torch.as_tensor(
            self.cfg.step_gain, dtype=torch.float32, device=self.device)
        self.applied_swing_height[ids] = self.cfg.swing_height
        self.com_position_error[ids] = 0.0
        self.com_velocity_error[ids] = 0.0

        if full:
            h = float(h_batch.mean()) if lipm_height is None else float(lipm_height)
            if not math.isfinite(h) or h <= 0:
                raise ValueError("lipm_height must be finite and positive")
            self._build_mpc(h)
            self.scheduler.reset()
            self.planner.reset(ids, state.feet_pos[ids])
            self.com_state = com0
            self.com_z = ks.com[:, 2].clone()
            self.q_home = q0.clone()
            self.foot_rot0 = foot_rot0
            self.ik_base_pos = base_pos
            self.ik_base_rot = base_rot
            self.ik_q = q0.clone()
            self.ik_ks = ks
            self.last_step = torch.full((self.n,), -1, dtype=torch.long, device=self.device)
            self.contact = torch.ones((self.n, 2), dtype=torch.bool, device=self.device)
            self.last_q_cmd = q0.clone()
            self._first_ik = torch.ones(self.n, dtype=torch.bool, device=self.device)
            self._prepare_ik_groups(full=True)
            self.initialized = True
            return

        # Only selected rows are reset. No shared model/gain reconstruction.
        self.scheduler.reset(ids)
        self.planner.reset(ids, state.feet_pos[ids])
        self.com_state[ids] = com0
        self.com_z[ids] = ks.com[:, 2]
        self.q_home[ids] = q0
        self.foot_rot0[ids] = foot_rot0
        self.ik_base_pos[ids] = base_pos
        self.ik_base_rot[ids] = base_rot
        self.ik_q[ids] = q0
        self._assign_kin_state(self.ik_ks, ids, ks)
        self.last_step[ids] = -1
        self.contact[ids] = True
        self.last_q_cmd[ids] = q0
        self._first_ik[ids] = True
        self._prepare_ik_groups(ids=ids)

    def _solve_ik(self, com_des, feet_des):
        """Keep original initial/warm iteration counts for each environment."""
        cfg = self.cfg
        count = len(self._pending_initial)
        if count == self.n:
            return self.ik.solve(
                self.ik_base_pos, self.ik_base_rot, self.ik_q,
                com_des, feet_des, self.foot_rot0, self.q_home,
                iterations=cfg.ik_initial_iterations, ks0=None,
            )
        if count == 0:
            return self.ik.solve(
                self.ik_base_pos, self.ik_base_rot, self.ik_q,
                com_des, feet_des, self.foot_rot0, self.q_home,
                iterations=cfg.ik_warm_iterations, ks0=self.ik_ks,
            )
        # Mixed batch after independent episode resets. Solve only the two
        # relevant sub-batches, not eight iterations for every environment.
        # Index tensors were prepared during reset, outside the control tick.
        base_pos = self.ik_base_pos.clone()
        base_rot = self.ik_base_rot.clone()
        q = self.ik_q.clone()
        ks = type(self.ik_ks)(**{f.name: getattr(self.ik_ks, f.name).clone()
                                 for f in fields(self.ik_ks)})
        for ids, iterations, initial in ((self._initial_ids, cfg.ik_initial_iterations, True),
                                         (self._warm_ids, cfg.ik_warm_iterations, False)):
            p, r, q_sub, ks_sub = self.ik.solve(
                self.ik_base_pos[ids], self.ik_base_rot[ids], self.ik_q[ids],
                com_des[ids], feet_des[ids], self.foot_rot0[ids], self.q_home[ids],
                iterations=iterations,
                ks0=None if initial else self._slice_kin_state(self.ik_ks, ids),
            )
            base_pos[ids], base_rot[ids], q[ids] = p, r, q_sub
            self._assign_kin_state(ks, ids, ks_sub)
        return base_pos, base_rot, q, ks

    @torch.no_grad()
    def step(self, data, cmd) -> WalkOutput:
        """Legacy MuJoCo wrapper. No change to run_common or plotter required."""
        if not self.initialized:
            raise RuntimeError("Call reset(data) before step(data, cmd)")
        return self.step_from_state(self.estimator.update(self._data_list(data)), cmd)

    @torch.no_grad()
    def step_from_state(self, state: GroundTruthState, cmd, *,
                        cp_gain=None, swing_height=None) -> WalkOutput:
        """Original one-call interface, with optional adaptive parameters."""
        self.prepare_from_state(state, cmd)
        return self.step_prepared(cp_gain=cp_gain, swing_height=swing_height)

    @torch.no_grad()
    def prepare_from_state(self, state: GroundTruthState, cmd) -> None:
        """Prepare t_k errors AFTER the original reanchor, BEFORE policy action.

        Does not advance the MPC, IK, scheduler clock or physics. The planner
        commits the step/reanchor exactly once here. Finish with step_prepared.
        """
        if not self.initialized:
            raise RuntimeError("Call reset_from_state or reset before prepare_from_state")
        if self._prepared_tick is not None:
            raise RuntimeError("A controller tick is already prepared")
        self._check_state(state)
        vel_cmd, cmd_valid = self._command(cmd)
        cfg = self.cfg
        B = self.n
        t = self.scheduler.t
        # Invalid CUDA command rows hold the previous output and do not
        # inject non-finite commands into the planner. Validity is per env.
        gt = GroundTruthState(state.com_pos, state.com_vel, state.feet_pos,
                              state.com_relative_to_feet, state.valid & cmd_valid)

        # 2. Contact scheduler + commit new landing + x reanchor.
        j_now = self.scheduler.step_index(t)
        stance = self.scheduler.stance_feet(j_now)
        new_step = self.scheduler.new_step_event(j_now, self.last_step)
        self.planner.update_new_step(j_now, new_step, stance, vel_cmd)
        if cfg.reanchor_x:
            reanchor_dx = self.planner.reanchor_x(
                j_now, new_step, stance, gt.com_relative_to_feet,
                gt.valid, self.com_state,
            )
        else:
            reanchor_dx = torch.zeros(B, device=self.device)
        self.last_step = j_now.clone()

        # 3. Express measured CoM in the *planner's* coordinate convention.
        # Planned support foot + (GT CoM - GT foot); use prior tick's contact,
        # exactly as author's walker. This remains consistent after reanchor.
        plan_feet = self.planner.feet_start
        support = self.contact.float()
        measured_com_plan = (
            ((plan_feet + gt.com_relative_to_feet) * support[..., None]).sum(dim=1)
            / support.sum(dim=1, keepdim=True).clamp_min(1.0)
        )
        plan_com_fallback = torch.cat(
            (self.com_state[:, :, 0], self.com_z[:, None]), dim=-1
        )
        measured_com_plan = torch.where(gt.valid[:, None], measured_com_plan, plan_com_fallback)
        # With an invalid measurement, use the predicted horizontal velocity
        # to avoid injecting a false MPC/CP velocity error.
        vel_fallback = torch.cat((
            self.com_state[:, :, 1], torch.zeros(B, 1, device=self.device),
        ), dim=1)
        measured_vel = torch.where(gt.valid[:, None], gt.com_vel, vel_fallback)
        _, _, dcm_error = self.capture_point.compute_dcm_error(
            measured_com_plan, measured_vel, self.com_state,
        )
        self.com_position_error.copy_(measured_com_plan[:, :2] - self.com_state[:, :, 0])
        self.com_velocity_error.copy_(measured_vel[:, :2] - self.com_state[:, :, 1])
        self._prepared_tick = (gt, vel_cmd, t, j_now, stance, reanchor_dx, dcm_error)

    @torch.no_grad()
    def step_prepared(self, *, cp_gain=None, swing_height=None) -> WalkOutput:
        """Consume the prepared t_k state once; generate command for t_(k+1).

        cp_gain: (2,) or (B,2). swing_height: scalar or (B,).
        None uses WalkConfig's nominal parameters. Bounds for learned actions
        live in the RL action adapter, not in the nominal gait algorithm.
        """
        if self._prepared_tick is None:
            raise RuntimeError("Call prepare_from_state before step_prepared")
        gt, vel_cmd, t, j_now, stance, reanchor_dx, dcm_error = self._prepared_tick
        cfg = self.cfg
        B = self.n
        b = torch.arange(B, device=self.device)
        gain = torch.as_tensor(cfg.step_gain if cp_gain is None else cp_gain,
                               dtype=torch.float32, device=self.device)
        if gain.shape == (2,):
            gain = gain.expand(B, 2)
        if gain.shape != (B, 2):
            raise ValueError(f"cp_gain must be (2,) or ({B},2)")
        requested_height = torch.as_tensor(
            cfg.swing_height if swing_height is None else swing_height,
            dtype=torch.float32, device=self.device)
        if requested_height.ndim == 0:
            requested_height = requested_height.expand(B)
        if requested_height.shape != (B,):
            raise ValueError(f"swing_height must be scalar or ({B},)")
        params_valid = (torch.isfinite(gain).all(dim=1) & (gain >= 0).all(dim=1)
                        & torch.isfinite(requested_height) & (requested_height >= 0))
        nominal_gain = torch.as_tensor(cfg.step_gain, dtype=torch.float32, device=self.device)
        gain = torch.where(params_valid[:, None], gain, nominal_gain)
        requested_height = torch.where(params_valid, requested_height,
                                        torch.full_like(requested_height, cfg.swing_height))
        gt = GroundTruthState(gt.com_pos, gt.com_vel, gt.feet_pos,
                              gt.com_relative_to_feet, gt.valid & params_valid)
        self.applied_cp_gain.copy_(gain)

        # 4. CP correction, only while landing adjustment is still possible.
        correction_raw, correction_dz, correction = (
            self.capture_point.compute_correction_components(dcm_error, step_gain=self.applied_cp_gain)
        )
        nominal = self.planner.nominal_landing
        stance_y = self.planner.feet_start[b, stance, 1]
        corrected = self.capture_point.correct_landing(nominal, correction, stance, stance_y)
        adjust = self.scheduler.allow_footstep_adjust(t, j_now) & gt.valid
        self.planner.set_landing(corrected, adjust)
        # Record the actual planner target, including width constraint and
        # the previously held target if adjustment is no longer permitted.
        cp_landing_offset = (self.planner.updated_landing - nominal)[:, :2].clone()
        cp_time = t.clone()

        # 5. Generate horizon ZMP and update LIPM CoM at time t_(k+1).
        footsteps, j_base = self.planner.footstep_sequence(j_now, vel_cmd)
        zmp_ref = self.zmp_generator.generate(
            footsteps, j_base, self.scheduler,
        )
        # LIPM-MPC is open-loop in the CoM state: no GT position/velocity
        # feedback injection. Ground Truth only affects CP and reanchor_x.
        vref = vel_cmd[:, None, :].expand(-1, cfg.horizon, -1)
        self.com_state = self.mpc.step(self.com_state, zmp_ref, vref)

        # 6. Swing trajectory and planned contact at t_(k+1).
        j_next = self.scheduler.step_index(t + cfg.dt)
        local_next = self.scheduler.local_time_phase(t + cfg.dt, j_next)
        stance_next = self.scheduler.stance_feet(j_next)
        _, ss_next = self.scheduler.phase_state(j_next, local_next)
        contact_next = self.scheduler.contact_state(stance_next, ss_next)
        # Planned transition, not measured contact. The command targets
        # t_(k+1), so latch before generating the FIRST SSP sample.
        swing_started = ss_next & (self.contact.all(dim=1) | (j_next != j_now))
        self.applied_swing_height.copy_(torch.where(
            swing_started, requested_height, self.applied_swing_height))
        feet_des, contact_next = self.swing.generate(
            footsteps, j_base, j_next, local_next, contact_next,
            swing_height=self.applied_swing_height,
        )
        com_des = torch.cat((self.com_state[:, :, 0], self.com_z[:, None]), dim=1)

        # 7. WBIK. Always retain UNCOMPENSATED warm start.
        base_pos, base_rot, q_ik, ks = self._solve_ik(com_des, feet_des)
        ik_finite = (
            torch.isfinite(base_pos).all(dim=1)
            & torch.isfinite(base_rot).all(dim=(1, 2))
            & torch.isfinite(q_ik).all(dim=1)
        )
        valid = gt.valid & ik_finite
        base_pos = torch.where(ik_finite[:, None], base_pos, self.ik_base_pos)
        base_rot = torch.where(ik_finite[:, None, None], base_rot, self.ik_base_rot)
        q_ik = torch.where(ik_finite[:, None], q_ik, self.ik_q)
        # Select the cached FK of the last safe configuration for failed
        # rows. This is equivalent to recomputing FK at the held pose, and
        # avoids a device-to-host condition and a second full-batch FK.
        ks = type(ks)(**{
            f.name: torch.where(
                ik_finite.reshape(self.n, *([1] * (getattr(ks, f.name).ndim - 1))),
                getattr(ks, f.name), getattr(self.ik_ks, f.name))
            for f in fields(ks)
        })
        self.ik_base_pos, self.ik_base_rot = base_pos, base_rot
        self.ik_q, self.ik_ks = q_ik, ks
        self._first_ik.zero_()
        self._pending_initial.clear()
        self._initial_ids = self._warm_ids = None

        # 8. Select one of the three feedforward compensation modes.
        # All quantities refer to t_(k+1); no change to the preceding pipeline.
        com_acc = self.com_state[:, :, 2]
        zmp = self.com_state[:, :, 0] - com_acc * (self.lipm_height / cfg.gravity)
        mode = self.compensation_mode
        loaded = self.load_comp.compute(
            q_ik=q_ik, ks=ks, contact=contact_next,
            feet=feet_des, com_acc=com_acc, zmp=zmp,
            mode=mode,
        )
        # Diagnostics: exact forces used by full compensation. For the other
        # two modes, evaluate the same force model only for comparison; these
        # predicted forces are NOT used to modify their joint commands.
        if mode == "gravity_wrench_compensation":
            total_force_pred = loaded.total_force
            contact_forces_pred = loaded.contact_forces
            contact_moments_pred = loaded.contact_moments
        else:
            total_force_pred = self.load_comp.compute_total_force(com_acc)
            contact_forces_pred = self.load_comp.distribute_contact_forces(
                total_force_pred, contact_next, feet_des, zmp
            )
            contact_moments_pred = self.load_comp.compute_contact_moments(
                contact_forces_pred, contact_next, feet_des, zmp
            )
        # The load model applies these free moments at ks.site_pos, even
        # though the CoP lever arm was estimated from feet_des.
        if contact_moments_pred is None:
            contact_moments_pred = torch.zeros_like(contact_forces_pred)
        contact_moment_sites_pred = ks.site_pos.clone()
        q_target = loaded.q_cmd
        delta_q_load = loaded.delta_q
        tau_load = loaded.joint_torques

        # Reject nonfinite compensation BEFORE clipping; preserve last safe command.
        valid = valid & torch.isfinite(q_target).all(dim=1)
        # Respect actuator's joint-position limits, do not send NaNs.
        q_target = torch.minimum(
            torch.maximum(q_target, self.kin.qmin[None, :]), self.kin.qmax[None, :]
        )
        q_cmd = torch.where(valid[:, None], q_target, self.last_q_cmd)
        self.last_q_cmd = q_cmd.clone()
        self.contact = contact_next.clone()
        self.scheduler.count()  # exactly one time increment per controller tick
        self._prepared_tick = None

        return WalkOutput(
            q_cmd=q_cmd, q_ik=q_ik, delta_q_load=delta_q_load,
            tau_load=tau_load, com_des=com_des, feet_des=feet_des,
            contact=contact_next, zmp=zmp, zmp_ref=zmp_ref,
            dcm_error=dcm_error, reanchor_dx=reanchor_dx,
            j_now=j_now, valid=valid,
            compensation_mode=mode,
            tau_gravity=loaded.tau_gravity,
            tau_contact=loaded.tau_contact,
            contact_forces_pred=contact_forces_pred,
            total_force_pred=total_force_pred,
            contact_moments_pred=contact_moments_pred,
            contact_moment_sites_pred=contact_moment_sites_pred,
            cp_time=cp_time,
            cp_raw=correction_raw,
            cp_deadzone=correction_dz,
            cp_limited=correction,
            cp_landing_offset=cp_landing_offset,
            cp_adjust_allowed=adjust,
            cp_gain=self.applied_cp_gain.clone(),
            swing_height=self.applied_swing_height.clone(),
            swing_started=swing_started,
        )
