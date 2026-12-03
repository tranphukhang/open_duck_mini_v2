"""RAM-only plotting for the three Open Duck Mini V2 compensation experiments.

Called by run_common.py after each physics interval. Matplotlib is imported
only when figures are created, after the MuJoCo viewer has closed.

Positions: support-anchored planning coordinates, consistent with run_common.
DCM: planned CoM + MPC velocity/omega; actual anchored CoM + GT velocity/omega.
The plotted DCM is not output.dcm_error, which belongs to the previous tick.
ZMP: predicted LIPM-MPC output and measured foot-ground contact wrench.
Actual ZMP uses the same support-anchor translation as CoM. No contact or
insufficient normal force produces NaN (a gap in the figure).
Contact forces: predicted per-foot and total GRF from the controller, versus
actual foot-ground forces from the last physics evaluation. All force vectors
are in {W}/{P} (parallel axes), with order left, right for individual feet.
Contact moments: predicted and actual at the same predicted IK foot-site
point, expressed in parallel {W}/{P} axes. Actual moment at the measured
foot site is also retained.
Wrench residuals: actual minus predicted at the same IK foot sites, mapped
by the nominal IK joint axes and anchors to additional compensation torque
(-J_a.T delta_w) and equivalent angle (alpha/Kp). Diagnostics only, not a
command or a complete inverse-dynamics residual.
Support diagnostics (Figure 6, lower panels): measured rectangular geometry
from rl/run.py with an adjustable outer-edge padding, and the same per-foot
>5 N activation rule; ZMP sums only those active feet.
Both polygon and ZMP are in World XY, independent of the upper panels' full
wrench and support-anchor translation. Signed distance follows rl/matlab/plot_zmp_support_margin.m.
CP diagnostics are recorded at controller time t[k], not the post-physics time.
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


# Visualization geometry from rl/run.py (not the narrower CWC patch).
SUPPORT_TOE_X = 0.06433
SUPPORT_HEEL_X = -0.04000
# Extend only the outer edge of each foot (left +Y, right -Y).
# Visualization / stability diagnostics only; no effect on contact physics.
SUPPORT_OUTER_PADDING = 0.003  # m
SUPPORT_LATERAL_WIDTH = 0.01550 + SUPPORT_OUTER_PADDING
SUPPORT_LATERAL_CENTER = (
    0.00774 + SUPPORT_OUTER_PADDING / 2,
    -0.00774 - SUPPORT_OUTER_PADDING / 2,
)
SUPPORT_NORMAL_FORCE_THRESHOLD_N = 5.0
SUPPORT_OUTLINE_INTERVAL_S = 0.10


@dataclass
class WalkPlotData:
    """One row per control interval; angles in rad, torques in N*m."""
    time: np.ndarray
    com_plan: np.ndarray             # (T,3), m
    com_actual: np.ndarray           # (T,3), support-anchored, m
    velocity_ref: np.ndarray         # (T,2), user command, m/s
    velocity_actual: np.ndarray      # (T,2), GT CoM, m/s
    body_rpy: np.ndarray             # (T,3), base roll/pitch/yaw in {W}, rad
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
    zmp_actual: np.ndarray           # (T,2), contact ZMP in support-anchored {P}, m
    zmp_actual_world: np.ndarray     # (T,2), contact ZMP in {W}, m
    zmp_valid: np.ndarray            # (T,), sufficient measured normal force
    support_contact_actual: np.ndarray # (T,2), measured Fz > 5 N per foot
    support_polygon_xy: np.ndarray   # (T,8,2), World XY; unused rows NaN
    support_vertex_count: np.ndarray # (T,), number of hull vertices
    zmp_support_world: np.ndarray    # (T,2), ZMP of active feet only, World XY
    zmp_support_margin: np.ndarray   # (T,), signed Euclidean boundary distance, m
    ground_normal_force: np.ndarray  # (T,), total measured foot-ground Fz, N
    contact_forces_pred: np.ndarray  # (T,2,3), predicted GRF in {P}, N; L,R
    contact_forces_actual: np.ndarray # (T,2,3), actual GRF in {W}/{P}, N; L,R
    total_force_pred: np.ndarray     # (T,3), predicted total GRF in {P}, N
    total_force_actual: np.ndarray   # (T,3), actual total foot-ground GRF, N
    contact_moments_pred: np.ndarray # (T,2,3), at predicted IK sites in {P}, N*m
    contact_moments_actual: np.ndarray # (T,2,3), shifted to same predicted IK sites, N*m
    contact_moments_actual_own_site: np.ndarray # (T,2,3), at measured sites, N*m
    contact_moment_sites_pred: np.ndarray # (T,2,3), predicted IK sites in {P}, m
    contact_moment_sites_actual: np.ndarray # (T,2,3), measured sites in {P}, m
    delta_tau_force: np.ndarray       # (T,10), extra compensation from force error, N*m
    delta_tau_moment: np.ndarray      # (T,10), extra compensation from moment error, N*m
    delta_tau_residual: np.ndarray    # (T,10), sum of the two, unscaled N*m
    delta_q_force: np.ndarray         # (T,10), alpha/Kp * delta_tau_force, rad
    delta_q_moment: np.ndarray        # (T,10), alpha/Kp * delta_tau_moment, rad
    delta_q_residual: np.ndarray      # (T,10), total equivalent offset, rad
    friction_limit_actual: np.ndarray # (T,2), sum of mu_j * normal_force_j, N
    contact_friction_ratio_max: np.ndarray # (T,2), max local cone utilization, NaN unloaded
    contact_slip_speed_max: np.ndarray # (T,2), max loaded point tangent speed, m/s
    valid: np.ndarray                # (T,), controller validity flag
    compensation_mode: np.ndarray    # (T,), mode for each recorded sample
    cp_time: np.ndarray              # (T,), controller time before physics, s
    cp_raw: np.ndarray               # (T,2), after CP gain, m
    cp_deadzone: np.ndarray          # (T,2), after dead zone, m
    cp_limited: np.ndarray           # (T,2), after saturation, m
    cp_landing_offset: np.ndarray    # (T,2), stored landing minus nominal, m
    cp_adjust_allowed: np.ndarray    # (T,), update permission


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
        # Read the named floating-base joint, not a hard-coded qpos index.
        # Its quaternion [w,x,y,z] describes base_link relative to world.
        base_joint_id = int(model.joint("floating_base").id)
        base_qpos_adr = int(model.jnt_qposadr[base_joint_id])
        self.base_quat_slice = slice(base_qpos_adr + 3, base_qpos_adr + 7)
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

        # Names match xmls/scene_flat_terrian_v5.xml and open_duck_mini_v5.xml.
        # The contact calculation is for the current horizontal floor model.
        self.floor_geom_id = int(model.geom("floor").id)
        foot_ids = tuple(
            int(model.geom(name).id)
            for name in ("left_foot_collision", "right_foot_collision")
        )
        self.foot_geom_ids = frozenset(foot_ids)
        self.foot_geom_to_index = {gid: i for i, gid in enumerate(foot_ids)}
        if self.floor_geom_id < 0 or min(self.foot_geom_ids) < 0 or len(self.foot_geom_ids) != 2:
            raise ValueError("Expected floor and two named foot collision geoms")
        self.zmp_min_normal_force = 0.05  # N; ignore near-zero denominator
        # Figure 10: current MJCF has dynamically generated, isotropic
        # elliptic contacts, condim=3, and a horizontal stationary floor.
        # Nominal predicted cone uses geom priority / default max mixing.
        # Actual cone uses contact.friction from the solver, not this estimate.
        self.friction_min_point_load = 0.05  # N; exclude unloaded points in ratios/speed
        self.slip_speed_reference = 0.01    # m/s, diagnostic reference only
        floor_priority = int(model.geom_priority[self.floor_geom_id])
        floor_mu = float(model.geom_friction[self.floor_geom_id, 0])
        mu = []
        for gid in foot_ids:
            priority = int(model.geom_priority[gid])
            foot_mu = float(model.geom_friction[gid, 0])
            mu.append(foot_mu if priority > floor_priority else
                      floor_mu if priority < floor_priority else max(floor_mu, foot_mu))
        self.friction_mu_pred = np.asarray(mu, dtype=np.float64)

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

    @staticmethod
    def _quat_to_rpy(quat):
        """MuJoCo [w,x,y,z] -> ZYX Euler angles (roll, pitch, yaw), rad.

        R_WB = Rz(yaw) @ Ry(pitch) @ Rx(roll).
        Read qpos after integration; no extra physics/kinematics update.
        """
        q = np.asarray(quat, dtype=np.float64).reshape(4)
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm <= 0.0:
            raise FloatingPointError("Invalid floating-base quaternion")
        w, x, y, z = q / norm
        roll = np.arctan2(2.0 * (w*x + y*z), 1.0 - 2.0 * (x*x + y*y))
        pitch = np.arcsin(np.clip(2.0 * (w*y - z*x), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
        return np.array([roll, pitch, yaw], dtype=np.float64)

    def _measure_contact_world(self, data, *, friction_diagnostics=False,
                               moment_diagnostics=False):
        """Return ZMP (xy in W), Fz, validity and per-foot GRF (L,R; 2x3).

        When friction_diagnostics=True, append (per-foot friction limit,
        maximum local friction ratio, maximum loaded point slip speed).
        When moment_diagnostics=True, append the per-foot moments about
        the measured IK sites and those site positions (world axes).
        For current elliptic condim=3 contacts, efc_vel contains normal then
        two tangent constraint velocities from the last physics evaluation.

        Sum all active contact forces on each foot, not just one contact point.
        Both feet with no active contacts have zero force, even if ZMP is NaN.

        The wrench is from the last physics evaluation in MjData. MuJoCo's
        contact-frame axes are rows of contact.frame; the wrench acts on
        geom2. Shift each contact moment to O=(0,0,z_floor).
        Only contacts between the named floor and either foot are included.
        """
        import mujoco

        model = self.controller.model
        floor_rotation = np.asarray(data.geom_xmat[self.floor_geom_id]).reshape(3, 3)
        if not np.allclose(floor_rotation[:, 2], [0., 0., 1.], atol=1e-6):
            raise ValueError("ZMP measurement requires a horizontal floor with +z normal")
        origin = np.array([0., 0., float(data.geom_xpos[self.floor_geom_id, 2])])
        foot_forces = np.zeros((2, 3), dtype=np.float64)
        total_moment = np.zeros(3, dtype=np.float64)
        if moment_diagnostics:
            # Read site positions from the same last physics evaluation as
            # contact.pos and the solved contact wrench. Do not mj_forward.
            foot_sites = np.asarray(
                data.site_xpos[list(self.controller.estimator.foot_site_ids)],
                dtype=np.float64,
            ).copy()
            foot_moments = np.zeros((2, 3), dtype=np.float64)
        wrench = np.zeros(6, dtype=np.float64)
        limits = np.zeros(2, dtype=np.float64)
        local_ratio = np.full(2, np.nan, dtype=np.float64)
        slip_speed = np.full(2, np.nan, dtype=np.float64)
        if friction_diagnostics and mujoco.mj_isPyramidal(model):
            raise ValueError("Figure 10 requires the current elliptic contact cone")
        for cid in range(data.ncon):
            c = data.contact[cid]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self.floor_geom_id and g2 in self.foot_geom_ids:
                sign = 1.0
                foot_index = self.foot_geom_to_index[g2]
            elif g2 == self.floor_geom_id and g1 in self.foot_geom_ids:
                sign = -1.0
                foot_index = self.foot_geom_to_index[g1]
            else:
                continue
            if int(c.efc_address) < 0:
                continue
            wrench.fill(0.0)
            mujoco.mj_contactForce(model, data, cid, wrench)
            R_wc = np.asarray(c.frame, dtype=float).reshape(3, 3).T
            force = sign * (R_wc @ wrench[:3])
            moment = sign * (R_wc @ wrench[3:])
            foot_forces[foot_index] += force
            total_moment += np.cross(np.asarray(c.pos, dtype=float) - origin, force) + moment
            if moment_diagnostics:
                foot_moments[foot_index] += (
                    np.cross(np.asarray(c.pos, dtype=float) - foot_sites[foot_index], force)
                    + moment
                )
            if friction_diagnostics:
                if int(c.dim) != 3:
                    raise ValueError("Figure 10 requires condim=3 foot-floor contacts")
                mu1, mu2 = np.asarray(c.friction[:2], dtype=np.float64)
                if not (np.isfinite([mu1, mu2]).all() and mu1 > 0.0 and
                        np.isclose(mu1, mu2, rtol=1e-6, atol=1e-9)):
                    raise ValueError("Figure 10 requires positive isotropic sliding friction")
                # In MuJoCo contact coordinates, wrench[0] is normal force.
                # For a flat floor, its magnitude equals the upward load.
                if not np.allclose(sign * R_wc[:, 0], [0., 0., 1.], atol=1e-6):
                    raise ValueError("Figure 10 requires upward floor reaction normals")
                fn = max(float(wrench[0]), 0.0)
                limits[foot_index] += mu1 * fn
                if fn >= self.friction_min_point_load:
                    rho = float(np.linalg.norm(wrench[1:3]) / (mu1 * fn))
                    adr = int(c.efc_address)
                    # Constraint relative velocity J*qvel, expressed in the
                    # elliptic contact frame at the last physics evaluation.
                    vt = float(np.linalg.norm(data.efc_vel[adr+1:adr+3]))
                    local_ratio[foot_index] = np.fmax(local_ratio[foot_index], rho)
                    slip_speed[foot_index] = np.fmax(slip_speed[foot_index], vt)

        total_force = foot_forces.sum(axis=0)
        fz = float(total_force[2])
        if not np.isfinite(foot_forces).all() or not np.isfinite(total_moment).all():
            raise FloatingPointError("Non-finite contact wrench")
        valid = fz > self.zmp_min_normal_force
        zmp = (np.array([-total_moment[1], total_moment[0]]) / fz
               if valid else np.full(2, np.nan))
        result = (zmp, fz, valid, foot_forces)
        if friction_diagnostics:
            result = (*result, limits, local_ratio, slip_speed)
        if moment_diagnostics:
            if not (np.isfinite(foot_moments).all() and np.isfinite(foot_sites).all()):
                raise FloatingPointError("Non-finite foot moment or reference point")
            result = (*result, foot_moments, foot_sites)
        return result

    def _measure_zmp_world(self, data):
        # Compatibility with the previous private helper; record() uses the
        # combined measurement once, avoiding a duplicate contact loop.
        zmp, fz, valid, _ = self._measure_contact_world(data)
        return zmp, fz, valid

    @staticmethod
    def _convex_hull_xy(points):
        """Monotonic chain, CCW exterior only (same as rl/run.py)."""
        points = sorted(set(map(tuple, points)))
        if len(points) < 3:
            return np.asarray(points, dtype=float).reshape(-1, 2)

        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

        lower, upper = [], []
        for p in points:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        for p in reversed(points):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return np.asarray(lower[:-1] + upper[:-1], dtype=float)

    @staticmethod
    def _signed_support_margin(point, polygon):
        """Signed shortest Euclidean distance to finite boundary segments.

        The polygon must be convex and CCW. NaN for missing/degenerate data.
        """
        p = np.asarray(point, dtype=float)
        v = np.asarray(polygon, dtype=float)
        if len(v) < 3 or not np.isfinite(p).all() or not np.isfinite(v).all():
            return np.nan
        e = np.roll(v, -1, axis=0) - v
        l2 = np.sum(e * e, axis=1)
        good = l2 > 1e-16
        if np.count_nonzero(good) < 3:
            return np.nan
        # Translation-invariant polygon area, reject collinear vertices.
        r = v - v[0]
        rn = np.roll(r, -1, axis=0)
        area2 = np.sum(r[:, 0]*rn[:, 1] - r[:, 1]*rn[:, 0])
        if area2 <= 1e-16:
            return np.nan
        a, e, l2 = v[good], e[good], l2[good]
        ap = p - a
        u = np.clip(np.sum(ap * e, axis=1) / l2, 0., 1.)
        d = float(np.min(np.linalg.norm(ap - u[:, None]*e, axis=1)))
        if d <= 1e-10:
            return 0.0
        side = e[:, 0]*ap[:, 1] - e[:, 1]*ap[:, 0]
        inside = np.all(side >= -1e-10*np.sqrt(l2))
        return d if inside else -d

    @classmethod
    def _support_diagnostics(cls, foot_forces, foot_moments, foot_sites,
                             foot_rotations, floor_z):
        """Same per-foot activation, footprint and ZMP convention as RL.

        All inputs refer to the last physics evaluation. The summed moment
        is about (0,0,floor_z). Figure 6 upper panels remain independent of this filter.
        SSP: one rectangle; DSP: convex hull of both rectangles.
        """
        active = foot_forces[:, 2] > SUPPORT_NORMAL_FORCE_THRESHOLD_N
        vertices = []
        for i in range(2):
            if not active[i]:
                continue
            ex = np.asarray(foot_rotations[i, :2, 0], dtype=float).copy()
            norm = np.linalg.norm(ex)
            ex = ex / norm if norm > 1e-6 else np.array([1., 0.])
            ey = np.array([-ex[1], ex[0]])
            # CCW corners; the site's local +X is the toe direction.
            for x, y in ((SUPPORT_HEEL_X, -1), (SUPPORT_TOE_X, -1),
                         (SUPPORT_TOE_X, 1), (SUPPORT_HEEL_X, 1)):
                vertices.append(foot_sites[i, :2] + x*ex +
                                (SUPPORT_LATERAL_CENTER[i] +
                                 y*SUPPORT_LATERAL_WIDTH/2)*ey)
        if active.sum() == 2:
            polygon = cls._convex_hull_xy(vertices)
        else:
            polygon = np.asarray(vertices, dtype=float).reshape(-1, 2)
        count = len(polygon)
        padded = np.full((8, 2), np.nan)
        padded[:count] = polygon
        zmp = np.full(2, np.nan)
        if active.any():
            origin = np.array([0., 0., floor_z])
            force = foot_forces[active].sum(axis=0)
            moment = (foot_moments[active] + np.cross(
                foot_sites[active] - origin, foot_forces[active])).sum(axis=0)
            if force[2] > SUPPORT_NORMAL_FORCE_THRESHOLD_N:
                zmp = np.array([-moment[1], moment[0]]) / force[2]
        margin = cls._signed_support_margin(zmp, polygon)
        return active, padded, count, zmp, margin

    def _support_from_wrench(self, data, foot_forces, foot_moments, foot_sites):
        """World-XY support diagnostics from an already measured wrench."""
        foot_rot_world = np.asarray(
            data.site_xmat[list(self.controller.estimator.foot_site_ids)],
            dtype=float).reshape(2, 3, 3)
        if not np.isfinite(foot_rot_world).all():
            raise FloatingPointError("Non-finite foot orientation")
        return self._support_diagnostics(
            foot_forces, foot_moments, foot_sites, foot_rot_world,
            float(data.geom_xpos[self.floor_geom_id, 2]))

    def measure_support_world(self, data):
        """Read support and ZMP without recording a full plot sample.

        For --no-plot with the viewer enabled. No mj_forward or physics update.
        Returns (active, unpadded polygon XY, ZMP XY), in World coordinates.
        """
        _, _, _, forces, moments, sites = self._measure_contact_world(
            data, moment_diagnostics=True)
        active, polygon, count, zmp, _ = self._support_from_wrench(
            data, forces, moments, sites)
        return active.copy(), polygon[:count].copy(), zmp.copy()

    def latest_support_world(self):
        """Reuse the most recent recorded sample, with no extra contact loop."""
        if not self._samples:
            raise RuntimeError("No support sample; call record() first")
        sample = self._samples[-1]
        count = int(sample["support_vertex_count"])
        return (sample["support_contact_actual"].copy(),
                sample["support_polygon_xy"][:count].copy(),
                sample["zmp_support_world"].copy())

    @staticmethod
    def _wrench_residual_components(axes, anchors, sites, joint_to_foot,
                                    delta_force, delta_moment):
        """Negative external generalized torque from the wrench error.

        All vectors are in the same planning axes. Moments refer to sites.
        This is the NumPy equivalent of LoadCompensation.compute_contact_torques
        with the compensation sign, split into force and moment terms.
        """
        idx = np.asarray(joint_to_foot, dtype=int)
        lever = sites[idx] - anchors
        tau_f = -np.sum(axes * np.cross(lever, delta_force[idx]), axis=-1)
        tau_m = -np.sum(axes * delta_moment[idx], axis=-1)
        return tau_f, tau_m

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

        # P and W axes are parallel in the current controller. Apply exactly
        # the same horizontal translation used to anchor the actual CoM.
        (zmp_world, ground_fz, zmp_valid, foot_forces,
         friction_limit, local_ratio, slip_speed,
         foot_moments_own, foot_sites_world) = self._measure_contact_world(
             d, friction_diagnostics=True, moment_diagnostics=True)
        anchor_xy = com_actual[:2] - self._float_array(gt.com_pos[i, :2])
        zmp_actual = zmp_world + anchor_xy
        # Read site rotation at the SAME solver evaluation as the wrench.
        # No mj_forward or extra contact-force loop; no controller changes.
        support_active, support_polygon, support_count, support_zmp, support_margin = (
            self._support_from_wrench(d, foot_forces, foot_moments_own, foot_sites_world))

        # Same horizontal support-anchor translation as the ZMP comparison.
        # The current planning frame has world-parallel axes and no z shift.
        # Transport the actual wrench from measured E to predicted IK E:
        # M_pred_site = M_measured_site + (p_measured - p_pred) x f_actual.
        sites_pred = self._float_array(output.contact_moment_sites_pred[i])
        sites_actual = foot_sites_world + np.array([*anchor_xy, 0.0])
        foot_moments_common = foot_moments_own + np.cross(
            sites_actual - sites_pred, foot_forces
        )

        # Use exactly the IK state retained by the immediately preceding
        # controller.step(), not measured joint geometry or a new IK solve.
        ks = self.controller.ik_ks
        comp = self.controller.load_comp
        force_pred = self._float_array(output.contact_forces_pred[i])
        moment_pred = self._float_array(output.contact_moments_pred[i])
        delta_force = foot_forces - force_pred
        delta_moment = foot_moments_common - moment_pred
        tau_f, tau_m = self._wrench_residual_components(
            self._float_array(ks.axis[i]), self._float_array(ks.anchor[i]),
            sites_pred, self._to_numpy(comp.joint_to_foot), delta_force, delta_moment,
        )
        tau_residual = tau_f + tau_m
        # Read the actual compensation parameters, not hard-coded nominal values.
        angle_gain = float(comp.params.load) / float(comp.params.servo_kp)
        q_f = angle_gain * tau_f
        q_m = angle_gain * tau_m
        q_residual = angle_gain * tau_residual

        # q_cmd is the actual command delivered by the runner; q_ik is the
        # uncompensated target. Theoretical delta_q may differ from q_cmd-q_ik
        # because the controller applies joint limits or holds the last command.
        sample = {
            "time": float(d.time),
            "com_plan": com_plan,
            "com_actual": com_actual,
            "velocity_ref": cmd_i.copy(),
            "velocity_actual": vel_actual,
            "body_rpy": self._quat_to_rpy(d.qpos[self.base_quat_slice]),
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
            "zmp_actual": zmp_actual,
            "zmp_actual_world": zmp_world,
            "zmp_valid": zmp_valid,
            "support_contact_actual": support_active,
            "support_polygon_xy": support_polygon,
            "support_vertex_count": support_count,
            "zmp_support_world": support_zmp,
            "zmp_support_margin": support_margin,
            "ground_normal_force": ground_fz,
            "contact_forces_pred": force_pred,
            "contact_forces_actual": foot_forces,
            "total_force_pred": self._float_array(output.total_force_pred[i]),
            "total_force_actual": foot_forces.sum(axis=0),
            "contact_moments_pred": moment_pred,
            "contact_moments_actual": foot_moments_common,
            "contact_moments_actual_own_site": foot_moments_own,
            "contact_moment_sites_pred": sites_pred,
            "contact_moment_sites_actual": sites_actual,
            "delta_tau_force": tau_f,
            "delta_tau_moment": tau_m,
            "delta_tau_residual": tau_residual,
            "delta_q_force": q_f,
            "delta_q_moment": q_m,
            "delta_q_residual": q_residual,
            "friction_limit_actual": friction_limit,
            "contact_friction_ratio_max": local_ratio,
            "contact_slip_speed_max": slip_speed,
            "valid": bool(output.valid[i].item()),
            "compensation_mode": str(output.compensation_mode),
            "cp_time": float(output.cp_time[i].item()),
            "cp_raw": self._float_array(output.cp_raw[i]),
            "cp_deadzone": self._float_array(output.cp_deadzone[i]),
            "cp_limited": self._float_array(output.cp_limited[i]),
            "cp_landing_offset": self._float_array(output.cp_landing_offset[i]),
            "cp_adjust_allowed": bool(output.cp_adjust_allowed[i].item()),
        }
        for key, value in sample.items():
            if key == "compensation_mode":
                continue
            if key in ("zmp_actual", "zmp_actual_world") and not zmp_valid:
                continue  # deliberately undefined without sufficient support force
            if key in ("contact_friction_ratio_max", "contact_slip_speed_max",
                       "support_polygon_xy", "zmp_support_world", "zmp_support_margin"):
                if np.isinf(value).any():
                    raise FloatingPointError(f"Infinite plot data: {key}")
                continue  # NaN = no sufficiently loaded contact point
            if not np.isfinite(value).all():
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

        # Figure 6: combine the original ZMP time histories with the
        # support-polygon history and signed support margin for convenience.
        # Top row: predicted ZMP vs actual contact-wrench ZMP in x/y.
        # Bottom-left: world-XY ZMP trajectory and support polygon history.
        # Bottom-right: signed Euclidean distance to the support boundary.
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize, LinearSegmentedColormap

        fig6 = plt.figure(figsize=(14.0, 9.5), layout="constrained",
                          num="ZMP / support polygon / margin")
        gs6 = fig6.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
        ax6x = fig6.add_subplot(gs6[0, 0])
        ax6y = fig6.add_subplot(gs6[0, 1], sharex=ax6x)
        ax6xy = fig6.add_subplot(gs6[1, 0])
        ax6m = fig6.add_subplot(gs6[1, 1], sharex=ax6x)
        fig6.suptitle(f"{self.case_name} | ZMP: MPC / actual / support polygon / margin",
                      fontweight="bold")

        # Time histories of ZMP x and y.
        for ax, j, name in ((ax6x, 0, "x"), (ax6y, 1, "y")):
            self._plot_pair(ax, t, a.zmp_plan[:, j], a.zmp_actual[:, j],
                            f"ZMP {name.upper()} (planning frame)", f"ZMP {name.upper()} (m)",
                            f"ZMP_{name}_MPC", f"ZMP_{name}_actual")

        # World-XY support polygon and actual ZMP trajectory.
        valid_polys = np.flatnonzero(a.support_vertex_count >= 3)
        last_poly = int(valid_polys[-1]) if valid_polys.size else -1
        history, history_times = [], []
        last_draw_time = -np.inf
        last_contact = None
        # Iterate even over no-support ticks so the return of contact is drawn.
        for k in range(len(t)):
            mode = tuple(a.support_contact_actual[k])
            changed = mode != last_contact
            last_contact = mode
            if a.support_vertex_count[k] < 3 or k == last_poly:
                continue
            if t[k] - last_draw_time < SUPPORT_OUTLINE_INTERVAL_S - 1e-9 and not changed:
                continue
            v = a.support_polygon_xy[k, :a.support_vertex_count[k]]
            history.append(np.vstack((v, v[0])))
            history_times.append(t[k])
            last_draw_time = t[k]
        if history:
            # Draw each exterior hull as its own solid, closed Line2D.
            # Keep colors dark enough to remain visible on white backgrounds.
            cmap = LinearSegmentedColormap.from_list(
                "support_history", plt.get_cmap("viridis")(np.linspace(0.05, 0.75, 256)))
            norm = Normalize(vmin=t[0], vmax=max(t[-1], t[0] + 1e-9))
            for j, (closed, tk) in enumerate(zip(history, history_times)):
                ax6xy.plot(closed[:, 0], closed[:, 1], linestyle="-",
                          color=cmap(norm(tk)), linewidth=1.35, alpha=0.95,
                          zorder=2, label="Support history" if j == 0 else "_nolegend_")
            sm = ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array(np.asarray(history_times))
            fig6.colorbar(sm, ax=ax6xy, label="Time (s)")
        if last_poly >= 0:
            v = a.support_polygon_xy[last_poly, :a.support_vertex_count[last_poly]]
            closed = np.vstack((v, v[0]))
            ax6xy.plot(closed[:, 0], closed[:, 1], color="tab:blue", linewidth=2.2,
                      linestyle="-", zorder=3, label="Last valid support boundary")
        xy = a.zmp_support_world
        ax6xy.plot(xy[:, 0], xy[:, 1], color="tab:red", linewidth=1.4, zorder=4, label="ZMP")
        valid_zmp = np.flatnonzero(np.isfinite(xy).all(axis=1))
        if valid_zmp.size:
            k = valid_zmp[-1]
            ax6xy.plot(*xy[k], "o", color="tab:red", markersize=5, zorder=5, label="Last valid ZMP")
        ax6xy.autoscale_view()
        ax6xy.set(xlabel="World X (m)", ylabel="World Y (m)")
        ax6xy.set_aspect("equal", adjustable="box")
        ax6xy.grid(True, alpha=0.3)
        ax6xy.set_title("World-XY support polygon and ZMP (active feet)", fontsize=11)
        ax6xy.legend(loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=2, fontsize=8)

        # Signed Euclidean distance to the same exterior hull.
        ax6m.axhline(0., color="black", linestyle="--", linewidth=1, label="Boundary")
        ax6m.plot(t, 1000*a.zmp_support_margin, color="tab:red", linewidth=1.2,
                  label="ZMP margin")
        self._style_axis(ax6m, "Signed ZMP stability margin", "ZMP margin (mm)")
        ax6m.set_xlabel("Time (s)")
        ax6m.legend(loc="best", fontsize=9)

        # Figure 7: record the actual CP pipeline at t[k], not the DCM
        # reconstructed at t[k+1]. Use mm for readability; held ticks
        # are explicitly marked.
        fig7, axes7 = plt.subplots(2, 2, figsize=(14, 8), sharex=True,
                                  constrained_layout=False)
        fig7.suptitle(f"{self.case_name} | Capture Point: Dead Zone / Saturation / Landing",
                      fontweight="bold")
        cp_t = a.cp_time
        dz_mm = 1000.0 * self._float_array(self.controller.capture_point.step_deadzone)
        lim_mm = 1000.0 * self._float_array(self.controller.capture_point.step_limit)
        gain = self._float_array(self.controller.capture_point.step_gain)
        held = ~a.cp_adjust_allowed
        for j, name in enumerate("xy"):
            ax = axes7[0, j]
            ax.plot(cp_t, 1000 * a.cp_raw[:, j], linewidth=1.2, label="Raw (K_CP * e_DCM)")
            ax.plot(cp_t, 1000 * a.cp_deadzone[:, j], "--", linewidth=1.3, label="After dead zone")
            ax.plot(cp_t, 1000 * a.cp_limited[:, j], ":", linewidth=2.0, label="After saturation")
            if dz_mm[j] > 0:
                ax.axhspan(-dz_mm[j], dz_mm[j], color="0.5", alpha=0.10,
                           label="Dead zone (raw input)")
            ax.axhline(lim_mm[j], color="black", linestyle="--", linewidth=0.8, label="CP limit")
            ax.axhline(-lim_mm[j], color="black", linestyle="--", linewidth=0.8, label="_nolegend_")
            self._style_axis(ax, f"CP {name.upper()} | K={gain[j]:g}, dz={dz_mm[j]:g} mm", "Correction (mm)")
            ax.set_xlabel("")

            ax = axes7[1, j]
            limited = 1000 * a.cp_limited[:, j]
            landing = 1000 * a.cp_landing_offset[:, j]
            ax.plot(cp_t, limited, "--", linewidth=1.3, label="CP after saturation")
            ax.plot(cp_t, landing, linewidth=1.7, label="Stored landing - nominal")
            ax.plot(cp_t[held], landing[held], "o", markersize=3.2,
                    color="black", linestyle="none", label="Update blocked / held")
            self._style_axis(ax, f"Landing offset {name.upper()}", "Offset (mm)")
            ax.set_xlabel("Controller time t_k (s)")
        fig7.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.5)

        # Figure 8: actual base attitude relative to world, in degrees.
        # The zero line is a visual reference, not an IK attitude command.
        fig8, axes8 = plt.subplots(3, 1, figsize=(12.5, 8.0), sharex=True,
                                  constrained_layout=False)
        fig8.suptitle(f"{self.case_name} | Body orientation: Roll / Pitch / Yaw",
                      fontweight="bold")
        rpy_deg = np.rad2deg(a.body_rpy)
        for j, name in enumerate(("Roll", "Pitch", "Yaw")):
            ax = axes8[j]
            ax.plot(t, rpy_deg[:, j], linewidth=1.5, label=f"{name.lower()}_actual")
            ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
            self._style_axis(ax, name, f"{name} (deg)")
            if j != 2:
                ax.set_xlabel("")
        fig8.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        # Figure 9: GRF comparison. Columns are L/R/total, rows are X/Y/Z.
        # The same vertical scale per component permits direct comparison.
        # No filtering or clipping; actual = last evaluated physics substep.
        fig9, axes9 = plt.subplots(3, 3, figsize=(15, 10), sharex=True,
                                  sharey="row", constrained_layout=False)
        pred_note = ("used in compensation" if np.all(
            a.compensation_mode == "gravity_wrench_compensation")
            else "model prediction; not applied in baseline/gravity-only")
        fig9.suptitle(f"{self.case_name} | Ground reaction forces\n"
                      f"LIPM + force distribution ({pred_note}) / MuJoCo",
                      fontweight="bold")
        pred = np.concatenate((a.contact_forces_pred,
                               a.total_force_pred[:, None, :]), axis=1)
        actual = np.concatenate((a.contact_forces_actual,
                                 a.total_force_actual[:, None, :]), axis=1)
        for j, component in enumerate("xyz"):
            for k, foot in enumerate(("Left foot", "Right foot", "Total force")):
                ax = axes9[j, k]
                ax.plot(t, pred[:, k, j], color="tab:blue", linestyle="--",
                        linewidth=1.6, label="Predicted")
                ax.plot(t, actual[:, k, j], color="tab:orange", linewidth=1.2,
                        alpha=0.9, label="Actual")
                ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
                self._style_axis(ax, f"{foot} | f_{component}", f"f_{component} (N)")
                if j != 2:
                    ax.set_xlabel("")
        fig9.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.2)

        # Figure 10: per-foot friction feasibility and actual slip indicators.
        # Actual resultant friction capacity = sum_j(mu_j * fn_j).
        # Local maxima catch slip that can be hidden by force cancellation.
        fig10, axes10 = plt.subplots(4, 2, figsize=(14, 11), sharex=True,
                                    sharey="row", constrained_layout=False)
        fig10.suptitle(f"{self.case_name} | Friction cone and contact slip diagnostics",
                       fontweight="bold")
        ft_pred = np.linalg.norm(a.contact_forces_pred[..., :2], axis=-1)
        ft_actual = np.linalg.norm(a.contact_forces_actual[..., :2], axis=-1)
        bound_pred = a.contact_forces_pred[..., 2] * self.friction_mu_pred[None, :]
        for k, foot in enumerate(("Left foot", "Right foot")):
            for row, ft, bound, label in (
                    (0, ft_pred, bound_pred, "Predicted"),
                    (1, ft_actual, a.friction_limit_actual, "Actual")):
                ax = axes10[row, k]
                ax.plot(t, ft[:, k], color="tab:blue" if row == 0 else "tab:orange",
                        linewidth=1.3, label="Tangential resultant")
                ax.plot(t, bound[:, k], color="black", linestyle="--",
                        linewidth=1.2, label="Friction limit")
                ax.fill_between(t, bound[:, k], ft[:, k],
                                where=ft[:, k] > bound[:, k] + 1e-6,
                                color="tab:red", alpha=0.25, label="Above limit")
                title = f"{foot} | {label} friction cone"
                if row == 0:
                    title += f" (mu={self.friction_mu_pred[k]:g})"
                self._style_axis(ax, title, "Force (N)")
                ax.set_xlabel("")
            ax = axes10[2, k]
            ax.plot(t, a.contact_friction_ratio_max[:, k], color="tab:purple",
                    linewidth=1.2, label="Max loaded point ratio")
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0,
                       label="Cone boundary")
            self._style_axis(ax, f"{foot} | Local cone utilization", "Ratio (-)")
            ax.set_xlabel("")
            ax = axes10[3, k]
            ax.plot(t, a.contact_slip_speed_max[:, k], color="tab:green",
                    linewidth=1.2, label="Max loaded point speed")
            ax.axhline(self.slip_speed_reference, color="black", linestyle="--",
                       linewidth=1.0, label="Reference (not a slip guarantee)")
            self._style_axis(ax, f"{foot} | Relative tangential velocity", "Speed (m/s)")
        fig10.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        # Figure 11: external contact moments, not joint torques. Both
        # wrenches are expressed about the same predicted IK site in {P}.
        fig11, axes11 = plt.subplots(3, 2, figsize=(13.5, 9), sharex=True,
                                    sharey="row", constrained_layout=False)
        fig11.suptitle(f"{self.case_name} | Contact moments at predicted IK foot sites\n"
                       f"CoP model ({pred_note}) / MuJoCo wrench transported to same point",
                       fontweight="bold")
        for j, component in enumerate("xyz"):
            for k, foot in enumerate(("Left foot", "Right foot")):
                ax = axes11[j, k]
                ax.plot(t, a.contact_moments_pred[:, k, j], color="tab:blue",
                        linestyle="--", linewidth=1.6, label="Predicted")
                ax.plot(t, a.contact_moments_actual[:, k, j], color="tab:orange",
                        linewidth=1.2, alpha=0.9, label="Actual (same point)")
                ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
                self._style_axis(ax, f"{foot} | M_{component}", f"M_{component} (N·m)")
                if j != 2:
                    ax.set_xlabel("")
        fig11.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.2)

        # Figures 12 and 13: same-sample, hypothetical extra compensation
        # from replacing the predicted wrench alone. Invalid controller ticks
        # are masked in these figures; no smoothing or clipping of residuals.
        # In baseline/gravity-only modes the reference is the hypothetical
        # full predicted-wrench model, not the command used in those modes.
        valid_mask = a.valid[:, None]
        fig12, axes12 = plt.subplots(5, 2, figsize=(14, 12), sharex=True,
                                      sharey="row", constrained_layout=False)
        fig12.suptitle(f"{self.case_name} | Contact wrench residual torque\n"
                       "-J_IK^T (w_actual - w_predicted) | unscaled, diagnostic only",
                       fontweight="bold")
        fig13, axes13 = plt.subplots(5, 2, figsize=(14, 12), sharex=True,
                                      sharey="row", constrained_layout=False)
        fig13.suptitle(f"{self.case_name} | Equivalent joint position residual\n"
                       "alpha/Kp times residual torque | before clipping, diagnostic only",
                       fontweight="bold")
        for fig, axes, values, unit, prefix in (
                (fig12, axes12, (a.delta_tau_force, a.delta_tau_moment,
                                 a.delta_tau_residual), "Torque (N·m)", "tau"),
                (fig13, axes13, tuple(np.rad2deg(v) for v in
                                     (a.delta_q_force, a.delta_q_moment,
                                      a.delta_q_residual)), "Angle (deg)", "q")):
            parts = [np.where(valid_mask, v, np.nan) for v in values]
            for j, name in enumerate(JOINT_NAMES):
                ax = axes[j % 5, j // 5]
                ax.plot(t, parts[0][:, j], color="tab:blue", linewidth=1.2,
                        label=f"Delta {prefix}_force")
                ax.plot(t, parts[1][:, j], color="tab:orange", linewidth=1.2,
                        label=f"Delta {prefix}_moment")
                ax.plot(t, parts[2][:, j], color="tab:green", linewidth=1.6,
                        linestyle="--", label=f"Delta {prefix}_total")
                ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
                self._style_axis(ax, name, unit)
                if j % 5 != 4:
                    ax.set_xlabel("")
            fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.2)

        self.figures = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9,
                        fig10, fig11, fig12, fig13]
        return self.figures

    def show(self, block: bool = True):
        import matplotlib.pyplot as plt
        self.make_figures()
        # run_common invokes this after the viewer context has exited.
        # Matplotlib owns its event loop; no plt.pause or viewer.sync here.
        plt.show(block=block)
        return self.figures
