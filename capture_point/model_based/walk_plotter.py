"""RAM-only plotting for Open Duck Mini V6 model-based walking.

Called by run.py after each physics interval. Matplotlib is imported
only when figures are created, after the MuJoCo viewer has closed.
Positions: support-anchored planning coordinates, consistent with run.py.
DCM: planned CoM + MPC velocity/omega; actual anchored CoM + GT velocity/omega.
ZMP: predicted LIPM-MPC output and measured foot-ground contact wrench.
Actual ZMP uses the same support-anchor translation as CoM. No contact or
insufficient normal force produces NaN (a gap in the figure).
Contact forces: actual foot-ground forces from the last physics evaluation.
Contact moments: about the measured IK foot sites, expressed in world axes.
Support diagnostics: measured rectangular geometry with an adjustable outer-edge
padding, and >5 N per-foot activation; ZMP sums only those active feet.
CP diagnostics are recorded at controller time t[k], not post-physics time.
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
    joint_ref_ik: np.ndarray         # (T,10), before joint-limit clipping
    joint_actual: np.ndarray         # (T,10), measured joint angle
    dcm_plan: np.ndarray             # (T,2), m
    dcm_actual: np.ndarray           # (T,2), m
    velocity_plan: np.ndarray        # (T,2), MPC velocity, m/s
    joint_cmd: np.ndarray            # (T,10), final clipped/held command
    tau_actual: np.ndarray           # (T,10), actuator torque at last physics substep, N*m
    contact: np.ndarray              # (T,2), planned support flags
    foot_z_ref: np.ndarray           # (T,2), reference site z relative to home, m
    foot_z_actual: np.ndarray        # (T,2), actual site z relative to home, m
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
    contact_forces_actual: np.ndarray # (T,2,3), actual GRF in {W}, N; L,R
    total_force_actual: np.ndarray   # (T,3), actual total foot-ground GRF, N
    contact_moments_actual: np.ndarray # (T,2,3), about measured sites, world axes, N*m
    friction_limit_actual: np.ndarray # (T,2), sum of mu_j * normal_force_j, N
    contact_friction_ratio_max: np.ndarray # (T,2), max local cone utilization, NaN unloaded
    contact_slip_speed_max: np.ndarray # (T,2), max loaded point tangent speed, m/s
    valid: np.ndarray                # (T,), controller validity flag
    cp_time: np.ndarray              # (T,), controller time before physics, s
    cp_gain: np.ndarray              # (T,2), actual applied gains at t_k
    cp_raw: np.ndarray               # (T,2), gain * raw DCM error, m
    cp_deadzone: np.ndarray          # (T,2), gain * dead-zoned DCM error, m
    cp_limited: np.ndarray           # (T,2), after saturation, m
    cp_landing_offset: np.ndarray    # (T,2), stored landing minus nominal, m
    cp_adjust_allowed: np.ndarray    # (T,), update permission
    requested_step_ticks: np.ndarray # (T,), requested duration at t_k
    timing_request_present: np.ndarray # (T,), explicit request flag
    step_ticks: np.ndarray           # (T,), applied duration at t_k
    dsp_ticks: np.ndarray            # (T,), applied DSP at t_k
    step_timing_update_allowed: np.ndarray # (T,), commit at t_k
    gait_phase: np.ndarray           # (T,2), scheduler phase at t_(k+1)
    # Foot XY diagnostics (scheduled landing, not contact-event detection).
    foot_xy_ref: np.ndarray           # (T,2,2), L/R trajectory in fixed plan coordinates
    foot_xy_actual: np.ndarray        # (T,2,2), L/R measured world XY
    landing_nominal: np.ndarray       # (T,2), active swing foot nominal target
    landing_updated: np.ndarray       # (T,2), final stored CP target at current tick
    landing_actual: np.ndarray        # (T,2), measured swing foot site
    landing_relative_nominal: np.ndarray  # (T,2), nominal minus planned stance site
    landing_relative_updated: np.ndarray  # (T,2), CP target minus planned stance site
    landing_relative_actual: np.ndarray   # (T,2), measured swing minus measured stance
    landing_foot: np.ndarray          # (T,), 0=L, 1=R
    landing_boundary: np.ndarray      # (T,), completed planned step


class WalkPlotter:
    def __init__(self, controller: Any, env_index: int = 0,
                 case_name: str | None = None, *, planar_diagnostics: bool = True):
        if not controller.initialized:
            raise ValueError("Call controller.reset() before WalkPlotter().")
        if not 0 <= env_index < controller.n:
            raise ValueError("env_index outside controller batch")
        self.controller = controller
        self.env_index = int(env_index)
        self.case_name = str(case_name if case_name is not None else "V6 - BAM M5")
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

        # Names match the V6 scene and robot XML.
        # The contact calculation is for the current horizontal floor model.
        self.planar_diagnostics = bool(planar_diagnostics)
        self.floor_geom_id = int(model.geom("floor").id) if self.planar_diagnostics else -1
        foot_ids = tuple(
            int(model.geom(name).id)
            for name in ("left_foot_collision", "right_foot_collision")
        )
        self.foot_geom_ids = frozenset(foot_ids)
        self.foot_geom_to_index = {gid: i for i, gid in enumerate(foot_ids)}
        if ((self.planar_diagnostics and self.floor_geom_id < 0)
                or min(self.foot_geom_ids) < 0 or len(self.foot_geom_ids) != 2):
            raise ValueError("Expected floor and two named foot collision geoms")
        self.zmp_min_normal_force = 0.05  # N; ignore near-zero denominator
        # Actual cone uses contact.friction from the solver.
        self.friction_min_point_load = 0.05  # N; exclude unloaded points in ratios/speed
        self.slip_speed_reference = 0.01    # m/s, diagnostic reference only

        self.lipm_height = float(controller.lipm_height)
        self.omega = float(controller.capture_point.omega)
        if not np.isfinite(self.omega) or self.omega <= 0:
            raise ValueError("LIPM omega must be finite and positive")
        # Fixed initial reference for both feet; do not re-anchor on stance.
        self.foot_z_home = self._float_array(
            controller.planner.feet0[self.env_index, :, 2])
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
            raise ValueError("Friction diagnostics require elliptic contact cone")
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
                    raise ValueError("Friction diagnostics require condim=3 foot-floor contacts")
                mu1, mu2 = np.asarray(c.friction[:2], dtype=np.float64)
                if not (np.isfinite([mu1, mu2]).all() and mu1 > 0.0 and
                        np.isclose(mu1, mu2, rtol=1e-6, atol=1e-9)):
                    raise ValueError("Friction diagnostics require positive isotropic sliding friction")
                # In MuJoCo contact coordinates, wrench[0] is normal force.
                # For a flat floor, its magnitude equals the upward load.
                if not np.allclose(sign * R_wc[:, 0], [0., 0., 1.], atol=1e-6):
                    raise ValueError("Friction diagnostics require upward floor reaction normals")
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
        is about (0,0,floor_z). Upper ZMP panels remain independent of this filter.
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

    def record(self, output: Any, data: Any, velocity_cmd: Any, *,
               requested_step_ticks: Any = None) -> None:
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

        # Same reference-foot anchoring as run.py, at t[k+1].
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

        if self.planar_diagnostics:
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
        else:
            # Undefined, not zero measured force, when planar diagnostics are disabled.
            zmp_world = np.full(2, np.nan)
            zmp_actual = np.full(2, np.nan)
            ground_fz = np.nan
            zmp_valid = False
            foot_forces = np.full((2, 3), np.nan)
            friction_limit = np.full(2, np.nan)
            local_ratio = np.full(2, np.nan)
            slip_speed = np.full(2, np.nan)
            foot_moments_own = np.full((2, 3), np.nan)
            support_active = np.zeros(2, dtype=bool)
            support_polygon = np.full((8, 2), np.nan)
            support_count = 0
            support_zmp = np.full(2, np.nan)
            support_margin = np.nan

        # WalkOutput timing is captured before scheduler.count(). The
        # current scheduler phase is at t_(k+1), like output.contact.
        applied_ticks = int(output.step_ticks[i].item())
        request_present = requested_step_ticks is not None
        if request_present:
            requested = self._to_numpy(requested_step_ticks)
            if requested.ndim == 0:
                requested = requested.item()
            elif requested.shape == (self.controller.n,):
                requested = requested[i].item()
            else:
                raise ValueError("requested_step_ticks must be scalar or (B,)")
            if not np.isfinite(requested) or int(requested) != requested or requested < 2:
                raise ValueError("requested_step_ticks must be an integer >= 2")
            requested = int(requested)
        else:
            requested = applied_ticks  # finite placeholder; hidden in plot

        # Planner targets belong to output.j_now at t_k, while the
        # scheduler has already advanced to t_(k+1). Sample the old swing
        # foot at the planned step boundary, not the next swing foot.
        planner = self.controller.planner
        scheduler = self.controller.scheduler
        stance_idx = int(scheduler.stance_feet(output.j_now)[i].item())
        swing_idx = 1 - stance_idx
        landing_boundary = bool((scheduler.step_id[i] != output.j_now[i]).item())
        measured_xy = self._float_array(gt.feet_pos[i, :, :2])
        ref_xy = self._float_array(feet_plan[:, :2])
        nominal_xy = self._float_array(planner.nominal_landing[i, :2])
        updated_xy = self._float_array(planner.updated_landing[i, :2])
        stance_plan_xy = self._float_array(planner.feet_start[i, stance_idx, :2])
        stance_meas_xy = measured_xy[stance_idx]
        swing_meas_xy = measured_xy[swing_idx]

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
            # Actuator torque computed in the last mj_step, not net joint load.
            "tau_actual": self._float_array(d.qfrc_actuator[self.dof_addresses]),
            "contact": self._to_numpy(output.contact[i]).astype(bool),
            "foot_z_ref": self._float_array(feet_plan[:, 2]) - self.foot_z_home,
            "foot_z_actual": self._float_array(gt.feet_pos[i, :, 2]) - self.foot_z_home,
            "foot_xy_ref": ref_xy,
            "foot_xy_actual": measured_xy,
            "landing_nominal": nominal_xy,
            "landing_updated": updated_xy,
            "landing_actual": swing_meas_xy.copy(),
            "landing_relative_nominal": nominal_xy - stance_plan_xy,
            "landing_relative_updated": updated_xy - stance_plan_xy,
            "landing_relative_actual": swing_meas_xy - stance_meas_xy,
            "landing_foot": swing_idx,
            "landing_boundary": landing_boundary,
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
            "contact_forces_actual": foot_forces,
            "total_force_actual": foot_forces.sum(axis=0),
            "contact_moments_actual": foot_moments_own,
            "friction_limit_actual": friction_limit,
            "contact_friction_ratio_max": local_ratio,
            "contact_slip_speed_max": slip_speed,
            "valid": bool(output.valid[i].item()),
            "cp_time": float(output.cp_time[i].item()),
            "cp_gain": self._float_array(output.cp_gain[i]),
            "cp_raw": self._float_array(output.cp_raw[i]),
            "cp_deadzone": self._float_array(output.cp_deadzone[i]),
            "cp_limited": self._float_array(output.cp_limited[i]),
            "cp_landing_offset": self._float_array(output.cp_landing_offset[i]),
            "cp_adjust_allowed": bool(output.cp_adjust_allowed[i].item()),
            "requested_step_ticks": requested,
            "timing_request_present": request_present,
            "step_ticks": applied_ticks,
            "dsp_ticks": int(output.dsp_ticks[i].item()),
            "step_timing_update_allowed": bool(output.step_timing_update_allowed[i].item()),
            "gait_phase": self._float_array(self.controller.scheduler.gait_phase()[i]),
        }
        for key, value in sample.items():
            if not self.planar_diagnostics and key in (
                "ground_normal_force", "contact_forces_actual", "total_force_actual",
                "contact_moments_actual", "friction_limit_actual",
            ):
                continue  # explicitly unavailable, NaN placeholders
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

    def _foot_xy_figures(self, a):
        import matplotlib.pyplot as plt

        # Fixed initial plan/world axes. Absolute discrepancy includes drift;
        # do not re-anchor each foot independently (would hide placement error).
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8), sharex=True)
        fig.suptitle(f"{self.case_name} | Foot XY trajectory and landing targets",
                     fontweight="bold")
        rel_fig, rel_axes = plt.subplots(2, 2, figsize=(13.5, 8), sharex=True)
        rel_fig.suptitle(f"{self.case_name} | Stance-relative landing at planned step end",
                         fontweight="bold")
        for foot, name in enumerate(("Left", "Right")):
            mask = a.landing_boundary & (a.landing_foot == foot) & a.valid
            for j, axis in enumerate("XY"):
                ax = axes[foot, j]
                ax.plot(a.time, a.foot_xy_ref[:, foot, j], "--", label="Swing/stance reference")
                ax.plot(a.time, a.foot_xy_actual[:, foot, j], label="Measured foot site")
                ax.plot(a.time[mask], a.landing_nominal[mask, j], "x", label="Nominal landing")
                ax.plot(a.time[mask], a.landing_updated[mask, j], "o", mfc="none",
                        label="CP-adjusted landing")
                ax.plot(a.time[mask], a.landing_actual[mask, j], ".", label="Actual at step end")
                self._style_axis(ax, f"{name} foot - {axis}", f"{axis} (m)")
                ax.legend(fontsize=8, loc="best")

                ax = rel_axes[foot, j]
                ax.plot(a.time[mask], 1000*a.landing_relative_nominal[mask, j], "x--",
                        label="Nominal")
                ax.plot(a.time[mask], 1000*a.landing_relative_updated[mask, j], "o--",
                        mfc="none", label="CP-adjusted")
                ax.plot(a.time[mask], 1000*a.landing_relative_actual[mask, j], ".-",
                        label="Measured")
                self._style_axis(ax, f"{name} landing - {axis} relative to stance", f"{axis} (mm)")
                ax.legend(fontsize=8, loc="best")

            if np.any(mask):
                err = a.landing_relative_actual[mask] - a.landing_relative_updated[mask]
                rmse = 1000*np.sqrt(np.mean(err**2, axis=0))
                shift = 1000*(a.landing_relative_updated[mask] - a.landing_relative_nominal[mask])
                correction_rms = np.sqrt(np.mean(shift**2, axis=0))
                loaded = int(np.sum(a.support_contact_actual[mask, foot]))
                print(f"[LANDING] {name}: {int(mask.sum())} valid planned step ends | "
                      f"relative tracking RMSE X={rmse[0]:.3f}, Y={rmse[1]:.3f} mm | "
                      f"CP offset RMS X={correction_rms[0]:.3f}, Y={correction_rms[1]:.3f} mm | "
                      f"loaded at sample={loaded}/{int(mask.sum())}")
            else:
                print(f"[LANDING] {name}: no valid completed step")
        fig.tight_layout(rect=(0, 0, 1, .94))
        rel_fig.tight_layout(rect=(0, 0, 1, .94))
        return [fig, rel_fig]

    def make_figures(self):
        import matplotlib.pyplot as plt

        a = self.get_data()
        t = a.time
        # Do not leave duplicate figures when show() is called again.
        for fig in self.figures:
            plt.close(fig)

        # CoM and velocity plots; retain the user command and MPC velocity.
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

        # Joint tracking against both the IK target and actual command.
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

        # DCM: no extra filtering or sample offset.
        fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True,
                                  constrained_layout=False)
        fig3.suptitle(f"{self.case_name} | DCM | omega = {self.omega:.4f} s^-1",
                      fontweight="bold")
        for j, name in enumerate("xy"):
            self._plot_pair(axes3[j], t, a.dcm_plan[:, j], a.dcm_actual[:, j],
                            f"DCM {name.upper()}: kế hoạch / thực tế",
                            f"DCM {name.upper()} (m)", f"DCM_{name}_plan", f"DCM_{name}_actual")
        fig3.tight_layout(rect=(0, 0, 1, 0.92))

        # Actual actuator torque. Pair left/right joints by row.
        fig4, axes4 = plt.subplots(5, 2, figsize=(14, 12), sharex=True,
                                  constrained_layout=False)
        fig4.suptitle(f"{self.case_name} | Mô-men thực tế do servo tạo ra",
                      fontweight="bold")
        for j, name in enumerate(JOINT_NAMES):
            ax = axes4[j % 5, j // 5]
            ax.plot(t, a.tau_actual[:, j], linewidth=1.5, label="tau_actual")
            ax.axhline(0, color="0.5", linewidth=0.8, linestyle=":")
            self._plot_limit_lines(ax, j)
            self._style_axis(ax, name, "Mô-men (N·m)")
            if j % 5 != 4:
                ax.set_xlabel("")
        fig4.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        if self.planar_diagnostics:
            # Combined ZMP time histories, support polygon and signed margin.
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize, LinearSegmentedColormap

            fig5 = plt.figure(figsize=(14.0, 9.5), layout="constrained",
                              num="ZMP / support polygon / margin")
            gs5 = fig5.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
            ax5x = fig5.add_subplot(gs5[0, 0])
            ax5y = fig5.add_subplot(gs5[0, 1], sharex=ax5x)
            ax5xy = fig5.add_subplot(gs5[1, 0])
            ax5m = fig5.add_subplot(gs5[1, 1], sharex=ax5x)
            fig5.suptitle(f"{self.case_name} | ZMP: MPC / actual / support polygon / margin",
                          fontweight="bold")

            # Time histories of ZMP x and y.
            for ax, j, name in ((ax5x, 0, "x"), (ax5y, 1, "y")):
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
                cmap = LinearSegmentedColormap.from_list(
                    "support_history", plt.get_cmap("viridis")(np.linspace(0.05, 0.75, 256)))
                norm = Normalize(vmin=t[0], vmax=max(t[-1], t[0] + 1e-9))
                for j, (closed, tk) in enumerate(zip(history, history_times)):
                    ax5xy.plot(closed[:, 0], closed[:, 1], linestyle="-",
                              color=cmap(norm(tk)), linewidth=1.35, alpha=0.95,
                              zorder=2, label="Support history" if j == 0 else "_nolegend_")
                sm = ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array(np.asarray(history_times))
                fig5.colorbar(sm, ax=ax5xy, label="Time (s)")
            if last_poly >= 0:
                v = a.support_polygon_xy[last_poly, :a.support_vertex_count[last_poly]]
                closed = np.vstack((v, v[0]))
                ax5xy.plot(closed[:, 0], closed[:, 1], color="tab:blue", linewidth=2.2,
                          linestyle="-", zorder=3, label="Last valid support boundary")
            xy = a.zmp_support_world
            ax5xy.plot(xy[:, 0], xy[:, 1], color="tab:red", linewidth=1.4, zorder=4, label="ZMP")
            valid_zmp = np.flatnonzero(np.isfinite(xy).all(axis=1))
            if valid_zmp.size:
                k = valid_zmp[-1]
                ax5xy.plot(*xy[k], "o", color="tab:red", markersize=5, zorder=5, label="Last valid ZMP")
            ax5xy.autoscale_view()
            ax5xy.set(xlabel="World X (m)", ylabel="World Y (m)")
            ax5xy.set_aspect("equal", adjustable="box")
            ax5xy.grid(True, alpha=0.3)
            ax5xy.set_title("World-XY support polygon and ZMP (active feet)", fontsize=11)
            ax5xy.legend(loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=2, fontsize=8)

            # Signed Euclidean distance to the same exterior hull.
            ax5m.axhline(0., color="black", linestyle="--", linewidth=1, label="Boundary")
            ax5m.plot(t, 1000*a.zmp_support_margin, color="tab:red", linewidth=1.2,
                      label="ZMP margin")
            self._style_axis(ax5m, "Signed ZMP stability margin", "ZMP margin (mm)")
            ax5m.set_xlabel("Time (s)")
            ax5m.legend(loc="best", fontsize=9)
        else:
            fig5 = None

        # Actual CP pipeline at t[k]. Use mm; held ticks are marked.
        fig6, axes6 = plt.subplots(2, 2, figsize=(14, 8), sharex=True,
                                  constrained_layout=False)
        fig6.suptitle(f"{self.case_name} | Capture Point: Dead Zone / Saturation / Landing",
                      fontweight="bold")
        cp_t = a.cp_time
        dz_mm = 1000.0 * self._float_array(self.controller.capture_point.dcm_deadzone)
        lim_mm = 1000.0 * self._float_array(self.controller.capture_point.step_limit)
        held = ~a.cp_adjust_allowed
        for j, name in enumerate("xy"):
            ax = axes6[0, j]
            ax.plot(cp_t, 1000 * a.cp_raw[:, j], linewidth=1.2, label="Raw (K_CP * e_DCM)")
            ax.plot(cp_t, 1000 * a.cp_deadzone[:, j], "--", linewidth=1.3,
                    label="K_CP * D(e_DCM)")
            ax.plot(cp_t, 1000 * a.cp_limited[:, j], ":", linewidth=2.0, label="After saturation")
            if dz_mm[j] > 0:
                # The vertical axis is correction (mm), NOT DCM error.
                # Convert the fixed DCM dead-zone using the gain at each tick.
                raw_band_mm = a.cp_gain[:, j] * dz_mm[j]
                ax.fill_between(cp_t, -raw_band_mm, raw_band_mm,
                                color="0.5", alpha=0.10,
                                label="Equivalent raw band (+/- K_CP * dz)")
            ax.axhline(lim_mm[j], color="black", linestyle="--", linewidth=0.8, label="CP limit")
            ax.axhline(-lim_mm[j], color="black", linestyle="--", linewidth=0.8, label="_nolegend_")
            self._style_axis(ax, f"CP {name.upper()} | DCM dz={dz_mm[j]:g} mm", "Correction (mm)")
            ax.set_xlabel("")

            ax = axes6[1, j]
            limited = 1000 * a.cp_limited[:, j]
            landing = 1000 * a.cp_landing_offset[:, j]
            ax.plot(cp_t, limited, "--", linewidth=1.3, label="CP after saturation")
            ax.plot(cp_t, landing, linewidth=1.7, label="Stored landing - nominal")
            ax.plot(cp_t[held], landing[held], "o", markersize=3.2,
                    color="black", linestyle="none", label="Update blocked / held")
            self._style_axis(ax, f"Landing offset {name.upper()}", "Offset (mm)")
            ax.set_xlabel("Controller time t_k (s)")
        fig6.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.5)

        # Actual base attitude relative to world, in degrees.
        fig7, axes7 = plt.subplots(3, 1, figsize=(12.5, 8.0), sharex=True,
                                  constrained_layout=False)
        fig7.suptitle(f"{self.case_name} | Body orientation: Roll / Pitch / Yaw",
                      fontweight="bold")
        rpy_deg = np.rad2deg(a.body_rpy)
        for j, name in enumerate(("Roll", "Pitch", "Yaw")):
            ax = axes7[j]
            ax.plot(t, rpy_deg[:, j], linewidth=1.5, label=f"{name.lower()}_actual")
            ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
            self._style_axis(ax, name, f"{name} (deg)")
            if j != 2:
                ax.set_xlabel("")
        fig7.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

        if self.planar_diagnostics:
            # Measured GRF: left, right and total in world axes.
            fig8, axes8 = plt.subplots(3, 3, figsize=(15, 10), sharex=True,
                                      sharey="row", constrained_layout=False)
            fig8.suptitle(f"{self.case_name} | Measured ground reaction forces",
                          fontweight="bold")
            actual = np.concatenate((a.contact_forces_actual,
                                     a.total_force_actual[:, None, :]), axis=1)
            for j, component in enumerate("xyz"):
                for k, foot in enumerate(("Left foot", "Right foot", "Total force")):
                    ax = axes8[j, k]
                    ax.plot(t, actual[:, k, j], color="tab:orange", linewidth=1.2,
                            label="Actual")
                    ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
                    self._style_axis(ax, f"{foot} | f_{component}", f"f_{component} (N)")
                    if j != 2:
                        ax.set_xlabel("")
            fig8.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.2)

            # Measured friction capacity, local cone utilization and slip speed.
            fig9, axes9 = plt.subplots(3, 2, figsize=(14, 9), sharex=True,
                                      sharey="row", constrained_layout=False)
            fig9.suptitle(f"{self.case_name} | Friction cone and contact slip diagnostics",
                          fontweight="bold")
            ft_actual = np.linalg.norm(a.contact_forces_actual[..., :2], axis=-1)
            bound = a.friction_limit_actual
            for k, foot in enumerate(("Left foot", "Right foot")):
                ax = axes9[0, k]
                ax.plot(t, ft_actual[:, k], color="tab:orange", linewidth=1.3,
                        label="Tangential resultant")
                ax.plot(t, bound[:, k], color="black", linestyle="--",
                        linewidth=1.2, label="Friction limit")
                ax.fill_between(t, bound[:, k], ft_actual[:, k],
                                where=ft_actual[:, k] > bound[:, k] + 1e-6,
                                color="tab:red", alpha=0.25, label="Above limit")
                self._style_axis(ax, f"{foot} | Actual friction cone", "Force (N)")
                ax.set_xlabel("")
                ax = axes9[1, k]
                ax.plot(t, a.contact_friction_ratio_max[:, k], color="tab:purple",
                        linewidth=1.2, label="Max loaded point ratio")
                ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0,
                           label="Cone boundary")
                self._style_axis(ax, f"{foot} | Local cone utilization", "Ratio (-)")
                ax.set_xlabel("")
                ax = axes9[2, k]
                ax.plot(t, a.contact_slip_speed_max[:, k], color="tab:green",
                        linewidth=1.2, label="Max loaded point speed")
                ax.axhline(self.slip_speed_reference, color="black", linestyle="--",
                           linewidth=1.0, label="Reference (not a slip guarantee)")
                self._style_axis(ax, f"{foot} | Relative tangential velocity", "Speed (m/s)")
            fig9.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)

            # Measured contact moments about actual foot sites, in world axes.
            fig10, axes10 = plt.subplots(3, 2, figsize=(13.5, 9), sharex=True,
                                        sharey="row", constrained_layout=False)
            fig10.suptitle(f"{self.case_name} | Measured contact moments at actual foot sites",
                           fontweight="bold")
            for j, component in enumerate("xyz"):
                for k, foot in enumerate(("Left foot", "Right foot")):
                    ax = axes10[j, k]
                    ax.plot(t, a.contact_moments_actual[:, k, j], color="tab:orange",
                            linewidth=1.2, label="Actual")
                    ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
                    self._style_axis(ax, f"{foot} | M_{component}", f"M_{component} (N·m)")
                    if j != 2:
                        ax.set_xlabel("")
            fig10.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.2)
        else:
            fig8 = fig9 = fig10 = None

        # Foot-site vertical trajectories relative to the fixed home pose.
        fig11, axes11 = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                     constrained_layout=True)
        fig11.suptitle(f"{self.case_name} | Swing foot height", fontweight="bold")
        for k, foot in enumerate(("Left foot", "Right foot")):
            ax = axes11[k]
            ax.plot(t, 1000.0 * a.foot_z_ref[:, k], "--", color="tab:blue",
                    linewidth=1.7, label="Reference")
            ax.plot(t, 1000.0 * a.foot_z_actual[:, k], color="tab:orange",
                    linewidth=1.3, label="Actual")
            ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle=":")
            # Planned swing shading, not measured contact state. The sample
            # belongs to the preceding control interval, ending at t[i].
            edges = np.r_[t[0] - self.controller.cfg.dt, t]
            swing = ~a.contact[:, k].astype(bool)
            changes = np.diff(np.r_[False, swing, False].astype(np.int8))
            starts = np.flatnonzero(changes == 1)
            stops = np.flatnonzero(changes == -1)
            for j, (start, stop) in enumerate(zip(starts, stops)):
                ax.axvspan(edges[start], edges[stop], color="tab:green",
                           alpha=0.10, linewidth=0,
                           label="Planned swing" if j == 0 else "_nolegend_")
            self._style_axis(ax, foot, "Height relative to home (mm)")
        axes11[0].set_xlabel("")

        # Timing fields refer to t_k. Gait phase and planned contact refer
        # to t_(k+1), after count(); do not mix the two sample times.
        dt = self.controller.cfg.dt
        timing_t = a.cp_time
        phase_t = timing_t + dt
        timing_edges = np.r_[timing_t, phase_t[-1]]
        def timing_step(ax, values, **kwargs):
            ax.step(timing_edges, np.r_[values, values[-1]], where="post", **kwargs)

        fig12, axes12 = plt.subplots(4, 1, figsize=(13, 10), sharex=True,
                                     constrained_layout=True)
        fig12.suptitle(f"{self.case_name} | Adaptive step timing", fontweight="bold")
        ax = axes12[0]
        if a.timing_request_present.any():
            timing_step(ax, np.where(a.timing_request_present,
                                     a.requested_step_ticks * dt, np.nan),
                        linestyle="--", color="tab:orange", label="Requested")
        timing_step(ax, a.step_ticks * dt, linewidth=1.6,
                    color="tab:blue", label="Applied")
        mask = a.step_timing_update_allowed.astype(bool)
        ax.scatter(timing_t[mask], dt * a.step_ticks[mask], s=11,
                   color="tab:green", zorder=3, label="New step / commit")
        self._style_axis(ax, "Requested and applied duration at t_k", "Step duration (s)")

        ax = axes12[1]
        timing_step(ax, a.dsp_ticks * dt, label="DSP", color="tab:orange")
        timing_step(ax, (a.step_ticks - a.dsp_ticks) * dt,
                    label="SSP", color="tab:blue")
        self._style_axis(ax, "Applied phase durations at t_k", "Duration (s)")

        ax = axes12[2]
        ax.plot(phase_t, a.gait_phase[:, 0], label="sin(phi)")
        ax.plot(phase_t, a.gait_phase[:, 1], "--", label="cos(phi)")
        self._style_axis(ax, "Scheduler gait phase at t_(k+1)", "Phase encoding")
        ax.set_ylim(-1.1, 1.1)

        ax = axes12[3]
        ax.step(phase_t, a.contact[:, 0].astype(int), where="post", label="Left foot")
        ax.step(phase_t, 2 + a.contact[:, 1].astype(int), where="post", label="Right foot")
        self._style_axis(ax, "Planned contact at t_(k+1)", "Contact state")
        ax.set_yticks([0, 1, 2, 3], ["L swing", "L support", "R swing", "R support"])
        ax.set_ylim(-0.25, 3.25)
        ax.set_xlabel("Controller time (s)")
        for ax in axes12[:-1]:
            ax.set_xlabel("")

        self.figures = [fig for fig in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12)
                        if fig is not None]
        self.figures.extend(self._foot_xy_figures(a))
        return self.figures

    def show(self, block: bool = True):
        import matplotlib.pyplot as plt
        self.make_figures()
        # Matplotlib owns its event loop after the viewer context exits.
        plt.show(block=block)
        return self.figures
