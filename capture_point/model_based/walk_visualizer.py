
"""Walking diagnostics overlay for the MuJoCo passive viewer.

Implements:
    - ZMP and ZMP trajectory.
    - Support polygon and support history.
    - External-force arrows.
    - Desired swing-foot trajectory.

Desired swing paths are stance-relative. The active path is
translated by the measured stance position each control tick.

No physics calls and no modifications to model or data.
This class owns user_scn decorations; caller holds viewer.lock()
while drawing.
"""
from collections import deque

import mujoco
import numpy as np


class WalkVisualizer:
    """Visual-only overlays for walking."""

    # ==================================================
    # 1. ZMP visualization parameters
    # ==================================================

    HISTORY_INTERVAL = 0.50
    TRAIL_INTERVAL = 0.06

    # ==================================================
    # 2. External force visualization parameters
    # ==================================================

    PUSH_ARROW_LENGTH = 0.12
    PUSH_ARROW_WIDTH = 0.008

    # ==================================================
    # 3. Swing trajectory visualization parameters
    # ==================================================

    SWING_TRAJECTORY_COLOR = (
        0.70,
        0.20,
        0.95,
        1.00,
    )

    SWING_TRAJECTORY_WIDTH = 0.002
    SWING_MARKER_RADIUS = 0.004
    SWING_MAX_POINTS = 40

    def __init__(
        self,
        *,
        zmp_enabled=True,
        swing_enabled=True,
    ):

        self.zmp_enabled = bool(zmp_enabled)
        self.swing_enabled = bool(swing_enabled)

        # ----------------------------------------------
        # External force
        # ----------------------------------------------

        self._external_force = None

        # ----------------------------------------------
        # ZMP and support polygon
        # ----------------------------------------------

        self.history = deque(maxlen=512)
        self.segments = deque(maxlen=2048)

        self.polygon = np.empty((0, 2))
        self.zmp = np.full(2, np.nan)

        self.floor_z = 0.0
        self.time = -np.inf

        self.mode = None
        self.last_outline_time = -np.inf

        self.trail_point = None
        self.trail_time = -np.inf

        # ----------------------------------------------
        # Desired swing trajectory
        # ----------------------------------------------

        self.reset_swing_trajectory()

    # ==================================================
    # 4. ZMP and support polygon update
    # ==================================================

    def update_zmp(
        self,
        time_s,
        active,
        polygon,
        zmp,
        floor_z=0.0,
    ):
        """Record one post-physics sample."""

        t = float(time_s)

        if t < self.time:

            WalkVisualizer.__init__(
                self,
                zmp_enabled=self.zmp_enabled,
                swing_enabled=self.swing_enabled,
            )

        self.time = t
        self.floor_z = float(floor_z)

        mode = tuple(bool(x) for x in active)

        changed = mode != self.mode

        self.mode = mode

        self.polygon = (
            np.asarray(polygon, dtype=float)
            .reshape(-1, 2)
            .copy()
        )

        if (
            len(self.polygon) < 3
            or not np.isfinite(self.polygon).all()
        ):
            self.polygon = np.empty((0, 2))

        self.zmp = (
            np.asarray(zmp, dtype=float)
            .reshape(2)
            .copy()
        )

        if (
            len(self.polygon)
            and (
                changed
                or t - self.last_outline_time
                >= self.HISTORY_INTERVAL - 1e-9
            )
        ):

            self.history.append(
                (
                    t,
                    self.floor_z,
                    self.polygon.copy(),
                )
            )

            self.last_outline_time = t

        # Invalid ZMP breaks the trajectory.

        if not np.isfinite(self.zmp).all():

            self.trail_point = None
            self.trail_time = -np.inf

            return

        point = np.array([
            *self.zmp,
            self.floor_z + 0.010,
        ])

        if self.trail_point is None:

            self.trail_point = point
            self.trail_time = t

        elif (
            t - self.trail_time
            >= self.TRAIL_INTERVAL - 1e-9
        ):

            self.segments.append(
                (
                    self.trail_point.copy(),
                    point.copy(),
                )
            )

            self.trail_point = point
            self.trail_time = t

    # ==================================================
    # 5. Desired swing trajectory update
    # ==================================================

    def reset_swing_trajectory(self):
        """Clear relative swing paths and their World-frame anchors (L, R)."""
        self._swing_points = [
            deque(maxlen=self.SWING_MAX_POINTS),
            deque(maxlen=self.SWING_MAX_POINTS),
        ]
        self._swing_active = np.zeros(2, dtype=bool)
        self._swing_anchor_world = np.zeros((2, 3), dtype=np.float64)
        self._swing_time = -np.inf

    def _append_swing_point(self, foot_id, point):
        """Store a desired swing-minus-stance vector in world-aligned axes."""
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.isfinite(point).all():
            return
        history = self._swing_points[foot_id]
        if not history or np.linalg.norm(point - history[-1]) > 1e-8:
            history.append(point.copy())

    def _swing_world_points(self, foot_id):
        """Translate the WHOLE relative path using its current/frozen anchor."""
        anchor = self._swing_anchor_world[foot_id]
        return [point + anchor for point in self._swing_points[foot_id]]

    def update_swing_trajectory(self, time_s, output, *, feet_world):
        """Display generated foot references relative to the planned stance.

        output.feet_des: (B,2,3), L/R, at t_(k+1), planning axes parallel to W.
        output.contact: planned contacts at the same command time.
        feet_world: measured foot-site positions (2,3), L/R, in W.

        r_des = p_swing_des - p_stance_des
        p_visual = p_stance_actual_world + r_des

        Keep all samples relative, not historical World points. Refresh the
        anchor every SSP tick and once at SSP->DSP, then freeze it until the
        next swing of that foot. This is a stance-relative reference overlay,
        not a World-fixed history or a measured swing-foot trajectory.
        The MJLab environment origin cancels in the relative vector.
        """
        if not self.swing_enabled or output is None:
            return
        t = float(time_s)
        if not np.isfinite(t):
            return
        if t < self._swing_time - 1e-9:
            self.reset_swing_trajectory()
        if abs(t - self._swing_time) <= 1e-9:
            return

        if not bool(output.valid[0]):
            self.reset_swing_trajectory()
            self._swing_time = t
            return

        feet_plan = output.feet_des[0].detach().cpu().numpy().astype(np.float64)
        contact = output.contact[0].detach().cpu().numpy().astype(bool)
        feet_world = np.asarray(feet_world, dtype=np.float64)
        if (
            feet_plan.shape != (2, 3)
            or feet_world.shape != (2, 3)
            or contact.shape != (2,)
            or not np.isfinite(feet_plan).all()
            or not np.isfinite(feet_world).all()
            or not contact.any()
        ):
            self.reset_swing_trajectory()
            self._swing_time = t
            return

        swing_mask = ~contact
        for foot_id in range(2):
            stance_id = 1 - foot_id
            is_swinging = bool(swing_mask[foot_id])
            was_swinging = bool(self._swing_active[foot_id])

            if is_swinging:
                if not was_swinging:
                    self._swing_points[foot_id].clear()
                # Relative geometry remains independent of planner translation.
                relative = feet_plan[foot_id] - feet_plan[stance_id]
                self._append_swing_point(foot_id, relative)
                # Measured stance translation moves the entire active curve.
                self._swing_anchor_world[foot_id] = feet_world[stance_id]

            elif was_swinging:
                # Finish the old swing relative to its OLD stance foot, even
                # though the contact scheduler has now entered DSP.
                if contact.all():
                    relative = feet_plan[foot_id] - feet_plan[stance_id]
                    self._append_swing_point(foot_id, relative)
                    self._swing_anchor_world[foot_id] = feet_world[stance_id]
                # Freeze the completed curve; do not move it during later DSP.

        self._swing_active[:] = swing_mask
        self._swing_time = t

    # ==================================================
    # 6. Common MuJoCo drawing primitives
    # ==================================================

    @staticmethod
    def _segment(
        scene,
        a,
        b,
        color,
        width,
    ):

        if scene.ngeom >= scene.maxgeom:
            return False

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)

        if not (
            np.isfinite(a).all()
            and np.isfinite(b).all()
        ):
            return False

        if np.linalg.norm(b - a) < 1e-8:
            return True

        geom = scene.geoms[scene.ngeom]

        kind = mujoco.mjtGeom.mjGEOM_CAPSULE

        mujoco.mjv_initGeom(
            geom,
            kind,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )

        mujoco.mjv_connector(
            geom,
            kind,
            width,
            a,
            b,
        )

        geom.category = mujoco.mjtCatBit.mjCAT_DECOR

        scene.ngeom += 1

        return True

    @classmethod
    def _outline(
        cls,
        scene,
        polygon,
        z,
        color,
        width,
    ):

        if len(polygon) < 3:
            return

        # Do not draw a partial hull.

        if scene.maxgeom - scene.ngeom < len(polygon):
            return

        for a, b in zip(
            polygon,
            np.roll(polygon, -1, axis=0),
        ):

            cls._segment(
                scene,
                (*a, z),
                (*b, z),
                color,
                width,
            )

    @staticmethod
    def _marker(
        scene,
        xy,
        z,
    ):

        if (
            scene.ngeom >= scene.maxgeom
            or not np.isfinite(xy).all()
        ):
            return

        geom = scene.geoms[scene.ngeom]

        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.009),
            np.array([*xy, z]),
            np.eye(3).ravel(),
            np.array(
                [1.0, 0.05, 0.05, 1.0],
                dtype=np.float32,
            ),
        )

        geom.category = mujoco.mjtCatBit.mjCAT_DECOR

        scene.ngeom += 1

    # ==================================================
    # 7. External force visualization
    # ==================================================

    def update_external_force(
        self,
        point=None,
        force=None,
        key=None,
        *,
        nominal_force=2.0,
    ):
        """Cache an active force arrow in World coordinates."""

        self._external_force = None

        if point is None or force is None:
            return

        p = (
            np.asarray(point, dtype=float)
            .reshape(3)
            .copy()
        )

        f = (
            np.asarray(force, dtype=float)
            .reshape(3)
            .copy()
        )

        if not (
            np.isfinite(p).all()
            and np.isfinite(f).all()
        ):
            return

        if (
            not np.isfinite(nominal_force)
            or nominal_force <= 0
        ):
            raise ValueError(
                "nominal_force must be finite and positive"
            )

        if np.linalg.norm(f) < 1e-8:
            return

        self._external_force = (
            p,
            p + self.PUSH_ARROW_LENGTH * f / nominal_force,
            key,
        )

    def _draw_external_force(
        self,
        scene,
    ):
        """Append the external-force arrow."""

        if (
            self._external_force is None
            or scene.ngeom >= scene.maxgeom
        ):
            return

        start, end, key = self._external_force

        rgba = np.array(
            [1.0, 0.15, 0.12, 1.0]
            if key == "W"
            else [0.12, 0.45, 1.0, 1.0],
            dtype=np.float32,
        )

        arrow = scene.geoms[scene.ngeom]

        kind = mujoco.mjtGeom.mjGEOM_ARROW

        mujoco.mjv_initGeom(
            arrow,
            kind,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            rgba,
        )

        mujoco.mjv_connector(
            arrow,
            kind,
            self.PUSH_ARROW_WIDTH,
            start,
            end,
        )

        arrow.category = mujoco.mjtCatBit.mjCAT_DECOR

        scene.ngeom += 1

    # ==================================================
    # 8. Draw desired swing trajectory
    # ==================================================

    def _draw_swing_marker(
        self,
        scene,
        point,
    ):

        if scene.ngeom >= scene.maxgeom:
            return

        point = np.asarray(
            point,
            dtype=np.float64,
        )

        if not np.isfinite(point).all():
            return

        geom = scene.geoms[scene.ngeom]

        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, self.SWING_MARKER_RADIUS),
            point,
            np.eye(3).ravel(),
            np.asarray(
                self.SWING_TRAJECTORY_COLOR,
                dtype=np.float32,
            ),
        )

        geom.category = mujoco.mjtCatBit.mjCAT_DECOR

        scene.ngeom += 1

    def _draw_swing_trajectory(self, scene):
        """Draw desired stance-relative swing trajectories in purple."""
        if not self.swing_enabled:
            return

        # Reproject the whole path, not just its newest point.
        points_world = [self._swing_world_points(i) for i in range(2)]
        for foot_id in range(2):
            points = points_world[foot_id]
            if self._swing_active[foot_id] and points:
                self._draw_swing_marker(scene, points[-1])

        foot_order = sorted(range(2), key=lambda i: not self._swing_active[i])
        for foot_id in foot_order:
            points = points_world[foot_id]
            for i in range(len(points) - 1, 0, -1):
                if scene.ngeom >= scene.maxgeom:
                    return
                self._segment(
                    scene, points[i - 1], points[i],
                    self.SWING_TRAJECTORY_COLOR, self.SWING_TRAJECTORY_WIDTH,
                )

    # ==================================================
    # 9. Draw ZMP and support polygon
    # ==================================================

    def _draw_zmp(
        self,
        scene,
    ):
        """Append ZMP marker, trajectory and support outlines."""

        self._marker(
            scene,
            self.zmp,
            self.floor_z + 0.014,
        )

        self._outline(
            scene,
            self.polygon,
            self.floor_z + 0.008,
            (0.02, 0.85, 0.98, 1.0),
            0.004,
        )

        if (
            self.trail_point is not None
            and np.isfinite(self.zmp).all()
        ):

            self._segment(
                scene,
                self.trail_point,
                (
                    *self.zmp,
                    self.floor_z + 0.010,
                ),
                (0.90, 0.12, 0.18, 0.85),
                0.002,
            )

        # Newest geometry first.

        for a, b in reversed(self.segments):

            if scene.ngeom >= scene.maxgeom:
                break

            self._segment(
                scene,
                a,
                b,
                (0.90, 0.12, 0.18, 0.85),
                0.002,
            )

        for t, z, polygon in reversed(self.history):

            if scene.ngeom >= scene.maxgeom:
                break

            if t == self.time:
                continue

            self._outline(
                scene,
                polygon,
                z + 0.006,
                (0.15, 0.60, 0.95, 0.28),
                0.0015,
            )

    # ==================================================
    # 10. Draw all visualization overlays
    # ==================================================

    def draw(
        self,
        viewer,
    ):
        """Render all owned overlays.

        Caller must hold viewer.lock().
        """

        scene = viewer.user_scn

        if scene is None:
            return

        scene.ngeom = 0

        # External-force arrow has highest priority.

        self._draw_external_force(scene)

        # Draw swing trajectories before potentially
        # long ZMP and support-polygon histories.

        if self.swing_enabled:

            self._draw_swing_trajectory(scene)

        if self.zmp_enabled:

            self._draw_zmp(scene)
