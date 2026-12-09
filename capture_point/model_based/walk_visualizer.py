
"""Walking diagnostics overlay for the MuJoCo passive viewer.

Implements:
    - ZMP and ZMP trajectory.
    - Support polygon and support history.
    - External-force arrows.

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

    def __init__(
        self,
        *,
        zmp_enabled=True,
    ):

        self.zmp_enabled = bool(zmp_enabled)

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

    # ==================================================
    # 3. ZMP and support polygon update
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
    # 4. Common MuJoCo drawing primitives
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
    # 5. External force visualization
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
    # 6. Draw ZMP and support polygon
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
    # 7. Draw all visualization overlays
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

        if self.zmp_enabled:

            self._draw_zmp(scene)
