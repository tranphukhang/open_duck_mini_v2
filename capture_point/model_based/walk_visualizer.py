
"""Walking diagnostics overlay for the MuJoCo passive viewer.

Implements:
    - ZMP and ZMP trajectory.
    - Support polygon and support history.
    - External-force arrows.
    - Desired swing-foot trajectory.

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

            # Reset owned visual buffers when
            # simulation time moves backward.

            WalkVisualizer.__init__(
                self,
                zmp_enabled=self.zmp_enabled,
                swing_enabled=self.swing_enabled,
            )

        self.time = t

        self.floor_z = float(floor_z)

        mode = tuple(
            bool(x)
            for x in active
        )

        changed = mode != self.mode

        self.mode = mode

        self.polygon = (
            np.asarray(
                polygon,
                dtype=float,
            )
            .reshape(-1, 2)
            .copy()
        )

        if (
            len(self.polygon) < 3
            or not np.isfinite(
                self.polygon
            ).all()
        ):

            self.polygon = np.empty(
                (0, 2)
            )

        self.zmp = (
            np.asarray(
                zmp,
                dtype=float,
            )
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

        if not np.isfinite(
            self.zmp
        ).all():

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
        """Clear both feet's trajectory histories."""

        # Foot order: left, right.

        self._swing_points = [

            deque(
                maxlen=self.SWING_MAX_POINTS
            ),

            deque(
                maxlen=self.SWING_MAX_POINTS
            ),
        ]

        self._swing_active = np.zeros(
            2,
            dtype=bool,
        )

        # Translation from planning frame {P}
        # to world frame {W}, fixed during SSP.

        self._swing_world_offset = np.zeros(
            (2, 3),
            dtype=np.float64,
        )

        self._swing_time = -np.inf

    def _append_swing_point(
        self,
        foot_id,
        point,
    ):

        point = (
            np.asarray(
                point,
                dtype=np.float64,
            )
            .reshape(3)
        )

        if not np.isfinite(
            point
        ).all():

            return

        history = self._swing_points[
            foot_id
        ]

        # Avoid drawing repeated zero-length
        # segments during stationary samples.

        if (
            len(history) == 0
            or np.linalg.norm(
                point - history[-1]
            ) > 1e-8
        ):

            history.append(
                point.copy()
            )

    def update_swing_trajectory(
        self,
        time_s,
        output,
        feet_world,
    ):
        """Record the generated desired swing-foot trajectory.

        Parameters
        ----------
        time_s:
            Executed command time in seconds.

        output:
            WalkOutput returned by WalkController.

        feet_world:
            Measured foot-site positions in World frame,
            shape (2, 3), ordered [left, right].

        Notes
        -----
        WalkOutput.feet_des contains the desired
        foot positions in planning frame {P}.

        At the beginning of SSP, compute a translation
        using the actual and desired stance-foot positions.

        Hold this translation throughout the swing phase
        to preserve the shape of the generated trajectory.

        This method does not use the actual swing-foot
        position as a trajectory sample.
        """

        if (
            not self.swing_enabled
            or output is None
        ):

            return

        t = float(time_s)

        if not np.isfinite(t):

            return

        # ----------------------------------------------
        # Reset detection
        # ----------------------------------------------

        if t < self._swing_time - 1e-9:

            self.reset_swing_trajectory()

        # Ignore duplicate samples.

        if abs(
            t - self._swing_time
        ) <= 1e-9:

            return

        self._swing_time = t

        # ----------------------------------------------
        # Read the executed trajectory reference
        # ----------------------------------------------

        if not bool(
            output.valid[0]
        ):

            self.reset_swing_trajectory()

            return

        feet_plan = (
            output.feet_des[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        contact = (
            output.contact[0]
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )

        feet_world = (
            np.asarray(
                feet_world,
                dtype=np.float64,
            )
            .reshape(2, 3)
        )

        if (
            feet_plan.shape != (2, 3)
            or contact.shape != (2,)
            or not np.isfinite(
                feet_plan
            ).all()
            or not np.isfinite(
                feet_world
            ).all()
        ):

            self.reset_swing_trajectory()

            return

        swing_mask = ~contact

        # The current gait schedule supports
        # DSP or SSP, but no flight phase.

        if np.count_nonzero(
            swing_mask
        ) > 1:

            self.reset_swing_trajectory()

            return

        # ----------------------------------------------
        # Update the trajectory of each foot
        # ----------------------------------------------

        for foot_id in range(2):

            is_swinging = bool(
                swing_mask[foot_id]
            )

            was_swinging = bool(
                self._swing_active[foot_id]
            )

            if is_swinging:

                # --------------------------------------
                # Start of a new swing phase
                # --------------------------------------

                if not was_swinging:

                    stance_id = 1 - foot_id

                    # Clear only this foot's old path.

                    self._swing_points[
                        foot_id
                    ].clear()

                    # Translate from {P} to {W} by
                    # anchoring the planned stance foot
                    # to the measured stance foot.

                    self._swing_world_offset[
                        foot_id
                    ] = (

                        feet_world[stance_id]

                        - feet_plan[stance_id]
                    )

                # --------------------------------------
                # Current desired swing-foot point
                # --------------------------------------

                point_world = (

                    feet_plan[foot_id]

                    + self._swing_world_offset[
                        foot_id
                    ]
                )

                self._append_swing_point(
                    foot_id,
                    point_world,
                )

            elif was_swinging:

                # --------------------------------------
                # Swing -> DSP transition
                # --------------------------------------

                # Append the planned landing endpoint
                # using the same translation as SSP.

                # Only complete the path when both
                # feet are in planned contact.

                if contact.all():

                    point_world = (

                        feet_plan[foot_id]

                        + self._swing_world_offset[
                            foot_id
                        ]
                    )

                    self._append_swing_point(
                        foot_id,
                        point_world,
                    )

                # Keep the completed trajectory visible.
                # It is cleared when this foot begins
                # its next swing phase.

        self._swing_active[:] = swing_mask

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

        a = np.asarray(
            a,
            dtype=float,
        )

        b = np.asarray(
            b,
            dtype=float,
        )

        if not (
            np.isfinite(a).all()
            and np.isfinite(b).all()
        ):

            return False

        if np.linalg.norm(
            b - a
        ) < 1e-8:

            return True

        geom = scene.geoms[
            scene.ngeom
        ]

        kind = (
            mujoco.mjtGeom.mjGEOM_CAPSULE
        )

        mujoco.mjv_initGeom(
            geom,
            kind,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.asarray(
                color,
                dtype=np.float32,
            ),
        )

        mujoco.mjv_connector(
            geom,
            kind,
            width,
            a,
            b,
        )

        geom.category = (
            mujoco.mjtCatBit.mjCAT_DECOR
        )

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

        if (
            scene.maxgeom - scene.ngeom
            < len(polygon)
        ):

            return

        for a, b in zip(
            polygon,
            np.roll(
                polygon,
                -1,
                axis=0,
            ),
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

        geom = scene.geoms[
            scene.ngeom
        ]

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

        geom.category = (
            mujoco.mjtCatBit.mjCAT_DECOR
        )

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
            np.asarray(
                point,
                dtype=float,
            )
            .reshape(3)
            .copy()
        )

        f = (
            np.asarray(
                force,
                dtype=float,
            )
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
                "nominal_force must be "
                "finite and positive"
            )

        if np.linalg.norm(f) < 1e-8:

            return

        self._external_force = (

            p,

            p + self.PUSH_ARROW_LENGTH
            * f / nominal_force,

            key,
        )

    def _draw_external_force(
        self,
        scene,
    ):
        """Append the arrow before histories."""

        if (
            self._external_force is None
            or scene.ngeom >= scene.maxgeom
        ):

            return

        start, end, key = (
            self._external_force
        )

        rgba = np.array(

            [1.0, 0.15, 0.12, 1.0]

            if key == "W"

            else [0.12, 0.45, 1.0, 1.0],

            dtype=np.float32,
        )

        arrow = scene.geoms[
            scene.ngeom
        ]

        kind = (
            mujoco.mjtGeom.mjGEOM_ARROW
        )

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

        arrow.category = (
            mujoco.mjtCatBit.mjCAT_DECOR
        )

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

        if not np.isfinite(
            point
        ).all():

            return

        geom = scene.geoms[
            scene.ngeom
        ]

        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(
                3,
                self.SWING_MARKER_RADIUS,
            ),
            point,
            np.eye(3).ravel(),
            np.asarray(
                self.SWING_TRAJECTORY_COLOR,
                dtype=np.float32,
            ),
        )

        geom.category = (
            mujoco.mjtCatBit.mjCAT_DECOR
        )

        scene.ngeom += 1

    def _draw_swing_trajectory(
        self,
        scene,
    ):
        """Draw the desired swing-foot trajectory in purple."""

        if not self.swing_enabled:

            return

        # Draw the current desired swing-foot
        # position before trajectory histories.

        for foot_id in range(2):

            history = self._swing_points[
                foot_id
            ]

            if (
                self._swing_active[foot_id]
                and len(history)
            ):

                self._draw_swing_marker(
                    scene,
                    history[-1],
                )

        # Give the currently swinging foot
        # priority over completed trajectories.

        foot_order = sorted(
            range(2),
            key=lambda i: not self._swing_active[i],
        )

        for foot_id in foot_order:

            points = list(
                self._swing_points[foot_id]
            )

            if len(points) < 2:

                continue

            # Draw newest segments first.

            for i in range(
                len(points) - 1,
                0,
                -1,
            ):

                if (
                    scene.ngeom
                    >= scene.maxgeom
                ):

                    return

                self._segment(
                    scene,
                    points[i - 1],
                    points[i],
                    self.SWING_TRAJECTORY_COLOR,
                    self.SWING_TRAJECTORY_WIDTH,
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
            and np.isfinite(
                self.zmp
            ).all()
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

        for a, b in reversed(
            self.segments
        ):

            if (
                scene.ngeom
                >= scene.maxgeom
            ):

                break

            self._segment(
                scene,
                a,
                b,
                (0.90, 0.12, 0.18, 0.85),
                0.002,
            )

        for t, z, polygon in reversed(
            self.history
        ):

            if (
                scene.ngeom
                >= scene.maxgeom
            ):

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

        self._draw_external_force(
            scene
        )

        # Draw swing trajectories before potentially
        # long ZMP and support-polygon histories.

        if self.swing_enabled:

            self._draw_swing_trajectory(
                scene
            )

        if self.zmp_enabled:

            self._draw_zmp(
                scene
            )
