from __future__ import annotations

import mujoco
import numpy as np
import torch

from mjlab.viewer import NativeMujocoViewer
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..model_based.walk_plotter import WalkPlotter

from ..model_based.walk_visualizer import (
    WalkVisualizer as ModelBasedVisualizer,
)

from .robot_cfg import (
    ROBOT_NAME,
    FOOT_GEOM_NAMES,
    FOOT_SITE_NAMES,
    COM_POS_SENSOR_NAME,
)


# ============================================================
# 1. VISUALIZATION CONFIGURATION
# ============================================================

CONTACT_SENSOR_NAME = "feet_wrench"

COM_RADIUS = 0.009

COM_COLOR = (
    0.15,
    0.95,
    0.15,
    1.0,
)

EXTERNAL_FORCE_REF = 2.0  # N


# ============================================================
# 2. CONTACT WRENCH SENSOR
# ============================================================

def get_contact_wrench_cfg() -> ContactSensorCfg:
    """Contact sensor used only for walking visualization."""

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
# 3. UTILITY FUNCTIONS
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


# ============================================================
# 4. READ WALKING DIAGNOSTICS FROM GPU
# ============================================================

class WalkingDiagnostics:
    """Read measured contact wrench, CoM and ZMP from MJLab."""

    def __init__(self, env) -> None:

        if env.num_envs != 1:

            raise ValueError(
                "Walking visualization requires one environment."
            )

        self.env = env

        self.sensor = env.scene[CONTACT_SENSOR_NAME]

        self.com_sensor = env.scene[
            f"{ROBOT_NAME}/{COM_POS_SENSOR_NAME}"
        ]

        model = env.sim.mj_model

        # ----------------------------------------------------
        # 4.1. CONTACT SENSOR INDICES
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
                    f"Cannot resolve foot sensor: "
                    f"{geom_name}"
                )

            self.foot_ids.append(matches[0])

        # ----------------------------------------------------
        # 4.2. FOOT SITE INDICES
        # ----------------------------------------------------

        self.site_ids = [
            int(
                model.site(
                    f"{ROBOT_NAME}/{name}"
                ).id
            )
            for name in FOOT_SITE_NAMES
        ]

        # ----------------------------------------------------
        # 4.3. FLOOR GEOMETRY
        # ----------------------------------------------------

        self.floor_geom_id = int(
            model.geom("terrain").id
        )

    # ========================================================
    # 5. READ CENTER OF MASS
    # ========================================================

    def read_com(self) -> np.ndarray:

        return to_numpy(
            self.com_sensor.data[0]
        )

    # ========================================================
    # 6. READ CONTACT SUPPORT AND ZMP
    # ========================================================

    def read_contact_support(self) -> dict:

        wrench = self.sensor.data

        order = self.foot_ids

        # ----------------------------------------------------
        # 6.1. MEASURED CONTACT WRENCH
        # ----------------------------------------------------

        found = to_numpy(
            wrench.found[0, order]
        ) > 0

        # The netforce sensor measures the wrench exerted
        # by the primary geom on the secondary object.
        #
        # Negate it to obtain ground reaction wrench.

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
        # 6.2. MEASURED FOOT POSITIONS AND ORIENTATIONS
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
        # 6.3. VALID CONTACT WRENCH
        # ----------------------------------------------------

        finite = (
            np.isfinite(force_w).all(axis=-1)
            & np.isfinite(torque_w).all(axis=-1)
            & np.isfinite(wrench_pos_w).all(axis=-1)
        )

        if np.any(found & ~finite):

            raise FloatingPointError(
                "Non-finite contact wrench."
            )

        loaded = found & finite

        force_w[~loaded] = 0.0

        torque_w[~loaded] = 0.0

        wrench_pos_w[~loaded] = (
            foot_sites_w[~loaded]
        )

        # ----------------------------------------------------
        # 6.4. SHIFT MOMENTS TO FOOT SITE ORIGINS
        # ----------------------------------------------------

        moment_site_w = (
            torque_w
            + np.cross(
                wrench_pos_w - foot_sites_w,
                force_w,
            )
        )

        # ----------------------------------------------------
        # 6.5. COMPUTE SUPPORT POLYGON AND ZMP
        # ----------------------------------------------------

        # Reuse the exact geometric convention of
        # capture_point/model_based/walk_plotter.py.
        #
        # SSP: one rectangular footprint.
        # DSP: convex hull of both rectangular footprints.
        #
        # Includes the existing 3 mm outer-edge padding.

        (
            active,
            padded_polygon,
            vertex_count,
            zmp_w,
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

        return {
            "found": found,
            "active": active,
            "force_w": force_w,
            "moment_site_w": moment_site_w,
            "polygon": polygon,
            "zmp_w": zmp_w,
            "zmp_margin": zmp_margin,
            "floor_z": floor_z,
        }


# ============================================================
# 7. WALKING OVERLAY
# ============================================================

class WalkingOverlay(ModelBasedVisualizer):
    """Extend the existing Model-Based visualization."""

    def __init__(self) -> None:

        super().__init__(
            zmp_enabled=True,
        )

        self.com_w = np.full(
            3,
            np.nan,
        )

    # --------------------------------------------------------
    # 7.1. UPDATE CENTER OF MASS
    # --------------------------------------------------------

    def update_com(
        self,
        com_w,
    ) -> None:

        self.com_w = np.asarray(
            com_w,
            dtype=np.float64,
        ).reshape(3).copy()

    # --------------------------------------------------------
    # 7.2. DRAW CENTER OF MASS
    # --------------------------------------------------------

    def draw_com(
        self,
        scene,
    ) -> None:

        if scene.ngeom >= scene.maxgeom:

            return

        if not np.isfinite(self.com_w).all():

            return

        geom = scene.geoms[scene.ngeom]

        mujoco.mjv_initGeom(
            geom,

            mujoco.mjtGeom.mjGEOM_SPHERE,

            np.full(
                3,
                COM_RADIUS,
            ),

            self.com_w,

            np.eye(3).ravel(),

            np.asarray(
                COM_COLOR,
                dtype=np.float32,
            ),
        )

        geom.category = (
            mujoco.mjtCatBit.mjCAT_DECOR
        )

        scene.ngeom += 1

    # --------------------------------------------------------
    # 7.3. DRAW PROGRAMMATIC EXTERNAL FORCES
    # --------------------------------------------------------

    def draw_external_forces(
        self,
        scene,
        body_com_w,
        external_wrench_w,
    ) -> None:

        for body_id in range(
            1,
            len(external_wrench_w),
        ):

            force_w = external_wrench_w[
                body_id, :3
            ]

            if not np.isfinite(force_w).all():

                continue

            if np.linalg.norm(force_w) < 1e-6:

                continue

            point_w = body_com_w[body_id]

            self.update_external_force(
                point=point_w,
                force=force_w,
                nominal_force=EXTERNAL_FORCE_REF,
            )

            self._draw_external_force(
                scene
            )

        # Do not retain an outdated external force.

        self.update_external_force()

    # --------------------------------------------------------
    # 7.4. DRAW ALL WALKING DIAGNOSTICS
    # --------------------------------------------------------

    def draw_overlays(
        self,
        scene,
        body_com_w,
        external_wrench_w,
    ) -> None:

        # MJLab already clears user_scn before calling
        # the rendering hook.
        #
        # Do not reset scene.ngeom here, otherwise existing
        # MJLab visualizations would be removed.

        self.draw_external_forces(
            scene,
            body_com_w,
            external_wrench_w,
        )

        self.draw_com(
            scene
        )

        if self.zmp_enabled:

            self._draw_zmp(
                scene
            )


# ============================================================
# 8. MJLAB WALK VISUALIZER
# ============================================================

class WalkVisualizer(NativeMujocoViewer):
    """Native MJLab viewer with walking diagnostics."""

    def __init__(
        self,
        env,
        policy,
        force_scale: float = 1.0,
    ) -> None:

        super().__init__(
            env,
            policy,
        )

        self.force_scale = force_scale

        self.diagnostics = WalkingDiagnostics(
            env.unwrapped
        )

        self.overlay = WalkingOverlay()

        self._reported_contact = False

        self._reported_zmp = False

        self.auto_reset_count = 0

        self.manual_reset_count = 0

    # ========================================================
    # 9. VIEWER SETUP
    # ========================================================

    def setup(self) -> None:

        super().setup()

        assert self.viewer is not None

        assert self.mjm is not None

        with self.viewer.lock():

            flags = self.viewer.opt.flags

            # Transparent robot.

            flags[
                mujoco.mjtVisFlag.mjVIS_TRANSPARENT
            ] = 1

            # Contact points.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
            ] = 1

            # Contact force arrows.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
            ] = 1

            # Show resultant contact forces.

            flags[
                mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT
            ] = 0

            # Native perturbation visualization.

            flags[
                mujoco.mjtVisFlag.mjVIS_PERTFORCE
            ] = 1

            # Contact force visualization scale.

            self.mjm.vis.map.force *= (
                self.force_scale
            )

        # Read the initial robot state.

        self.update_walking_diagnostics()

        self.viewer.sync(
            state_only=False,
        )

        print("\n===== WALK VISUALIZER =====")

        print("[INFO] Robot transparency: ON")
        print("[INFO] Contact points: ON")
        print("[INFO] Contact forces: ON")
        print("[INFO] Center of mass: ON")
        print("[INFO] ZMP: ON")
        print("[INFO] ZMP trajectory: ON")
        print("[INFO] Support polygon: ON")
        print("[INFO] External force arrows: ON")

        print(
            f"[INFO] Force visualization scale: "
            f"{self.force_scale}"
        )

        print("===========================\n")

    # ========================================================
    # 10. UPDATE WALKING DIAGNOSTICS
    # ========================================================

    @torch.no_grad()
    def update_walking_diagnostics(self) -> None:

        env = self.env.unwrapped

        # Use episode time to identify the current
        # walking sequence independently of wall time.

        episode_step = int(
            env.episode_length_buf[0].item()
        )

        time_s = (
            episode_step * env.step_dt
        )

        contact = (
            self.diagnostics.read_contact_support()
        )

        self.overlay.update_zmp(
            time_s=time_s,

            active=contact["active"],

            polygon=contact["polygon"],

            zmp=contact["zmp_w"],

            floor_z=contact["floor_z"],
        )

        self.overlay.update_com(
            self.diagnostics.read_com()
        )

        # Print the first detected contact wrench to help
        # verify the sensor order and GRF sign convention.

        if (
            not self._reported_contact
            and np.any(contact["found"])
        ):

            print(
                "[VIS] First measured normal GRF "
                "(L, R) [N]:",
                contact["force_w"][:, 2].tolist(),
            )

            self._reported_contact = True

        # Print the first valid measured ZMP.

        if (
            not self._reported_zmp
            and np.isfinite(contact["zmp_w"]).all()
        ):

            print(
                "[VIS] First valid ZMP [m]:",
                contact["zmp_w"].tolist(),
            )

            print(
                "[VIS] Support vertices:",
                len(contact["polygon"]),
            )

            print(
                "[VIS] ZMP support margin [mm]:",
                1000.0 * contact["zmp_margin"],
            )

            self._reported_zmp = True

    # ========================================================
    # 11. EXECUTE CONTROL STEP
    # ========================================================

    def _execute_step(self) -> bool:

        success = super()._execute_step()

        if not success:

            return False

        env = self.env.unwrapped

        # The parent environment automatically resets
        # when a failure or timeout occurs.

        if env.episode_length_buf[0].item() == 0:

            self.auto_reset_count += 1

            # Never connect ZMP trajectories across episodes.

            self.overlay = WalkingOverlay()

        # Read measured states AFTER physics.
        #
        # No additional mj_step() or controller update.

        self.update_walking_diagnostics()

        return True

    # ========================================================
    # 12. RENDER OVERLAYS
    # ========================================================

    def _render_other_env_geoms(
        self,
        viewer,
        sim,
        sim_data,
    ) -> None:

        # Preserve the original MJLab rendering.

        super()._render_other_env_geoms(
            viewer,
            sim,
            sim_data,
        )

        if not viewer.is_running():

            return

        if self.mjd is None:

            return

        scene = viewer.user_scn

        if scene is None:

            return

        # Read externally applied Cartesian wrench
        # directly from the GPU simulation.
        #
        # xfrc_applied contains:
        # [Fx, Fy, Fz, Mx, My, Mz].

        external_wrench_w = to_numpy(
            sim_data.xfrc_applied[self.env_idx]
        )

        # CPU viewer has already synchronized its
        # kinematics with the current GPU state.

        body_com_w = self.mjd.xipos.copy()

        with viewer.lock():

            self.overlay.draw_overlays(
                scene,
                body_com_w,
                external_wrench_w,
            )

    # ========================================================
    # 13. MANUAL RESET
    # ========================================================

    def reset_environment(self) -> None:

        super().reset_environment()

        self.manual_reset_count += 1

        # Clear previous ZMP and support polygon history.

        self.overlay = WalkingOverlay()

        self.update_walking_diagnostics()