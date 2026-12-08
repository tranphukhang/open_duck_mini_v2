from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.viewer import NativeMujocoViewer
from mjlab.sensor import ContactMatch, ContactSensorCfg
from ..model_based.walk_plotter import WalkPlotter
from ..model_based.walk_visualizer import WalkVisualizer as ModelBasedVisualizer
from .robot_cfg import ROBOT_NAME, FOOT_GEOM_NAMES, FOOT_SITE_NAMES, COM_POS_SENSOR_NAME

CONTACT_SENSOR_NAME = "feet_wrench"
COM_RADIUS = 0.009
COM_COLOR = (0.15, 0.95, 0.15, 1.0)
EXTERNAL_FORCE_REF = 2.0


def get_contact_wrench_cfg():
    return ContactSensorCfg(
        name=CONTACT_SENSOR_NAME,
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity=ROBOT_NAME),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "torque", "pos"), reduce="netforce", num_slots=1,
    )


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


class WalkingDiagnostics:
    def __init__(self, env):
        if env.num_envs != 1:
            raise ValueError("Walking visualization requires one environment.")
        self.env = env
        self.sensor = env.scene[CONTACT_SENSOR_NAME]
        self.com_sensor = env.scene[f"{ROBOT_NAME}/{COM_POS_SENSOR_NAME}"]
        model = env.sim.mj_model
        self.foot_ids = []
        for geom_name in FOOT_GEOM_NAMES:
            matches = [i for i, name in enumerate(self.sensor.primary_names)
                       if name == geom_name or name.endswith("/" + geom_name)]
            if len(matches) != 1:
                raise RuntimeError(f"Cannot resolve foot sensor: {geom_name}")
            self.foot_ids.append(matches[0])
        self.site_ids = [int(model.site(f"{ROBOT_NAME}/{name}").id) for name in FOOT_SITE_NAMES]

    def read_com(self):
        return to_numpy(self.com_sensor.data[0])

    def read_contact_support(self):
        wrench = self.sensor.data
        order = self.foot_ids
        found = to_numpy(wrench.found[0, order]) > 0
        # Primary foot-on-ground wrench -> ground-on-foot wrench in World.
        force = -to_numpy(wrench.force[0, order, :]).astype(np.float64)
        torque = -to_numpy(wrench.torque[0, order, :]).astype(np.float64)
        pos = to_numpy(wrench.pos[0, order, :]).astype(np.float64)
        data = self.env.sim.data
        sites = to_numpy(data.site_xpos[0, self.site_ids, :]).astype(np.float64)
        rotations = to_numpy(data.site_xmat[0, self.site_ids]).reshape(2, 3, 3)
        # Nominal support plane for ZMP visualization, not local hfield height.
        # Read it dynamically because mixed terrain may change on reset.
        floor_z = float(self.env.scene.env_origins[0, 2].item())
        finite = (np.isfinite(force).all(axis=-1) & np.isfinite(torque).all(axis=-1)
                  & np.isfinite(pos).all(axis=-1))
        if np.any(found & ~finite):
            raise FloatingPointError("Non-finite contact wrench.")
        inactive = ~(found & finite)
        force[inactive] = 0.0
        torque[inactive] = 0.0
        pos[inactive] = sites[inactive]
        moment = torque + np.cross(pos - sites, force)
        active, padded, count, zmp, margin = WalkPlotter._support_diagnostics(
            foot_forces=force, foot_moments=moment, foot_sites=sites,
            foot_rotations=rotations, floor_z=floor_z,
        )
        return dict(found=found, active=active, force_w=force, moment_site_w=moment,
                    polygon=padded[:count].copy(), zmp_w=zmp, zmp_margin=margin, floor_z=floor_z)


class WalkingOverlay(ModelBasedVisualizer):
    def __init__(self):
        super().__init__(zmp_enabled=True)
        self.com_w = np.full(3, np.nan)

    def update_com(self, com):
        self.com_w = np.asarray(com, dtype=np.float64).reshape(3).copy()

    def draw_overlays(self, scene, body_com, wrench):
        # MJLab already clears user_scn. Append only.
        for body_id in range(1, len(wrench)):
            force = wrench[body_id, :3]
            if np.isfinite(force).all() and np.linalg.norm(force) >= 1e-6:
                self.update_external_force(body_com[body_id], force, nominal_force=EXTERNAL_FORCE_REF)
                self._draw_external_force(scene)
        self.update_external_force()
        if scene.ngeom < scene.maxgeom and np.isfinite(self.com_w).all():
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                               np.full(3, COM_RADIUS), self.com_w, np.eye(3).ravel(),
                               np.asarray(COM_COLOR, dtype=np.float32))
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
        if self.zmp_enabled:
            self._draw_zmp(scene)


class WalkVisualizer(NativeMujocoViewer):
    def __init__(self, env, policy, force_scale=1.0):
        super().__init__(env, policy)
        self.force_scale = force_scale
        self.diagnostics = WalkingDiagnostics(env.unwrapped)
        self.overlay = WalkingOverlay()
        self.auto_reset_count = self.manual_reset_count = 0
        self._reported_zmp = False

    def setup(self):
        super().setup()
        with self.viewer.lock():
            flags = self.viewer.opt.flags
            for flag in (mujoco.mjtVisFlag.mjVIS_TRANSPARENT,
                         mujoco.mjtVisFlag.mjVIS_CONTACTPOINT,
                         mujoco.mjtVisFlag.mjVIS_CONTACTFORCE,
                         mujoco.mjtVisFlag.mjVIS_PERTFORCE):
                flags[flag] = 1
            flags[mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT] = 0
            self.mjm.vis.map.force *= self.force_scale
        self.update_walking_diagnostics()
        self.viewer.sync(state_only=False)
        print("Walking overlay ON: CoM, ZMP, support polygon, contact and external forces.")

    @torch.no_grad()
    def update_walking_diagnostics(self):
        env = self.env.unwrapped
        time_s = int(env.episode_length_buf[0].item()) * env.step_dt
        c = self.diagnostics.read_contact_support()
        self.overlay.update_zmp(time_s, c["active"], c["polygon"], c["zmp_w"], c["floor_z"])
        self.overlay.update_com(self.diagnostics.read_com())
        if not self._reported_zmp and np.isfinite(c["zmp_w"]).all():
            print(f"[VIS] First ZMP: {c['zmp_w'].tolist()} | GRF z: {c['force_w'][:, 2].tolist()}")
            self._reported_zmp = True

    def _execute_step(self):
        if not super()._execute_step():
            return False
        if self.env.unwrapped.episode_length_buf[0].item() == 0:
            self.auto_reset_count += 1
            self.overlay = WalkingOverlay()
        self.update_walking_diagnostics()
        return True

    def _render_other_env_geoms(self, viewer, sim, sim_data):
        super()._render_other_env_geoms(viewer, sim, sim_data)
        if not viewer.is_running() or self.mjd is None or viewer.user_scn is None:
            return
        wrench = to_numpy(sim_data.xfrc_applied[self.env_idx])
        with viewer.lock():
            self.overlay.draw_overlays(viewer.user_scn, self.mjd.xipos.copy(), wrench)

    def reset_environment(self):
        super().reset_environment()
        self.manual_reset_count += 1
        self.overlay = WalkingOverlay()
        self.update_walking_diagnostics()
