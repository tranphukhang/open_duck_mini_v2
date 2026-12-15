"""Optional read-only MuJoCo visualization for Stage 7.
The viewer owns a separate model/data. It cannot perturb the simulated robot.
No control, physics integration, or measurement code is run by the viewer.
"""
from time import perf_counter, sleep
import numpy as np
from .robot_geometry import SCENE_PATH


class StandingViewer:
    def __init__(self, source_model, source_data, base_id, *, speed=.5, hold=1.5):
        import mujoco as mj
        import mujoco.viewer as mv
        self.mj, self.mv = mj, mv
        self.source_model, self.source_data = source_model, source_data
        self.model = mj.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mj.MjData(self.model)
        self.base_id = base_id
        self.speed, self.hold = float(speed), float(hold)
        self.handle = None
        self.last_frame = -np.inf
        if (self.model.nq,self.model.nv,self.model.nu,self.model.nbody) != (source_model.nq,source_model.nv,source_model.nu,source_model.nbody):
            raise ValueError('Viewer model must match simulation model')

    def _copy_pose(self):
        d, src = self.data, self.source_data
        d.qpos[:] = src.qpos
        d.qvel[:] = src.qvel
        d.time = src.time
        # No actuator controls or applied forces are transferred to the simulation.
        self.mj.mj_forward(self.model, d)

    def __enter__(self):
        self._copy_pose()
        self.handle = self.mv.launch_passive(self.model, self.data,
                                            show_left_ui=False, show_right_ui=False)
        try:
            with self.handle.lock():
                self.handle.cam.lookat[:] = [0.,0.,.15]
                self.handle.cam.distance = .65
                self.handle.cam.azimuth = 0.
                self.handle.cam.elevation = -12.
                self.handle.opt.sitegroup[:] = 0
            self.handle.sync()
            print('GUI: green=measured CoM; cyan=CoM reference; orange=desired Fz; blue=measured Fz.')
            print(f'GUI: speed={self.speed:g}x (maximum); close window to stop and save partial results.')
            self._wait(.6)
            self.wall_start = perf_counter()
            self.sim_start = float(self.source_data.time)
            return self
        except BaseException:
            self.handle.close()
            raise

    @property
    def running(self):
        return self.handle is not None and self.handle.is_running()

    def _wait(self, seconds):
        end = perf_counter()+max(0.,seconds)
        while self.running and perf_counter()<end:
            sleep(min(.02,max(0.,end-perf_counter())))

    def _sphere(self, scn, pos, radius, color):
        if scn.ngeom>=scn.maxgeom: return
        g=scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g,self.mj.mjtGeom.mjGEOM_SPHERE,np.full(3,radius),np.asarray(pos,dtype=float),np.eye(3).ravel(),np.asarray(color,dtype=np.float32))
        g.category=self.mj.mjtCatBit.mjCAT_DECOR
        scn.ngeom+=1

    def _segment(self,scn,a,b,radius,color):
        if scn.ngeom>=scn.maxgeom or np.linalg.norm(np.asarray(b)-np.asarray(a))<1e-8: return
        g=scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g,self.mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.asarray(color,dtype=np.float32))
        self.mj.mjv_connector(g,self.mj.mjtGeom.mjGEOM_CAPSULE,radius,np.asarray(a,dtype=float),np.asarray(b,dtype=float))
        g.category=self.mj.mjtCatBit.mjCAT_DECOR
        scn.ngeom+=1

    def frame(self, state, command, desired_fz, measured_fz, *, force=False):
        if not self.running: return False
        now=float(self.source_data.time)
        if force or now-self.last_frame>=1/30-1e-9:
            with self.handle.lock():
                self._copy_pose()
                scn=self.handle.user_scn
                scn.ngeom=0
                self._sphere(scn,state.com_pos,.005,[.1,.95,.2,1.])
                self._sphere(scn,command.com_target,.004,[.1,.9,1.,1.])
                self._segment(scn,state.com_pos,command.com_target,.0008,[.1,.9,1.,.6])
                for i in range(2):
                    p=state.contact_pos[i].copy()
                    # Offset arrows along X for visual separation only. Scale 5 mm/N.
                    for offset,fz,color in ((-.006,desired_fz[i],[1.,.45,.05,1.]),(.006,measured_fz[i],[.15,.45,1.,1.])):
                        a=p+np.array([offset,0.,.002]); b=a+np.array([0.,0.,.005*max(0.,float(fz))])
                        self._segment(scn,a,b,.0015,color)
                        self._sphere(scn,b,.002,color)
                    self._sphere(scn,state.feet_pos[i],.003,[.15,.95,.2,1.] if state.contact[i] else [1.,.15,.15,1.])
                    if not command.contact[i]:
                        self._sphere(scn,command.swing_target[i],.003,[.85,.2,1.,1.])
            self.handle.sync()
            self.last_frame=now
        # Pace only wall clock; no change to simulation time or controller rate.
        self._wait(self.wall_start+(now-self.sim_start)/self.speed-perf_counter())
        return self.running

    def __exit__(self,exc_type,exc,tb):
        if self.handle is not None:
            try:
                if self.running and exc_type is None:
                    self._wait(self.hold)
            finally:
                self.handle.close()
        return False
