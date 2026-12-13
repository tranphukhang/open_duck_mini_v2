"""Static Stage 1 validation: python -m main.test_robot_geometry [--no-viewer]."""
import argparse
import time
import numpy as np
import mujoco as mj
from . import robot_geometry as g


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def home(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('home').id)
    mj.mj_forward(model, data)
    return data


def mesh_vertices_world(model, data, name):
    gid = model.geom(name).id
    mid = int(model.geom_dataid[gid])
    require(model.geom_type[gid] == mj.mjtGeom.mjGEOM_MESH and mid >= 0,
            f'{name} is not a mesh geom')
    start = int(model.mesh_vertadr[mid])
    n = int(model.mesh_vertnum[mid])
    verts = np.asarray(model.mesh_vert[start:start+n], dtype=float)
    R = data.geom_xmat[gid].reshape(3, 3)
    return verts @ R.T + data.geom_xpos[gid]


def floor_z(model, data):
    gid = model.geom('floor').id
    require(model.geom_type[gid] == mj.mjtGeom.mjGEOM_PLANE,
            'Expected flat plane floor')
    require(np.allclose(data.geom_xmat[gid].reshape(3,3)[:,2], [0,0,1], atol=1e-8),
            'Floor normal must be +Z')
    return float(data.geom_xpos[gid,2])


def check_unchanged(old, new):
    # Site IDs may change; no dynamic parameters are allowed to change.
    for name in ('nq','nv','nu','nbody','njnt','ngeom','nmesh'):
        require(getattr(old,name) == getattr(new,name), f'Model size changed: {name}')
    for name in ('body_mass','body_inertia','body_ipos','body_iquat',
                 'body_pos','body_quat','jnt_range','jnt_axis','jnt_pos',
                 'dof_armature','dof_damping','dof_frictionloss',
                 'geom_size','geom_pos','geom_quat','geom_friction',
                 'geom_contype','geom_conaffinity','geom_condim',
                 'mesh_vert','actuator_gear','actuator_forcerange',
                 'actuator_ctrlrange','actuator_gainprm','actuator_biasprm',
                 'actuator_dynprm','actuator_trnid','actuator_forcelimited'):
        require(np.array_equal(getattr(old,name),getattr(new,name)),
                f'Physical parameter changed: {name}')
    require(old.opt.timestep == new.opt.timestep, 'Physics timestep changed')


def validate(model, data):
    baseline = mj.MjModel.from_xml_path(str(g.BASELINE_SCENE_PATH))
    old_data = home(baseline)
    check_unchanged(baseline, model)
    z0 = floor_z(model, data)
    qdiff = data.qpos - old_data.qpos
    baseadr = int(model.jnt_qposadr[model.joint('floating_base').id])
    expect = np.zeros(model.nq)
    expect[baseadr+2] = g.HOME_LIFT
    require(np.allclose(qdiff, expect, atol=1e-10), 'Unexpected home qpos change')
    require(np.allclose(data.qvel, 0), 'Expected static home qvel')
    print('\nStage 1 | V7 static geometry (no mj_step)')
    print(f'Physics dt = {model.opt.timestep:.6f} s; mass = {model.body_mass.sum():.6f} kg')
    print(f'Home lift = {qdiff[baseadr+2]*1000:.4f} mm')
    centers = []
    old_centers = []
    for i, side in enumerate(('L','R')):
        sid = model.site(g.FOOT_SITE_NAMES[i]).id
        p = data.site_xpos[sid].copy()
        R = data.site_xmat[sid].reshape(3,3).copy()
        p_F, R_F = g.contact_frame(p,R,z0)
        centers.append(p)
        old_centers.append(data.site_xpos[model.site(g.OLD_SITE_NAMES[i]).id].copy())
        require(model.site_bodyid[sid] == model.body(g.ANKLE_BODY_NAMES[i]).id,
                f'{side}: wrong parent body')
        require(np.allclose(model.site_pos[sid],g.SITE_POS_LOCAL[i],atol=1e-10),
                f'{side}: wrong local position')
        require(np.allclose(R,np.eye(3),atol=2e-5), f'{side}: E axes not aligned at home')
        for alias in (side+'6',side+'6_IK'):
            aid = model.site(alias).id
            require(np.allclose(data.site_xpos[aid],p,atol=1e-10) and
                    np.allclose(data.site_xmat[aid],R.ravel(),atol=1e-10),
                    f'{alias}: inconsistent with {g.FOOT_SITE_NAMES[i]}')
        require(np.allclose(R_F.T @ R_F,np.eye(3),atol=1e-10) and
                np.linalg.det(R_F)>0.999999, f'{side}: invalid F frame')
        verts = mesh_vertices_world(model,data,g.FOOT_GEOM_NAMES[i])
        zmin = float(verts[:,2].min())
        old_zmin = mesh_vertices_world(baseline,old_data,g.FOOT_GEOM_NAMES[i])[:,2].min()
        require(zmin >= z0-1e-5, f'{side}: mesh penetrates floor by {(z0-zmin)*1000:.4f} mm')
        require(abs(p[2]-zmin) < 1e-4, f'{side}: E height differs from mesh bottom')
        rect = g.points_world(g.rectangle_local(),p_F,R_F)
        line = g.points_world(g.line_points_local(i),p_F,R_F)
        require(np.allclose(rect[:,2],z0) and np.allclose(line[:,2],z0),
                f'{side}: contact patch not on floor')
        require(abs(np.linalg.norm(line[1]-line[0])-0.072)<1e-10, 'Wrong line length')
        print(f'\n{side} foot')
        print('  E local [mm]:', np.round(model.site_pos[sid]*1000,4))
        print('  E world [mm]:', np.round(p*1000,4))
        print('  F world [mm]:', np.round(p_F*1000,4))
        print(f'  Mesh min z, V6 -> V7 [mm]: {old_zmin*1000:.4f} -> {zmin*1000:.4f}')
        print(f'  E rotation max error: {np.max(np.abs(R-np.eye(3))):.3e}')
        # Wrench translation must conserve moment about the world origin.
        w = np.array([1.,2.,7.,.01,.02,.03])
        w_E = g.wrench_F_to_E_world(w,p_F,R_F,p)
        require(np.allclose(w_E[3:]+np.cross(p,w_E[:3]),
                            R_F@w[3:]+np.cross(p_F,R_F@w[:3]),atol=1e-12),
                f'{side}: wrench origin shift failed')
    width = abs(centers[0][1]-centers[1][1])
    old_width = abs(old_centers[0][1]-old_centers[1][1])
    print(f'\nHome width, old -> new [mm]: {old_width*1000:.3f} -> {width*1000:.3f}')
    require(abs(width-g.HOME_STEP_WIDTH)<1e-4, 'Home step width differs from Work baseline')
    print('\nNear-bottom mesh width (vertices within 0.1 mm of lowest point)')
    print('Hip roll magnitude [deg] | L width [mm] | R width [mm]')
    scratch = mj.MjData(model)
    for deg in (0,5,10,15):
        scratch.qpos[:] = data.qpos
        for side, sign in (('L',-1),('R',1)):
            adr = model.jnt_qposadr[model.joint(side+'_hip_roll').id]
            scratch.qpos[adr] = np.deg2rad(sign*deg)
        mj.mj_forward(model,scratch)
        widths=[]
        for i, name in enumerate(g.FOOT_GEOM_NAMES):
            verts=mesh_vertices_world(model,scratch,name)
            near=verts[verts[:,2] <= verts[:,2].min()+.0001]
            sid=model.site(g.FOOT_SITE_NAMES[i]).id
            _,RF=g.contact_frame(scratch.site_xpos[sid],scratch.site_xmat[sid],z0)
            widths.append(np.ptp(near@RF[:,1])*1000)
        print(f'{deg:>24} | {widths[0]:>12.4f} | {widths[1]:>12.4f}')
    print('\n[PASS] Stage 1 geometry checks. No dynamic contact or walking tested.')


def show(model,data):
    import mujoco.viewer
    # Decorations are not collision geoms. The robot is frozen at home.
    def sphere(scn,p,r,c):
        require(scn.ngeom < scn.maxgeom,'Viewer decoration capacity exceeded')
        geom=scn.geoms[scn.ngeom]
        mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,r),
                        np.asarray(p),np.eye(3).ravel(),np.asarray(c,dtype=np.float32))
        geom.category=mj.mjtCatBit.mjCAT_DECOR
        scn.ngeom+=1
    def segment(scn,a,b,r,c):
        if np.linalg.norm(np.asarray(b)-np.asarray(a))<1e-9:
            return
        require(scn.ngeom < scn.maxgeom,'Viewer decoration capacity exceeded')
        geom=scn.geoms[scn.ngeom]
        mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),
                        np.eye(3).ravel(),np.asarray(c,dtype=np.float32))
        mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,r,np.asarray(a),np.asarray(b))
        geom.category=mj.mjtCatBit.mjCAT_DECOR
        scn.ngeom+=1
    def axes(scn,p,R,length):
        for i,c in enumerate(([1,.1,.1,1],[.1,.9,.1,1],[.1,.35,1,1])):
            segment(scn,p,p+length*R[:,i],.00065,c)
    print('\nViewer: yellow=old site, green=new E, white=F, cyan=rectangle, orange=line.')
    print('RGB axes: X/Y/Z; ground decorations lifted 1.5 mm visually only.')
    z0=floor_z(model,data)
    with mujoco.viewer.launch_passive(model,data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0,0,.06]
            viewer.cam.distance = .52
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -65
            # Hide built-in sites to avoid duplicate markers; overlay remains visible.
            viewer.opt.sitegroup[:] = 0
        while viewer.is_running():
            with viewer.lock():
                scn=viewer.user_scn
                scn.ngeom=0
                for i in range(2):
                    sid=model.site(g.FOOT_SITE_NAMES[i]).id
                    p=data.site_xpos[sid].copy()
                    R=data.site_xmat[sid].reshape(3,3).copy()
                    old=data.site_xpos[model.site(g.OLD_SITE_NAMES[i]).id].copy()
                    F,RF=g.contact_frame(p,R,z0)
                    lift=np.array([0,0,.0015])
                    rect=g.points_world(g.rectangle_local(),F,RF)+lift
                    line=g.points_world(g.line_points_local(i),F,RF)+lift
                    for a,b in zip(rect,np.roll(rect,-1,axis=0)):
                        segment(scn,a,b,.0007,[.1,.85,1,1])
                    segment(scn,line[0],line[1],.001,[1,.45,.05,1])
                    for v in line:
                        sphere(scn,v,.0018,[1,.45,.05,1])
                    sphere(scn,old,.0023,[1,.85,.05,1])
                    sphere(scn,p+np.array([0,0,.004]),.0024,[.1,.95,.15,1])
                    sphere(scn,F+lift,.0011,[1,1,1,1])
                    segment(scn,old,p,.0006,[1,.85,.05,.8])
                    axes(scn,p+np.array([0,0,.004]),R,.022)
                    # E and F coincide nearly at home; draw F axes shorter.
                    axes(scn,F+lift,RF,.013)
            viewer.sync()
            time.sleep(.033)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-viewer',action='store_true',help='Run checks without GUI')
    args=parser.parse_args()
    model=mj.MjModel.from_xml_path(str(g.SCENE_PATH))
    data=home(model)
    validate(model,data)
    if not args.no_viewer:
        show(model,data)


if __name__=='__main__':
    main()
