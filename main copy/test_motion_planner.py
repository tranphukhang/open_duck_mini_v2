"""Stage 4 planning tests; no simulation integration or actuator commands.
Default reads V7 home from MuJoCo. --synthetic uses Work's rounded home values.
--plot saves reference plots (matplotlib); --hz and --ssp-ms select plot case.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from .config import PlanningConfig
from .robot_geometry import SCENE_PATH, FOOT_SITE_NAMES, LINE_LATERAL_OFFSET
from .velocity_preview import VelocityPreview
from .motion_planner import MotionPlanner


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def home(synthetic):
    if synthetic:
        return np.array([-.0123688009,.0000197802616,.180345765]), np.array([[-.003895,.0651887,.000023],[-.003895,-.0651887,.0000001]])
    import mujoco as mj
    m=mj.MjModel.from_xml_path(str(SCENE_PATH)); d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id); mj.mj_forward(m,d)
    return d.subtree_com[m.body('base_link').id].copy(),d.site_xpos[[m.site(n).id for n in FOOT_SITE_NAMES]].copy()


def run_case(c,p0,f0,vx,seconds=6.):
    profile=VelocityPreview.from_target(vx,c.ramp_duration)
    m=MotionPlanner(c); m.reset(p0,f0,profile); N=c.horizon_ticks; M=c.preview_ticks
    # Dense independent QP normal equation: compare first optimal jerk.
    rng=np.random.default_rng(31); x=rng.normal(size=(2,3))*.03
    zr=rng.normal(size=(N,2))*.03; vr=rng.normal(size=(N,2))*.03
    L=m.lipm
    rhs=c.q_zmp*L.Zu.T@(zr-L.Zx@x.T)+c.q_vel*L.Vu.T@(vr-L.Vx@x.T)
    U=np.linalg.solve(L.H,rhs); _,u=L.step(x,zr,vr)
    err=np.max(np.abs(U[0]-u)); require(err<1e-7,'First-jerk normal equation mismatch')
    xc,uc=L.control_step(x,zr,vr); r=c.lipm_substeps
    require(np.allclose(uc,U[:r],atol=1e-7,rtol=1e-9),'Control block jerk mismatch')
    y2=x.copy()
    for u2 in U[:r]: y2=y2@L.A.T+u2[:,None]*L.B
    require(np.allclose(xc,y2,atol=1e-10),'Control block state mismatch')
    # Check full predicted state from Gamma independently.
    expected=np.einsum('kij,aj->kai',L.Phi,x)+np.einsum('kij,ja->kai',L.Gamma,U)
    y=x.copy()
    for k in range(N):
        y=y@L.A.T+U[k,:,None]*L.B
        require(np.allclose(y,expected[k],atol=1e-10,rtol=1e-10),'Prediction matrix mismatch')
    previous=None; times=[]; hist=[]; mixed=0; preview_error=0.; step_error=0.; dsp=0; max_zmp_error=0.
    for k in range(round(seconds/c.dt)+1):
        state=m.state.copy(); current=m.current.landing.copy(); start=perf_counter()
        o=m.preview(profile); times.append((perf_counter()-start)*1000)
        require(m.tick==k and np.array_equal(m.state,state) and np.array_equal(m.current.landing,current),'Preview changed committed state')
        require(o.com_pos.shape==(M+1,3) and o.contact.shape==(M+1,2),'Bad preview dimensions')
        require(np.allclose(o.time,k*c.dt+np.arange(M+1)*c.dt,atol=1e-10),'Bad preview timestamps')
        require(np.isfinite(np.r_[o.com_pos.ravel(),o.com_vel.ravel(),o.com_acc.ravel(),o.feet_pos.ravel(),o.jerk.ravel()]).all(),'Nonfinite outputs')
        phase=m.scheduler.at(k); st=phase.stance; sw=phase.swing
        require(o.contact[0,st] and o.contact[0,sw]==phase.dsp,'Incorrect contact phase')
        dsp+=phase.dsp
        require(np.allclose(o.feet_pos[0,st],m.current.feet_start[st]),'Stance anchor moved')
        if phase.dsp: require(np.allclose(o.feet_pos[0],m.current.feet_start),'Feet moved during DSP')
        else: require(np.allclose(o.zmp_ref[0],m.current.feet_start[st,:2]+[0,LINE_LATERAL_OFFSET[st]]),'ZMP not on nominal contact line')
        if phase.local_tick==0:
            expect=float(profile.integrate(k*c.dt,(k+c.step_ticks)*c.dt))
            step_error=max(step_error,abs(m.current.landing[0]-m.current.feet_start[st,0]-expect))
            require(abs(abs(m.current.landing[1]-m.current.feet_start[st,1])-c.step_width)<1e-12,'Invalid step width')
        if previous is not None:
            preview_error=max(preview_error,float(np.max(np.abs(previous.com_pos[1:]-o.com_pos[:-1]))))
            require(np.allclose(previous.feet_pos[1:],o.feet_pos[:-1],atol=1e-12),'Foot preview mismatch after commit')
            require(np.array_equal(previous.contact[1:],o.contact[:-1]),'Contact preview mismatch')
        sr=o.srbd_reference(); require(sr['com_pos'].shape==(c.srbd_steps,3),'Bad SRBD reference shape')
        require(np.allclose(sr['time_end']-sr['time_start'],c.srbd_dt),'Bad SRBD interval')
        require(np.allclose(sr['contact_pos'][:,:,2],0.),'Contact origin off ground')
        require(np.array_equal(sr['contact'],o.contact[o.srbd_indices[:-1]]),'Wrong interval contact index')
        require(np.array_equal(sr['com_pos'],o.com_pos[o.srbd_indices[1:]]),'Wrong interval state index')
        mixed+=int(sr['mixed_contact'].sum()); max_zmp_error=max(max_zmp_error,float(np.linalg.norm(o.zmp[0]-o.zmp_ref[0])))
        hist.append((o.time[0],o.com_pos[0],o.com_vel[0],o.zmp_ref[0],o.zmp[0],o.feet_pos[0],o.contact[0],o.velocity_ref[0]))
        a=m.advance(profile); require(np.array_equal(a.com_pos,o.com_pos),'Advance preview mismatch')
        previous=o
    require(preview_error<1e-10 and step_error<1e-12,'Preview consistency error')
    print(f'{round(1/c.dt):3d} Hz | DSP/SSP {c.dsp*1000:.0f}/{c.ssp*1000:.0f} ms | vx {vx:.2f} | N {N} | preview {M} ticks')
    print(f'  first-jerk error {err:.3e}; rollout consistency {preview_error:.3e} m; footstep integration {step_error:.3e} m')
    print(f'  CoM dx {(hist[-1][1][0]-p0[0])*1000:.2f} mm; reference integral {profile.integrate(0,seconds)*1000:.2f} mm; max ZMP error {max_zmp_error*1000:.2f} mm')
    print(f'  planned DSP samples {dsp}/{len(hist)} (including final node); mixed SRBD intervals {mixed}; preview median/P95 {np.median(times):.3f}/{np.percentile(times,95):.3f} ms')
    return hist


def retarget_test(c,p,f):
    m=MotionPlanner(c); old=VelocityPreview.from_target(.02); m.reset(p,f,old)
    m.advance(old); target=m.current.landing.copy()
    t=m.tick*c.dt; v=float(old.velocity(t)); new=VelocityPreview(v,((t,.8,.06),))
    out=m.preview(new); require(np.array_equal(target,m.current.landing),'Current landing changed on command update')
    require(np.allclose(out.landing[0],target),'Current landing preview changed')
    while m.tick<c.step_ticks: m.advance(new)
    require(np.allclose(m.current.feet_start[1],target),'Committed target was not retained')
    T=c.step_ticks*c.dt
    require(np.isclose(m.current.landing[0]-m.current.feet_start[1,0],new.integrate(T,2*T),atol=1e-12),'Future landing did not use new command')
    print('[PASS] Mid-step command update preserves committed landing; next step uses updated profile.')


def plot(hist,path):
    import matplotlib.pyplot as plt
    t,p,v,zr,z,f,contact,vr=[np.array(a) for a in zip(*hist)]
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(5,1,figsize=(11,11),sharex=True,layout='constrained')
    for i,axis in enumerate(('x','y')):
        ax[i].plot(t,p[:,i]*1000,label='CoM'); ax[i].plot(t,z[:,i]*1000,label='ZMP predicted'); ax[i].plot(t,zr[:,i]*1000,'--',label='ZMP ref'); ax[i].set_ylabel(axis+' [mm]'); ax[i].legend(ncol=3)
    ax[2].plot(t,v[:,0],label='CoM vx'); ax[2].plot(t,vr[:,0],'--',label='command vx'); ax[2].set_ylabel('m/s'); ax[2].legend()
    for i,s in enumerate('LR'):
        ax[3].plot(t,f[:,i,2]*1000,label=s); ax[4].step(t,contact[:,i].astype(float)+i*1.3,where='post',label=s)
    ax[3].set_ylabel('Foot z [mm]'); ax[3].legend(); ax[4].set_ylabel('Contact'); ax[4].set_xlabel('Time [s]'); ax[4].legend()
    for a in ax: a.grid(alpha=.25)
    fig.savefig(path/'stage4_motion_preview.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    for i,s in enumerate('LR'): ax.plot(f[:,i,0]*1000,f[:,i,1]*1000,'.-',ms=2,label=s)
    ax.plot(p[:,0]*1000,p[:,1]*1000,label='CoM'); ax.plot(zr[:,0]*1000,zr[:,1]*1000,'--',label='ZMP ref'); ax.set(xlabel='X [mm]',ylabel='Y [mm]'); ax.axis('equal'); ax.grid(alpha=.25); ax.legend(); fig.savefig(path/'stage4_plan_xy.png',dpi=160); plt.close(fig)
    print('Plots:',path.resolve())


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--synthetic',action='store_true'); ap.add_argument('--plot',action='store_true'); ap.add_argument('--output',default=str(Path(__file__).resolve().parent/'stage4_results')); ap.add_argument('--hz',type=int,choices=[50],default=50); ap.add_argument('--ssp-ms',type=int,choices=[160,240],default=160); ap.add_argument('--vx',type=float,default=.02); args=ap.parse_args()
    p,f=home(args.synthetic); print('Stage 4 | Motion planning (no mj_step) |', 'synthetic Work home' if args.synthetic else 'V7 MuJoCo home'); print('CoM home [mm]:',p*1000,'\nFeet [mm]:',f*1000)
    prof=VelocityPreview.from_target(.06,.8); require(abs(prof.integrate(0,6)-.336)<1e-12,'Velocity integral incorrect')
    hist=None
    for hz in (50,):
        for ssp in (160,240):
            c=PlanningConfig(dt=1/hz,ssp=ssp/1000); h=run_case(c,p,f,args.vx)
            if hz==args.hz and ssp==args.ssp_ms: hist=h
    retarget_test(PlanningConfig(),p,f)
    if args.plot: plot(hist,args.output)
    print('[PASS] Stage 4 planning checks. No BAM, contact dynamics or walking tested.')

if __name__=='__main__': main()
