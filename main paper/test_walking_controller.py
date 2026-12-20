"""Stage 8: free-base V7 walking with BAM, optional read-only GUI and CSV.
Run: python -m main.test_walking_controller --gui --plot
--check-plan only needs NumPy/SciPy; no physics or actual BAM validation.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
from .config import PlanningConfig
from .motion_planner import MotionPlanner
from .velocity_preview import VelocityPreview
from .robot_geometry import SCENE_PATH
from .walking_controller import WalkingController,swing_commands
from .test_standing_controller import physics_snapshot,flatten,write_csv,WN


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def test_plan(cfg):
    p=np.array([-.0123688009,.0000197802616,.180345765]); f=np.array([[-.003895,.0651887,.000023],[-.003895,-.0651887,0.]])
    v=VelocityPreview.from_target(.02,cfg.ramp_duration); pl=MotionPlanner(cfg); pl.reset(p,f,v)
    # Mock IK isolates phase/command routing. Real IK already verified in Stage 3.
    class MockIK:
        def solve_world(self,i,target,p,R,pitch):
            require(np.isfinite(target).all() and np.isfinite(p).all(),'Nonfinite swing reference')
            return SimpleNamespace(q=np.full(5,2+i),projection_error_B=np.zeros(3),distance=.14)
    last=None; K=2*cfg.step_ticks+1; calls=0
    for k in range(K):
        pr=pl.advance(v); phase=pl.scheduler.at(k)
        require(abs(pr.time[0]-k*cfg.dt)<1e-10 and np.array_equal(pr.contact[0],phase.contact),'Tick/mask mismatch')
        if last is not None: require(np.allclose(last.com_pos[1],pr.com_pos[0],atol=1e-12),'LIPM preview state mismatch')
        for ahead in (0,1):
            q,_,_=swing_commands(MockIK(),None,pr,np.zeros(3),np.ones(10),lookahead=ahead)
            require(np.all(q[np.repeat(pr.contact[0],5)]==1),'Stance overwritten by IK')
            for i in np.flatnonzero(~pr.contact[0]):
                require(np.all(q[5*i:5*i+5]==2+i),'Swing not commanded'); calls+=1
                if pr.contact[1,i]: require(np.allclose(pr.feet_pos[1,i],pr.landing[0],atol=1e-12),'Last SSP target not landing')
        last=pr
    require(calls>0,'No swing samples')
    print(f'[PASS] Stage 8 planning/command routing ({K} ticks, {calls} mock IK calls; no physics).')


def run(args,cfg):
    import mujoco as mj
    from .actuator_interface import ActuatorInterface
    from .robot_kinematics import JOINT_NAMES
    from .srbd_mpc import SRBDConfig
    m=mj.MjModel.from_xml_path(str(SCENE_PATH)); d=mj.MjData(m)
    bam=ActuatorInterface(m,d,JOINT_NAMES)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id); bam.reset(); mj.mj_forward(m,d)
    weights=list(SRBDConfig().q); weights[1]=args.qy; weights[7]=args.qvy
    c=WalkingController(m,d,bam,planning=cfg,srbd=SRBDConfig(q=tuple(weights),discretization=args.discretization,split_transitions=args.split,contact_model=args.contact_model),vx=args.vx,back_emf=args.emf,velocity_gain=args.velocity_gain,ik_base=args.ik_base,lookahead=args.swing_lookahead)
    if args.variable:
        c.profile = VelocityPreview(
            initial=0.,
            ramps=(
                (0.,  cfg.ramp_duration, .02),
                (2.4, cfg.ramp_duration, .06),
                (5.6, cfg.ramp_duration, .04),
            )
        )
        c.planner.reset(c.com_home,c.feet_home,c.profile)
    if args.stand_time > 0:
        c.configure_startup(args.stand_time)
    dt=float(m.opt.timestep); n=round(cfg.dt/dt); K=round(args.duration/cfg.dt)
    require(abs(n*dt-cfg.dt)<1e-10 and abs(K*cfg.dt-args.duration)<1e-9,'Duration/control period not aligned')
    root=args.out; root.mkdir(parents=True,exist_ok=True)
    stem=f'walk_LIPM{cfg.lipm_dt*1000:g}msN{cfg.horizon_ticks}_SRBD{cfg.srbd_dt*1000:g}msN{cfg.srbd_steps}_{args.vx*1000:g}mmps_{args.hz}Hz_D{args.dsp_ms:g}_S{args.ssp_ms:g}_H{args.height_mm:g}_{args.duration:g}s_{args.discretization}_split{int(args.split)}_emf{args.emf:g}_vg{args.velocity_gain:g}_qy{args.qy:g}_qvy{args.qvy:g}_{args.ik_base}_ahead{args.swing_lookahead}'
    if args.stand_time > 0: stem+=f'_stand{args.stand_time:g}s'
    if args.variable: stem+='_variable'
    ctl=[]; phy=[]; stop='completed'; qprev=d.qpos[c.kin.qpos_ids].copy()
    context=nullcontext(None)
    if args.gui:
        from .standing_viewer import StandingViewer
        context=StandingViewer(m,d,c.kin.base_id,speed=args.view_speed,hold=args.view_hold)
    with context as view:
        for k in range(K):
            if view is not None and not view.running: stop='viewer closed'; break
            try:
                start=perf_counter(); s=c.est.update(d); o=c.compute_walking(s); ms=(perf_counter()-start)*1000
                p=o.preview; q=o.q_cmd; out=o.srbd; ff=o.feedforward; inv=o.inverse; active=out.active; mask=np.repeat(active,5)
                t0=float(p.time[0]); require(abs(d.time-t0)<1e-6,'Simulation/plan timestamp mismatch')
                bam.set_position_target(q); step_rows=[]
                for j in range(n):
                    bam.update(); mj.mj_step(m,d); mj.mj_forward(m,d)
                    require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'Nonfinite dynamics')
                    feet,wF,wE,loaded,count,cop=physics_snapshot(m,d,c.est)
                    # Move measured wrenches back to commanded F origins and axes.
                    w=np.empty((2,6))
                    for i in range(2):
                        R=s.contact_rot[i]; f=wE[i,:3]; moment=wE[i,3:]+np.cross(feet[i]-s.contact_pos[i],f)
                        w[i]=np.r_[R.T@f,R.T@moment]
                    tilt=float(np.rad2deg(np.arccos(np.clip(d.xmat[c.kin.base_id].reshape(3,3)[2,2],-1,1))))
                    row={'t_start_s':float(d.time-dt),'t_end_s':float(d.time),'tick':k,'mode':'standing' if p.step[0]<0 else 'walking','step':int(p.step[0]),'plan_L':int(active[0]),'plan_R':int(active[1]),'load_L':int(loaded[0]),'load_R':int(loaded[1]),'count_L':int(count[0]),'count_R':int(count[1]),'tilt_deg':tilt}
                    row.update(flatten('com',d.subtree_com[c.kin.base_id],['x','y','z'])); row.update(flatten('feet',feet,['Lx','Ly','Lz','Rx','Ry','Rz'])); row.update(flatten('w_cmd_F',out.wrench_F,WN)); row.update(flatten('w_meas_at_cmdF',w,WN)); row.update(flatten('cop_F',cop,['Lx','Ly','Rx','Ry'])); row.update(flatten('tau_cmd',ff.tau_des,JOINT_NAMES)); row.update(flatten('tau_actual',d.qfrc_actuator[c.kin.dof_ids],JOINT_NAMES)); row.update(flatten('q',d.qpos[c.kin.qpos_ids],JOINT_NAMES)); row.update(flatten('dq',d.qvel[c.kin.dof_ids],JOINT_NAMES)); row.update(flatten('q_cmd',q,JOINT_NAMES)); row.update(flatten('q_delayed',bam.q_target_delayed,JOINT_NAMES)); phy.append(row); step_rows.append(row)
                    if tilt>args.stop_tilt or row['com_z']<.10:
                        stop=f'safety stop at {d.time:.4f}s: tilt {tilt:.2f} deg, CoM z {row["com_z"]:.4f}m'; break
                end=c.est.update(d); mean=np.mean([[r['w_meas_at_cmdF_'+key] for key in WN] for r in step_rows],axis=0).reshape(2,6)
                # At a partial interval use the matching planned time (linear interpolation).
                a=np.clip((d.time-t0)/cfg.dt,0,1); pref=(1-a)*p.com_pos[0]+a*p.com_pos[1]; vref=(1-a)*p.com_vel[0]+a*p.com_vel[1]
                row={'t_start_s':t0,'t_end_s':float(d.time),'mode':'standing' if p.step[0]<0 else 'walking','step':int(p.step[0]),'stance':int(p.stance[0]),'plan_L':int(active[0]),'plan_R':int(active[1]),'vx_command_mps':float(c.profile.velocity(d.time)),'vx_ff_mps':float(p.com_vel[0,0]),'tilt_deg':step_rows[-1]['tilt_deg'],'qp_ms':out.elapsed_ms,'solver_ms':out.solver_ms,'controller_ms':ms,'qp_status':out.status,'qp_iterations':out.iterations,'qp_violation':out.constraint_violation,'qp_nodes':len(o.reference.contact),'mixed_intervals':int(o.reference.mixed_contact.sum()),'max_q_jump_deg':float(np.rad2deg(np.max(np.abs(q-qprev)))),'stance_pwm_cmd_sat_fraction':float(np.mean(inv.pwm_saturated[mask])),'stance_angle_clip_fraction':float(np.mean(inv.angle_saturated[mask])),'stance_infeasible_fraction':float(np.mean(~inv.feasible[mask])),'contact_match_fraction':float(np.mean([r['plan_L']==r['load_L'] and r['plan_R']==r['load_R'] for r in step_rows]))}
                row.update(flatten('com',end.com_pos,['x','y','z'])); row.update(flatten('com_ref',pref,['x','y','z'])); row.update(flatten('vel',end.com_vel,['x','y','z'])); row.update(flatten('vel_ref',vref,['x','y','z'])); row.update(flatten('rpy_deg',np.rad2deg(end.base_rpy),['roll','pitch','yaw'])); row.update(flatten('omega',end.base_omega,['x','y','z'])); row.update(flatten('zmp_ref',(1-a)*p.zmp_ref[0]+a*p.zmp_ref[1],['x','y'])); row.update(flatten('zmp',(1-a)*p.zmp[0]+a*p.zmp[1],['x','y'])); row.update(flatten('feet',end.feet_pos,['Lx','Ly','Lz','Rx','Ry','Rz'])); row.update(flatten('feet_ref',o.command.swing_target,['Lx','Ly','Lz','Rx','Ry','Rz'])); row.update(flatten('ik_projection_B',o.projection_B,['Lx','Ly','Lz','Rx','Ry','Rz'])); row.update(flatten('ik_wrist_distance',o.wrist_distance,['L','R'])); row.update(flatten('landing',p.landing[0],['x','y','z'])); row.update(flatten('w_cmd_F',out.wrench_F,WN)); row.update(flatten('w_meas_at_cmdF',mean,WN)); row.update(flatten('tau_des',ff.tau_des,JOINT_NAMES)); row.update(flatten('tau_v',ff.velocity_comp,JOINT_NAMES)); row.update(flatten('base_residual',ff.base_residual_mj)); row.update(flatten('q_cmd',q,JOINT_NAMES)); ctl.append(row); qprev=q.copy()
                if view is not None and not view.frame(end,o.command,out.wrench_F[:,2],w[:,2],force=(stop!='completed' or k==K-1)) and stop=='completed': stop='viewer closed'
                if stop!='completed': break
            except (RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
                stop=f'controller stopped at {d.time:.4f}s: {type(e).__name__}: {e}'; break
    write_csv(root/(stem+'_control.csv'),ctl); write_csv(root/(stem+'_physics.csv'),phy)
    summary=summarize(args,cfg,c,ctl,phy,stop,float(d.time),JOINT_NAMES)
    # Record effective MPC weights, including explicit CLI overrides.
    summary.update(mpc_weight_profile=("bal05" if tuple(c.mpc.cfg.q)==SRBDConfig().q and c.mpc.cfg.r_force==SRBDConfig().r_force else "bal05_with_cli_override"),
                   lipm_weights=dict(q_zmp=cfg.q_zmp,q_vel=cfg.q_vel,r_jerk=cfg.r_jerk),
                   srbd_q=list(c.mpc.cfg.q),srbd_r_force=c.mpc.cfg.r_force)
    summary['srbd_formulation']=c.mpc.formulation
    summary['contact_model']=c.mpc.cfg.contact_model
    summary['command_profile']='variable_20_60_40' if args.variable else 'constant_target'
    summary['stand_time_s']=args.stand_time
    summary['velocity_ramp']='linear'
    summary['command_ramps']=list(c.profile.ramps)
    (root/(stem+'_summary.json')).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    if args.plot and ctl and phy: plot(root/stem,ctl,phy)
    print(json.dumps(summary,indent=2,allow_nan=False)); print('Results:',root.resolve()); return summary


def summarize(args,cfg,c,ctl,phy,stop,endtime,joints):
    s={'stop':stop,'time_s':endtime,'hz':args.hz,'vx_mps':args.vx,'dsp_ms':args.dsp_ms,'ssp_ms':args.ssp_ms,'height_mm':args.height_mm,'emf':args.emf,'velocity_gain':args.velocity_gain,'qy':args.qy,'qvy':args.qvy,'discretization':args.discretization,'split':args.split,'ik_base':args.ik_base,'swing_lookahead':args.swing_lookahead,'gui':args.gui,'control_samples':len(ctl),'physics_samples':len(phy),'lipm_dt_s':cfg.lipm_dt,'lipm_steps':cfg.horizon_ticks,'lipm_horizon_s':cfg.lipm_horizon,'srbd_dt_s':cfg.srbd_dt,'srbd_steps':cfg.srbd_steps,'srbd_horizon_s':cfg.srbd_dt*cfg.srbd_steps}
    if not ctl or not phy: s['walking_diagnostic_pass']=False; return s
    get=lambda rows,key: np.array([r[key] for r in rows],dtype=float)
    t=get(ctl,'t_end_s'); tp=get(phy,'t_start_s'); actual=np.column_stack([get(phy,'load_'+i) for i in 'LR']).astype(bool); plan=np.column_stack([get(phy,'plan_'+i) for i in 'LR']).astype(bool); match=np.all(actual==plan,axis=1); walking=tp>=args.stand_time-1e-8; dsp=plan.all(axis=1)&walking; ssp=(plan.sum(axis=1)==1)&walking; both=actual.all(axis=1); tail=(tp>=args.stand_time+1-1e-8)&(tp<args.stand_time+6-1e-8)
    frac=lambda v: float(np.mean(v)) if len(v) else None
    err=get(ctl,'vel_x')-get(ctl,'vx_command_mps'); blocks=[]; b=round(cfg.gait_period/cfg.dt)
    walk_err=err[get(ctl,'t_start_s')>=args.stand_time-1e-8]
    for k in range(0,len(walk_err)-b+1,b): blocks.append(float(np.mean(walk_err[k:k+b])))
    werr=np.array([[r['w_cmd_F_'+n]-r['w_meas_at_cmdF_'+n] for n in WN] for r in phy]).reshape(-1,2,6)
    tauerr=np.array([[r['tau_actual_'+n]-r['tau_cmd_'+n] for n in joints] for r in phy]); act=np.repeat(plan,5,axis=1)
    dx=float(phy[-1]['com_x']-c.com_home[0]); dy=float(phy[-1]['com_y']-c.com_home[1]); req=float(c.profile.integrate(0,endtime)); tilt=float(get(phy,'tilt_deg').max())
    # Explicitly separate walking (survival+progress) from contact fidelity.
    good=stop=='completed' and abs(endtime-args.duration)<1e-6 and tilt<15 and (dx*np.sign(args.vx)>=.5*abs(req) if abs(args.vx)>1e-9 else abs(dx)<.03)
    s.update(request_m=req,dx_m=dx,dy_m=dy,max_tilt_deg=tilt,rmse_vx_mps=float(np.sqrt(np.mean(err**2))),rmse_cycle_mean_vx_mps=float(np.sqrt(np.mean(np.array(blocks)**2))) if blocks else None,com_ref_rmse_m=[float(np.sqrt(np.mean((get(ctl,'com_'+i)-get(ctl,'com_ref_'+i))**2))) for i in 'xyz'],rmse_fz_N=float(np.sqrt(np.mean(werr[:,:,2]**2))),wrench_rmse_components=np.sqrt(np.mean(werr**2,axis=(0,1))).tolist(),stance_torque_rmse_Nm=float(np.sqrt(np.mean(tauerr[act]**2))) if act.any() else None,contact_match=frac(match),dsp_match=frac(match[dsp]),ssp_match=frac(match[ssp]),dsp_match_1to6s=frac(match[dsp&tail]),ssp_match_1to6s=frac(match[ssp&tail]),both_gt1N_1to6s=int(np.sum(both&tail)),neither_gt1N_1to6s=int(np.sum(~actual.any(axis=1)&tail)),physics_samples_1to6s=int(tail.sum()),qp_max_violation=float(get(ctl,'qp_violation').max()),qp_p95_ms=float(np.percentile(get(ctl,'qp_ms'),95)),controller_median_ms=float(np.median(get(ctl,'controller_ms'))),controller_p95_ms=float(np.percentile(get(ctl,'controller_ms'),95)),controller_overruns=int(np.sum(get(ctl,'controller_ms')>cfg.dt*1000)),max_q_jump_deg=float(get(ctl,'max_q_jump_deg').max()),stance_pwm_cmd_saturated_fraction=float(get(ctl,'stance_pwm_cmd_sat_fraction').mean()),stance_angle_clip_fraction=float(get(ctl,'stance_angle_clip_fraction').mean()),stance_infeasible_fraction=float(get(ctl,'stance_infeasible_fraction').mean()),walking_diagnostic_pass=bool(good))
    print(f'\nWalk: dx {dx*1000:.2f}/{req*1000:.2f} mm | dy {dy*1000:.2f} mm | max tilt {tilt:.2f} deg')
    fmt=lambda v: "N/A" if v is None else f"{100*v:.2f}%"
    print(f'SSP match {fmt(s["ssp_match"])} | DSP match {fmt(s["dsp_match"])} | both loaded after 1s (up to 6s): {s["both_gt1N_1to6s"]}/{s["physics_samples_1to6s"]}')
    print(f'QP P95 {s["qp_p95_ms"]:.2f} ms | controller P95 {s["controller_p95_ms"]:.2f} ms | overruns {s["controller_overruns"]}/{len(ctl)}')
    print(f'{stop} | [WALKING DIAGNOSTIC {"PASS" if good else "FAIL"}] (not a contact-fidelity pass)')
    return s


def plot(path,ctl,phy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    get=lambda r,k:np.array([x[k] for x in r]); t=get(ctl,'t_end_s'); tp=get(phy,'t_end_s')
    fig,ax=plt.subplots(5,1,figsize=(11,13),sharex=True)
    ax[0].plot(t,get(ctl,'vx_command_mps'),'--',label='command'); ax[0].plot(t,get(ctl,'vel_x'),label='measured'); ax[0].plot(t,get(ctl,'vel_ref_x'),label='LIPM'); ax[0].set_ylabel('vx [m/s]')
    for i in 'xy': ax[1].plot(t,1000*(get(ctl,'com_'+i)-get(ctl,'com_'+i)[0]),label=i); ax[1].plot(t,1000*(get(ctl,'com_ref_'+i)-get(ctl,'com_'+i)[0]),'--',label=i+' ref')
    ax[1].set_ylabel('CoM displacement [mm]')
    for i in 'LR': ax[2].plot(t,get(ctl,'w_cmd_F_'+i+'_fz'),'--',label=i+' cmd'); ax[2].plot(t,get(ctl,'w_meas_at_cmdF_'+i+'_fz'),label=i+' mean')
    ax[2].set_ylabel('Fz [N]')
    for j,i in enumerate('LR'):
        ax[3].step(tp,get(phy,'load_'+i)+2*j,where='post',label=i+' load'); ax[3].step(tp,get(phy,'plan_'+i)+2*j,where='post',linestyle='--',label=i+' plan')
    ax[3].set_yticks([0,1,2,3],['L off','L on','R off','R on']); ax[3].set_ylabel('Contact')
    for key in ['roll','pitch','yaw']: ax[4].plot(t,get(ctl,'rpy_deg_'+key),label=key)
    ax[4].plot(t,get(ctl,'tilt_deg'),label='tilt'); ax[4].set_ylabel('Angle [deg]'); ax[4].set_xlabel('Time [s]')
    for a in ax: a.grid(alpha=.25); a.legend(ncol=3)
    fig.tight_layout(); fig.savefig(str(path)+'_plots.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for j,i in enumerate('LR'):
        ax[j].plot(t,1000*get(ctl,'feet_'+i+'z'),label='measured E'); ax[j].plot(t,1000*get(ctl,'feet_ref_'+i+'z'),'--',label='held IK target E'); ax[j].set_ylabel(i+' z [mm]'); ax[j].legend(); ax[j].grid(alpha=.25)
    ax[-1].set_xlabel('Time [s]'); fig.tight_layout(); fig.savefig(str(path)+'_swing.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hz',type=int,choices=[50, 100, 200],default=50); p.add_argument('--vx',type=float,default=.02); p.add_argument('--duration',type=float,default=6.); p.add_argument('--dsp-ms',type=float,default=40.); p.add_argument('--ssp-ms',type=float,default=160.); p.add_argument('--height-mm',type=float,default=8.); p.add_argument('--emf',type=float,default=.8); p.add_argument('--velocity-gain',type=float,default=2.); p.add_argument('--qy',type=float,default=15.); p.add_argument('--qvy',type=float,default=1.); p.add_argument('--discretization',choices=['euler','zoh'],default='euler'); p.add_argument('--split',action='store_true'); p.add_argument('--ik-base',choices=['nominal','measured'],default='nominal'); p.add_argument('--swing-lookahead',type=int,choices=[0,1],default=1); p.add_argument('--gui',action='store_true'); p.add_argument('--view-speed',type=float,default=.5); p.add_argument('--view-hold',type=float,default=1.5); p.add_argument('--plot',action='store_true'); p.add_argument('--check-plan',action='store_true'); p.add_argument('--stop-tilt',type=float,default=60.); p.add_argument('--out',type=Path,default=None); p.add_argument('--variable',action='store_true',help='0.02 -> 0.06 -> 0.04 m/s at walking times 0, 2.4, 5.6 s'); p.add_argument('--stand-time',type=float,default=0.,help='Initial standing duration before gait starts [s]');
    p.add_argument('--contact-model', choices=('line', 'point'), default='line',
                   help='SRBD contact model only; the MuJoCo collider is unchanged.')
    args=p.parse_args()
    if args.out is None:
        root = Path(__file__).resolve().parent
        args.out = root / 'results' / 'scenario_2' if args.contact_model == 'point' else root / 'results_walking'
    reserved = {'scenario_1': 'line', 'scenario_2': 'point'}
    expected = reserved.get(args.out.resolve().name)
    if expected is not None and args.contact_model != expected:
        p.error(f"{args.out.name} is reserved for --contact-model {expected}")
    require(np.isfinite([args.vx,args.duration,args.dsp_ms,args.ssp_ms,args.height_mm,args.emf,args.velocity_gain,args.qy,args.qvy,args.view_speed,args.view_hold,args.stop_tilt]).all() and abs(args.vx)<=.06 and args.duration>0 and 0<=args.emf<=1 and args.qy>=0 and args.qvy>=0 and args.view_speed>0 and args.view_hold>=0 and 15<args.stop_tilt<=80,'Invalid settings')
    dt = 1.0 / args.hz
    cfg = PlanningConfig(
        dt=dt,
        dsp=args.dsp_ms / 1000,
        ssp=args.ssp_ms / 1000,
        swing_height=args.height_mm / 1000,

        lipm_dt=dt,
        lipm_horizon=0.8,

        srbd_dt=dt,
        srbd_steps=round(0.2 / dt),
    )
    require(np.isfinite(args.stand_time) and 0<=args.stand_time<args.duration and abs(round(args.stand_time/cfg.dt)*cfg.dt-args.stand_time)<1e-9,'Invalid stand-time (must align to dt and be less than duration)')
    print(f'Control {cfg.dt*1000:g} ms | LIPM {cfg.lipm_dt*1000:g} ms x {cfg.horizon_ticks} = {cfg.lipm_horizon:g}s | SRBD {cfg.srbd_dt*1000:g} ms x {cfg.srbd_steps} = {cfg.srbd_dt*cfg.srbd_steps:g}s')
    test_plan(cfg)
    if not args.check_plan:
        print(f'Stage 8 | free-base V7 BAM | {args.hz} Hz | vx {args.vx:g} m/s | DSP/SSP {args.dsp_ms:g}/{args.ssp_ms:g} ms | contact={args.contact_model} | {args.discretization} split={args.split} | swing sample +{args.swing_lookahead} ticks')
        run(args,cfg)

if __name__=='__main__': main()
