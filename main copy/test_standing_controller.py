"""Stage 7 actual free-base MuJoCo + BAM. Tests are independent fresh resets.
python -m main.test_standing_controller --case all --hz 50 --plot
No pass claim for standing/transfer until measured metrics satisfy thresholds.
"""
import argparse,csv,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .robot_geometry import SCENE_PATH, contact_frame


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def physics_snapshot(model,data,est):
    # Caller runs mj_forward at sample time, using current held motor ctrl.
    p=data.site_xpos[est.kin.site_ids].copy()
    R=data.site_xmat[est.kin.site_ids].reshape(2,3,3)
    z0=float(data.geom_xpos[est.floor_id,2]); frames=[contact_frame(p[i],R[i],z0) for i in range(2)]
    fp,fr=(np.stack([x[k] for x in frames]) for k in range(2))
    wF,wE,active,count,cop=est.read_contact(data,p,fp,fr)
    # World axes at instantaneous E; for comparing later, shift to command F.
    return p,wF,wE,active,count,cop


def flatten(prefix,arr,names=None):
    a=np.asarray(arr).ravel(); names=list(range(len(a))) if names is None else names
    return {f'{prefix}_{n}':float(v) for n,v in zip(names,a)}


WN=[f'{s}_{v}' for s in ('L','R') for v in ('fx','fy','fz','mx','my','mz')]


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def run_case(args,case,root):
    import mujoco as mj
    from capture_point.model_based.actuator_interface import ActuatorInterface
    from .robot_kinematics import JOINT_NAMES
    from .srbd_mpc import SRBDConfig
    from .standing_controller import StandingController,command_at
    m=mj.MjModel.from_xml_path(str(SCENE_PATH)); d=mj.MjData(m)
    bam=ActuatorInterface(m,d,JOINT_NAMES)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id); bam.reset(); mj.mj_forward(m,d)
    qweights=list(SRBDConfig().q); qweights[1]=args.qy; qweights[7]=args.qvy
    c=StandingController(m,d,bam,cfg=SRBDConfig(q=tuple(qweights),discretization=args.discretization),back_emf=args.emf,ik_base=args.ik_base)
    dt=float(m.opt.timestep); n=int(round(1/(args.hz*dt))); K=int(round(args.duration*args.hz))
    require(abs(n*dt-1/args.hz)<1e-10 and abs(K/args.hz-args.duration)<1e-9,'Control period/duration must align to physics ticks')
    side=0 if args.side=='L' else 1; swing=1-side; weight=c.kin.total_mass*9.81
    ctl=[]; phy=[]; stop='completed'; qprev=d.qpos[c.kin.qpos_ids].copy()
    from contextlib import nullcontext
    if args.gui:
        from .standing_viewer import StandingViewer
        context=StandingViewer(m,d,c.kin.base_id,speed=args.view_speed,hold=args.view_hold)
    else:
        context=nullcontext(None)
    with context as view:
        for k in range(K):
            if view is not None and not view.running:
                stop='viewer closed'; break
            try:
                t0=k/args.hz
                # Coherent state at tick, no model or state teleport during simulation.
                start=perf_counter(); s=c.est.update(d)
                cmd=command_at(t0,c.com_home,c.feet_home,case,side,args.height_mm/1000,args.lift_ms/1000)
                q,out,ff,inv,projection=c.compute(s,cmd)
                total_ms=(perf_counter()-start)*1000
                bam.set_position_target(q)
                step_rows=[]; mask=np.repeat(cmd.contact,5)
                for j in range(n):
                    # BAM updates physical motor torque through existing interface ONLY.
                    bam.update(); mj.mj_step(m,d); mj.mj_forward(m,d)
                    if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all(): raise FloatingPointError('Non-finite dynamics')
                    feet,wF,wE,loaded,count,cop=physics_snapshot(m,d,c.est)
                    # Express measured wrench at the SAME F origins/axes used by QP
                    # at start of this control interval; includes moment shift.
                    measured=np.empty((2,6))
                    for i in range(2):
                        R=s.contact_rot[i]; f=wE[i,:3]; me=wE[i,3:]+np.cross(feet[i]-s.contact_pos[i],f)
                        measured[i]=np.r_[R.T@f,R.T@me]
                    actual_tau=d.qfrc_actuator[c.kin.dof_ids].copy()
                    tilt=float(np.rad2deg(np.arccos(np.clip(d.xmat[c.kin.base_id].reshape(3,3)[2,2],-1,1))))
                    row={'t_end_s':float(d.time),'tick':k,'plan_L':int(cmd.contact[0]),'plan_R':int(cmd.contact[1]),'load_L':int(loaded[0]),'load_R':int(loaded[1]),'contact_count_L':int(count[0]),'contact_count_R':int(count[1]),'tilt_deg':tilt,'com_z_m':float(d.subtree_com[c.kin.base_id,2])}
                    row.update(flatten('w_cmd_F',out.wrench_F,WN)); row.update(flatten('w_meas_at_cmdF',measured,WN)); row.update(flatten('tau_cmd',ff.tau_des,JOINT_NAMES)); row.update(flatten('tau_actual',actual_tau,JOINT_NAMES)); row.update(flatten('q',d.qpos[c.kin.qpos_ids],JOINT_NAMES)); row.update(flatten('dq',d.qvel[c.kin.dof_ids],JOINT_NAMES)); row.update(flatten('q_cmd',q,JOINT_NAMES)); row.update(flatten('q_delayed',bam.q_target_delayed,JOINT_NAMES)); row.update(flatten('foot_z',feet[:,2],['L','R'])); row.update(flatten('cop_F',cop,['Lx','Ly','Rx','Ry']))
                    phy.append(row); step_rows.append(row)
                    if tilt>args.stop_tilt or row['com_z_m']<.10:
                        stop=f'safety stop at {d.time:.4f} s: tilt={tilt:.2f} deg, CoM z={row["com_z_m"]:.3f} m'; break
                end=c.est.update(d); arr=np.array([[r[f'w_meas_at_cmdF_{name}'] for name in WN] for r in step_rows]); mean=arr.mean(axis=0).reshape(2,6)
                force_err=mean-out.wrench_F
                row={'t_start_s':t0,'t_end_s':float(d.time),'y_m':float(end.com_pos[1]),'yref_m':float(cmd.com_target[1]),'x_m':float(end.com_pos[0]),'z_m':float(end.com_pos[2]),'roll_deg':float(np.rad2deg(end.base_rpy[0])),'pitch_deg':float(np.rad2deg(end.base_rpy[1])),'yaw_deg':float(np.rad2deg(end.base_rpy[2])),'tilt_deg':step_rows[-1]['tilt_deg'],'plan_L':int(cmd.contact[0]),'plan_R':int(cmd.contact[1]),'fzL_cmd_N':float(out.wrench_F[0,2]),'fzR_cmd_N':float(out.wrench_F[1,2]),'fzL_mean_N':float(mean[0,2]),'fzR_mean_N':float(mean[1,2]),'contact_match_fraction':float(np.mean([r['load_L']==r['plan_L'] and r['load_R']==r['plan_R'] for r in step_rows])),'force_error_norm_N':float(np.linalg.norm(force_err[:,:3])),'moment_error_norm_Nm':float(np.linalg.norm(force_err[:,3:])),'qp_ms':out.elapsed_ms,'controller_ms':total_ms,'qp_violation':out.constraint_violation,'qp_iterations':out.iterations,'qp_status':out.status,'pwm_cmd_saturated_fraction':float(np.mean(inv.pwm_saturated[mask])),'angle_clip_fraction':float(np.mean(inv.angle_saturated[mask])),'torque_infeasible_fraction':float(np.mean(~inv.feasible[mask])),'q_jump_deg':float(np.rad2deg(np.max(np.abs(q-qprev)))),'swing_z_ref_m':float(cmd.swing_target[swing,2]),'swing_z_m':float(end.feet_pos[swing,2]),'swing_projection_y_m':float(projection[swing,1])}
                row.update(flatten('w_cmd_F',out.wrench_F,WN)); row.update(flatten('w_meas_at_cmdF',mean,WN)); row.update(flatten('tau_des',ff.tau_des,JOINT_NAMES)); row.update(flatten('tau_bias',ff.bias,JOINT_NAMES)); row.update(flatten('tau_contact_comp',ff.contact_comp,JOINT_NAMES)); row.update(flatten('base_residual',ff.base_residual_mj)); row.update(flatten('q_cmd',q,JOINT_NAMES)); ctl.append(row); qprev=q.copy()
                if view is not None:
                    still_open=view.frame(end,cmd,out.wrench_F[:,2],np.array([step_rows[-1]['w_meas_at_cmdF_L_fz'],step_rows[-1]['w_meas_at_cmdF_R_fz']]),force=(stop!='completed' or k==K-1))
                    if not still_open and stop=='completed': stop='viewer closed'
                if stop!='completed': break
            except (RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
                stop=f'controller stopped at {d.time:.4f} s: {type(e).__name__}: {e}'; break
    stem=f'{case}_{args.side}_{args.hz}Hz_qy{args.qy:g}_qvy{args.qvy:g}_emf{args.emf:g}_{args.discretization}_{args.ik_base}_H{args.height_mm:g}_T{args.lift_ms:g}_{args.duration:g}s'
    write_csv(root/(stem+'_control.csv'),ctl); write_csv(root/(stem+'_physics.csv'),phy)
    summary={'case':case,'side':args.side,'hz':args.hz,'stop':stop,'time_s':float(d.time),'qy':args.qy,'qvy':args.qvy,'emf':args.emf,'ik_base':args.ik_base,'discretization':args.discretization,'lift_ms':args.lift_ms,'height_mm':args.height_mm,'control_samples':len(ctl),'physics_samples':len(phy)}
    if ctl and phy:
        def vals(rows,key): return np.array([r[key] for r in rows],dtype=float)
        last=[r for r in phy if r['t_end_s']>max(0,d.time-1.)]; final=[r for r in ctl if r['t_end_s']>max(0,d.time-1.)]
        match=lambda rows: float(np.mean([r['plan_L']==r['load_L'] and r['plan_R']==r['load_R'] for r in rows])) if rows else None
        ssp=[r for r in phy if r['plan_L']!=r['plan_R']]; first_ssp=[r for r in ssp if r['t_end_s']<=1.5+.16+1e-9]
        err=np.array([[r[f'w_cmd_F_{s}_fz']-r[f'w_meas_at_cmdF_{s}_fz'] for s in ('L','R')] for r in phy]);
        tauerr=np.array([[r['tau_actual_'+name]-r['tau_cmd_'+name] for name in JOINT_NAMES] for r in phy]); active=np.repeat(np.array([[r['plan_L'],r['plan_R']] for r in phy],dtype=bool),5,axis=1)
        fz_last=[float(vals(last,f'w_meas_at_cmdF_{s}_fz').mean()) for s in ('L','R')]; fz_cmd_last=[float(vals(final,f'fz{s}_cmd_N').mean()) for s in ('L','R')]
        target=(1 if side==0 else -1)*{'stand':0.,'shift':.045,'ssp':.065}[case]; dy=float(ctl[-1]['y_m']-c.com_home[1]); max_tilt=float(vals(phy,'tilt_deg').max()); last_match=match(last)
        summary.update(final_y_mm=1000*dy,target_y_mm=1000*target,final_y_error_mm=1000*(dy-target),last1s_mean_fz_N=fz_last,last1s_mean_cmd_fz_N=fz_cmd_last,max_tilt_deg=max_tilt,force_rmse_N=float(np.sqrt(np.mean(err**2))),stance_torque_rmse_Nm=float(np.sqrt(np.mean(tauerr[active]**2))),contact_match=match(phy),last1s_contact_match=last_match,ssp_match=match(ssp),first_160ms_ssp_match=match(first_ssp),qp_p95_ms=float(np.percentile(vals(ctl,'qp_ms'),95)),controller_p95_ms=float(np.percentile(vals(ctl,'controller_ms'),95)),controller_overruns=int(np.sum(vals(ctl,'controller_ms')>1000/args.hz)),qp_max_violation=float(vals(ctl,'qp_violation').max()),pwm_cmd_saturated_fraction=float(vals(ctl,'pwm_cmd_saturated_fraction').mean()),angle_clip_fraction=float(vals(ctl,'angle_clip_fraction').mean()),torque_infeasible_fraction=float(vals(ctl,'torque_infeasible_fraction').mean()),swing_final_z_mm=1000*float(ctl[-1]['swing_z_m']-c.feet_home[swing,2]))
        # Proposed gates (not Work reported acceptance). Failure is diagnostic.
        common=stop=='completed' and max_tilt<10
        if case=='stand': ok=common and last_match>=.95 and abs(sum(fz_last)-weight)<.1*weight and abs(dy)<.005 and abs(fz_last[0]-fz_last[1])<.2*weight
        elif case=='shift': ok=common and last_match>=.95 and abs(dy-target)<.010 and fz_last[side]>fz_last[swing]
        else: ok=common and last_match>=.90 and fz_last[side]>.8*weight and fz_last[swing]<1. and summary['swing_final_z_mm']>=.5*args.height_mm
        summary['diagnostic_pass']=bool(ok)
        print(f'  y final/target {1000*dy:.2f}/{1000*target:.2f} mm | max tilt {max_tilt:.2f} deg')
        print(f'  last 1 s Fz cmd L/R {np.round(fz_cmd_last,3)} N | measured {np.round(fz_last,3)} N')
        print(f'  Fz RMSE {summary["force_rmse_N"]:.3f} N | stance torque RMSE {summary["stance_torque_rmse_Nm"]:.3f} Nm | last 1 s contact match {100*last_match:.1f}%')
        if ssp: print(f'  SSP match {100*summary["ssp_match"]:.1f}% | first 160 ms {100*summary["first_160ms_ssp_match"]:.1f}% | final swing rise {summary["swing_final_z_mm"]:.2f} mm')
        print(f'  QP P95 {summary["qp_p95_ms"]:.2f} ms | controller P95 {summary["controller_p95_ms"]:.2f} ms | overruns {summary["controller_overruns"]}/{len(ctl)} | QP violation {summary["qp_max_violation"]:.3e}')
    else: summary['diagnostic_pass']=False
    print(f'  {stop} | [DIAGNOSTIC {"PASS" if summary["diagnostic_pass"] else "FAIL"}]')
    summary.update(srbd_formulation=c.mpc.formulation,srbd_q=list(c.mpc.cfg.q),srbd_r_force=c.mpc.cfg.r_force)
    (root/(stem+'_summary.json')).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    if args.plot and ctl: plot_case(root/stem,ctl,phy)
    return summary


def plot_case(path,ctl,phy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=np.array([r['t_end_s'] for r in ctl]); tp=np.array([r['t_end_s'] for r in phy]); get=lambda rows,k:np.array([r[k] for r in rows])
    fig,ax=plt.subplots(4,1,figsize=(10,10),sharex=True)
    ax[0].plot(t,1000*get(ctl,'yref_m'),'--',label='reference'); ax[0].plot(t,1000*get(ctl,'y_m'),label='measured'); ax[0].set_ylabel('CoM y [mm]'); ax[0].legend()
    for i,s in enumerate(('L','R')):
        ax[1].plot(t,get(ctl,f'fz{s}_cmd_N'),'--',label=f'{s} command'); ax[1].plot(t,get(ctl,f'fz{s}_mean_N'),label=f'{s} measured mean')
        ax[2].step(tp,get(phy,'load_'+s)+2*i,where='post',label=f'{s} measured'); ax[2].step(tp,get(phy,'plan_'+s)+2*i,where='post',linestyle='--',label=f'{s} plan')
    ax[1].set_ylabel('Fz [N]'); ax[1].legend(ncol=2); ax[2].set_ylabel('Contact'); ax[2].set_yticks([0,1,2,3],['L off','L on','R off','R on']); ax[2].legend(ncol=2)
    for k in ('roll_deg','pitch_deg','yaw_deg','tilt_deg'): ax[3].plot(t,get(ctl,k),label=k)
    ax[3].set_ylabel('Angle [deg]'); ax[3].set_xlabel('Time [s]'); ax[3].legend(ncol=2)
    for a in ax: a.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(str(path)+'_plots.png',dpi=150); plt.close(fig)


def test_profile():
    from .standing_controller import command_at
    p=np.array([-.012,0.,.18035]); f=np.array([[0.,.065,0.],[0.,-.065,0.]])
    for side in (0,1):
        sign=1 if side==0 else -1
        for t,d in ((0.,0.),(.5,0.),(.75,.00703125),(1.,.0225),(1.5,.045),(3.,.045)):
            c=command_at(t,p,f,'shift',side)
            require(abs(c.com_target[1]-sign*d)<1e-12 and c.contact.all(),'Shift profile mismatch')
        for t in (0.,1.499,1.5,1.58,1.66,3.):
            c=command_at(t,p,f,'ssp',side)
            require(c.contact[side] and c.contact[1-side]==(t<1.5),'SSP mask mismatch')
            require(np.array_equal(c.swing_target[side],f[side]),'Stance target modified')
            require(abs(c.swing_target[1-side,2]-({1.58:.004,1.66:.008,3.:.008}.get(t,0.)))<1e-12,'Lift profile mismatch')
        c=command_at(3.,p,f,'stand',side); require(np.array_equal(c.com_target,p) and c.contact.all(),'Stand profile mismatch')
    print('[PASS] Stage 7 command timing and symmetry (no physics).')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--case',choices=['stand','shift','ssp','all'],default='stand'); p.add_argument('--hz',type=int,choices=[50],default=50); p.add_argument('--side',choices=['L','R'],default='L'); p.add_argument('--duration',type=float,default=3.); p.add_argument('--qy',type=float,default=15.); p.add_argument('--qvy',type=float,default=1.); p.add_argument('--emf',type=float,default=.8); p.add_argument('--lift-ms',type=float,default=160.); p.add_argument('--height-mm',type=float,default=8.); p.add_argument('--ik-base',choices=['nominal','measured'],default='nominal'); p.add_argument('--discretization',choices=['euler','zoh'],default='euler'); p.add_argument('--stop-tilt',type=float,default=60.); p.add_argument('--plot',action='store_true'); p.add_argument('--gui',action='store_true',help='Read-only live MuJoCo viewer'); p.add_argument('--view-speed',type=float,default=.5,help='Maximum playback speed relative to simulation time'); p.add_argument('--view-hold',type=float,default=1.5,help='Seconds to keep final pose visible'); p.add_argument('--check-profile',action='store_true'); p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'stage7_bal05_exact6_results'); args=p.parse_args()
    require(np.isfinite([args.duration,args.qy,args.qvy,args.emf,args.lift_ms,args.height_mm,args.stop_tilt]).all() and args.duration>=2.5 and args.qy>=0 and args.qvy>=0 and 0<=args.emf<=1 and args.lift_ms>0 and args.height_mm>=0 and 10<args.stop_tilt<=80,'Invalid settings')
    require(np.isfinite([args.view_speed,args.view_hold]).all() and args.view_speed>0 and args.view_hold>=0,'Invalid GUI settings')
    test_profile()
    if args.check_profile: return
    args.out.mkdir(parents=True,exist_ok=True); cases=('stand','shift','ssp') if args.case=='all' else (args.case,)
    print(f'Stage 7 | free-base V7 + BAM M5 | {args.hz} Hz | {args.discretization} | Qy={args.qy:g}, Qvy={args.qvy:g}, EMF={args.emf:g}')
    for case in cases:
        print(f'\nCase {case} | intended support {args.side}'); summary=run_case(args,case,args.out)
        if summary['stop']=='viewer closed': break
    print(f'\nResults: {args.out.resolve()}')
    print('[DONE] Stage 7 diagnostics. Individual results may FAIL; no walking validation.')

if __name__=='__main__': main()
