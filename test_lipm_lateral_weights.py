"""Planner-only lateral LIPM cost study for Open Duck Mini V7 (main copy).
Run from repo root: python test_lipm_lateral_weights.py [--show]
No robot dynamics, SRBD, actuator, source edits or physics stepping.
Default home geometry from MuJoCo keyframe (mj_forward only).
Use --approx-home for a NumPy-only planner run (explicit approximation).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path
import subprocess
from types import MethodType, SimpleNamespace
import numpy as np

CASES = [('TH1_baseline', .08, 0.), ('TH2_vy_004', .04, 0.),
         ('TH3_vy_001', .01, 0.), ('TH4_no_vy', 0., 0.),
         ('TH5_avg_vy', 0., .08), ('TH6_avg_reg', .01, .08)]
QZ, RJ = 1., 1.5e-7
FIELDS = ['t_s','dsp','stance','zmp_ref_x_m','zmp_x_m','com_x_m','vx_mps','ax_mps2','jerk_x_mps3',
          'zmp_ref_y_m','zmp_y_m','com_y_m','vy_mps','ay_mps2','jerk_y_mps3',
          'support_lo_y_m','support_hi_y_m','support_gap_y_m','cycle_avg_vy_mps']
ROOT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok: raise RuntimeError(message)

def rms(a):
    a=np.asarray(a); a=a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a*a))) if a.size else float('nan')

def maxabs(a):
    a=np.asarray(a); a=a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else float('nan')

def save_csv(path, rows):
    require(bool(rows),f'No rows for {path}')
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def lateral_matrices(native, qv, qavg):
    """N end states, N jerks; M ticks per gait, average windows j=0..N-M.
    x_j = Phi0[j] x_0 + Gamma0[j] U, including the current node j=0.
    vbar_j = (p_(j+M)-p_j)/(M*dt). All windows weighted equally.
    No per-term normalization: same sum convention as native code.
    """
    c=native.cfg; N=c.horizon_ticks; dt=c.lipm_dt
    M=round(c.gait_period/dt); T=M*dt
    require(M>0 and M<=N and abs(T-c.gait_period)<1e-10,'Invalid cycle-average window')
    P=np.vstack([np.array([[1.,0.,0.]]),native.Phi[:,0,:]])
    G=np.vstack([np.zeros((1,N)),native.Gamma[:,0,:]])
    Dx=(P[M:]-P[:-M])/T; Du=(G[M:]-G[:-M])/T
    H=QZ*native.Zu.T@native.Zu+qv*native.Vu.T@native.Vu+qavg*Du.T@Du+RJ*np.eye(N)
    Kx=QZ*native.Zu.T@native.Zx+qv*native.Vu.T@native.Vx+qavg*Du.T@Dx
    # vy command = 0. For the cycle-average term, desired displacement = 0.
    Kz=QZ*native.Zu.T
    return H,Kx,Kz,Dx,Du

def patch_lateral(native,qv,qavg):
    """Replace only y in native control_step; native x, rollout and planner preserved."""
    H,Kx,Kz,_,_=lateral_matrices(native,qv,qavg)
    r=native.cfg.lipm_substeps
    W=np.linalg.solve(H,np.eye(H.shape[0])[:,:r]).T
    Gx=W@Kx; Gz=W@Kz
    original=native.control_step
    def control_step(self,state,zref,vref):
        x=np.asarray(state,dtype=float)
        require(np.max(np.abs(np.asarray(vref)[:,1]))<1e-12,'This study assumes zero lateral command')
        xn,us=original(state,zref,vref)
        uy=Gz@np.asarray(zref)[:,1]-Gx@x[1]
        yy=x[1].copy()
        for u in uy: yy=self.A@yy+self.B*u
        xn[1]=yy;us[:,1]=uy
        return xn,us
    native.control_step=MethodType(control_step,native)

def load_native(approx):
    cfg=importlib.import_module('main copy.config').PlanningConfig()
    geom=importlib.import_module('main copy.robot_geometry')
    planner=importlib.import_module('main copy.motion_planner').MotionPlanner
    profile=importlib.import_module('main copy.velocity_preview').VelocityPreview
    lipm=importlib.import_module('main copy.lipm_mpc').LIPMMPC
    expected={'dt':.02,'lipm_dt':.02,'dsp':.04,'ssp':.16,'lipm_horizon':.8,
              'com_height':.18035,'step_width':.130377,'q_zmp':1.,'q_vel':.08,'r_jerk':RJ,
              'gravity':9.81,'srbd_dt':.02,'srbd_steps':10,'ramp_duration':.8,'swing_height':.008}
    for k,v in expected.items(): require(abs(getattr(cfg,k)-v)<1e-12,f'Baseline config changed: {k}')
    if approx:
        # Values from native test_plan. Explicitly approximate, no mj_forward.
        p=np.array([-.0123688009,.0000197802616,.180345765]); feet=np.array([[-.003895,.0651887,.000023],[-.003895,-.0651887,0.]])
        floor=0.; home='approximate native test_plan constants'
    else:
        import mujoco as mj
        m=mj.MjModel.from_xml_path(str(geom.SCENE_PATH));d=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,m.key('home').id);mj.mj_forward(m,d)
        p=d.subtree_com[m.body('base_link').id].copy()
        feet=d.site_xpos[[m.site(n).id for n in geom.FOOT_SITE_NAMES]].copy()
        floor=float(d.geom_xpos[m.geom('floor').id,2]);home='V7 XML home keyframe, mj_forward only'
    return cfg,geom,planner,profile,lipm,p,feet,floor,home

def verify_math(native):
    N=native.cfg.horizon_ticks; rng=np.random.default_rng(12)
    for _,qv,qa in CASES:
        H,Kx,Kz,Dx,Du=lateral_matrices(native,qv,qa)
        x=rng.normal(size=3)*.01; z=rng.normal(size=N)*.03
        U=np.linalg.solve(H,Kz@z-Kx@x)
        require(np.max(np.abs(H@U+Kx@x-Kz@z))<1e-9,'Normal equation mismatch')
        require(np.linalg.eigvalsh(H).min()>0,'Nonpositive Hessian')
        states=np.vstack([x,(native.Phi@x+np.einsum('ijn,n->ij',native.Gamma,U))])
        M=round(native.cfg.gait_period/native.cfg.lipm_dt)
        actual=(states[M:,0]-states[:-M,0])/native.cfg.gait_period
        require(np.max(np.abs(actual-(Dx@x+Du@U)))<1e-10,'Cycle-average matrix mismatch')
    print('[PASS] Lateral normal equations, positive Hessian, exact cycle displacement')

def collect(native_parts,vx,case,duration,force_patch=False):
    cfg,geom,Planner,Profile,_,p,feet,floor,_=native_parts
    name,qv,qa=case; pl=Planner(cfg,floor_z=floor); prof=Profile.from_target(vx,cfg.ramp_duration)
    pl.reset(p,feet,prof)
    if name!='TH1_baseline' or force_patch: patch_lateral(pl.lipm,qv,qa)
    K=round(duration/cfg.dt); require(abs(K*cfg.dt-duration)<1e-9,'Duration must align to control period')
    rows=[]
    for k in range(K+1):
        pr=pl.advance(prof) if k<K else pl.preview(prof)
        require(abs(pr.time[0]-k*cfg.dt)<1e-9,'Unexpected native planner clock')
        active=pr.contact[0].astype(bool)
        center=pr.contact_pos[0,:,1]+geom.LINE_LATERAL_OFFSET
        lo=float(center[active].min());hi=float(center[active].max());z=float(pr.zmp[0,1])
        row=[pr.time[0],float(active.all()),float(pr.stance[0]),pr.zmp_ref[0,0],pr.zmp[0,0],pr.com_pos[0,0],pr.com_vel[0,0],pr.com_acc[0,0],pr.jerk[0,0] if k<K else np.nan,
             pr.zmp_ref[0,1],z,pr.com_pos[0,1],pr.com_vel[0,1],pr.com_acc[0,1],pr.jerk[0,1] if k<K else np.nan,lo,hi,max(lo-z,z-hi,0.),np.nan]
        rows.append(row)
    a=np.array(rows);d={k:a[:,i].copy() for i,k in enumerate(FIELDS)}
    M=round(cfg.gait_period/cfg.dt);d['cycle_avg_vy_mps'][:-M]=(d['com_y_m'][M:]-d['com_y_m'][:-M])/cfg.gait_period
    require(np.all(np.isfinite(a[:,:8])) and np.all(np.isfinite(a[:,9:14])),'Nonfinite planner output')
    return d

def metrics(d,case,vx,cfg,start,end):
    name,qv,qa=case;t=d['t_s']; g=(t>=start-1e-9)&(t<end-1e-9); dsp=g&(d['dsp']>0);ssp=g&~(d['dsp']>0)
    avg=(t>=start-1e-9)&(t<=end-cfg.gait_period+1e-9)
    err=d['zmp_y_m']-d['zmp_ref_y_m']; y=d['com_y_m']; idx0=int(round(start/cfg.dt)); idx1=int(round(end/cfg.dt)); gap=d['support_gap_y_m']
    return dict(case=name,vx_mmps=int(round(vx*1000)),q_zmp_y=QZ,q_vy=qv,q_avg_vy=qa,r_jerk_y=RJ,
        eval_start_s=start,eval_end_s=end,samples=int(g.sum()),zmp_y_rmse_mm=1000*rms(err[g]),zmp_y_dsp_rmse_mm=1000*rms(err[dsp]),zmp_y_ssp_rmse_mm=1000*rms(err[ssp]),
        ssp_support_gap_rmse_mm=1000*rms(gap[ssp]),ssp_support_gap_max_mm=1000*maxabs(gap[ssp]),ssp_gap_gt_1mm_pct=100*float(np.mean(gap[ssp]>.001)),dsp_support_gap_max_mm=1000*maxabs(gap[dsp]),
        com_y_peak_to_peak_mm=1000*float(np.ptp(y[g])),com_y_max_abs_mm=1000*maxabs(y[g]),vy_rms_mmps=1000*rms(d['vy_mps'][g]),vy_peak_mmps=1000*maxabs(d['vy_mps'][g]),
        ay_peak_mps2=maxabs(d['ay_mps2'][g]),jerk_y_peak_mps3=maxabs(d['jerk_y_mps3'][g]),jerk_y_rms_mps3=rms(d['jerk_y_mps3'][g]),
        cycle_avg_vy_rmse_mmps=1000*rms(d['cycle_avg_vy_mps'][avg]),cycle_avg_vy_max_mmps=1000*maxabs(d['cycle_avg_vy_mps'][avg]),net_y_drift_mm=1000*float(y[idx1]-y[idx0]),
        zmp_x_rmse_mm=1000*rms((d['zmp_x_m']-d['zmp_ref_x_m'])[g]))

def shade(ax,cfg,start,end):
    for k in range(int(np.floor(start/(cfg.dsp+cfg.ssp))),int(np.ceil(end/(cfg.dsp+cfg.ssp)))+1):
        a=k*(cfg.dsp+cfg.ssp);b=a+cfg.dsp
        if b>start and a<end: ax.axvspan(max(a,start),min(b,end),color='0.8',alpha=.35,lw=0,zorder=0)

def plots(out,all_d,rows,cfg,start,end,show=False):
    import matplotlib
    if not show: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    specs=[('zmp_y_m',1000,'ZMP Y (mm)'),('com_y_m',1000,'CoM Y (mm)'),('vy_mps',1000,'CoM Vy (mm/s)'),('ay_mps2',1,'CoM Ay (m/s²)'),('jerk_y_mps3',1,'CoM jerk Y (m/s³)'),('cycle_avg_vy_mps',1000,'Cycle-mean Vy (mm/s)'),('support_gap_y_m',1000,'ZMP support gap (mm)')]
    for vx,data in all_d.items():
        for label,lo,hi in [('full',0.,end),('cycle',max(start,end-cfg.gait_period*2),max(start,end-cfg.gait_period))]:
            fig,axs=plt.subplots(len(specs),1,figsize=(12,15),sharex=True,layout='constrained')
            t=data[0]['t_s'];g=(t>=lo-1e-9)&(t<=hi+1e-9)
            for ax,(key,scale,ylabel) in zip(axs,specs):
                shade(ax,cfg,lo,hi)
                if key=='zmp_y_m':
                    ax.plot(t[g],data[0]['zmp_ref_y_m'][g]*1000,'k--',lw=1.6,label='Nominal ZMP')
                    ax.fill_between(t[g],data[0]['support_lo_y_m'][g]*1000,data[0]['support_hi_y_m'][g]*1000,step='post',alpha=.12,color='gray',label='Nominal support')
                for case,d in zip(CASES,data):
                    if key=='jerk_y_mps3': ax.step(t[g],d[key][g]*scale,where='post',label=case[0],lw=1.3)
                    else: ax.plot(t[g],d[key][g]*scale,label=case[0],lw=1.3)
                ax.set_ylabel(ylabel);ax.grid(alpha=.25);ax.set_xlim(lo,hi)
            axs[0].legend(ncol=3,fontsize=8);axs[-1].set_xlabel('Time (s)');fig.suptitle(f'Lateral LIPM study | {vx} mm/s | {label} | DSP shaded')
            fig.savefig(out/f'zmp_lateral_{vx}mmps_{label}.png',dpi=160)
            if not show: plt.close(fig)
        # Individual ZMP plots: easier to inspect than overlaying all cases.
        fig,axs=plt.subplots(3,2,figsize=(12,8),sharex=True,sharey=True,layout='constrained');lo=end-2*cfg.gait_period;hi=end-cfg.gait_period
        for ax,case,d in zip(axs.ravel(),CASES,data):
            t=d['t_s'];g=(t>=lo-1e-9)&(t<=hi+1e-9);shade(ax,cfg,lo,hi)
            ax.plot(t[g],1000*d['zmp_ref_y_m'][g],'k--',label='Nominal');ax.plot(t[g],1000*d['zmp_y_m'][g],label='LIPM');ax.set_title(case[0]);ax.grid(alpha=.25);ax.set_xlim(lo,hi)
        axs[0,0].legend();fig.supxlabel('Time (s)');fig.supylabel('ZMP Y (mm)');fig.suptitle(f'ZMP comparison | {vx} mm/s')
        fig.savefig(out/f'zmp_individual_{vx}mmps.png',dpi=160)
        if not show: plt.close(fig)
    keys=[('zmp_y_rmse_mm','ZMP Y RMSE (mm)'),('ssp_support_gap_rmse_mm','SSP gap RMS (mm)'),('com_y_peak_to_peak_mm','CoM Y p-p (mm)'),('vy_peak_mmps','Peak Vy (mm/s)'),('ay_peak_mps2','Peak Ay (m/s²)'),('jerk_y_peak_mps3','Peak jerk (m/s³)'),('cycle_avg_vy_rmse_mmps','Cycle-average Vy RMSE (mm/s)'),('net_y_drift_mm','Net drift (mm)')]
    fig,axs=plt.subplots(4,2,figsize=(12,10),layout='constrained')
    for ax,(key,title) in zip(axs.ravel(),keys):
        for j,v in enumerate(all_d):
            rr=[r for r in rows if r['vx_mmps']==v];w=.36;ix=np.arange(len(rr))+(j-(len(all_d)-1)/2)*w
            ax.bar(ix,[r[key] for r in rr],width=w,label=f'{v} mm/s')
        ax.set_title(title);ax.set_xticks(np.arange(len(CASES)),[f'TH{i+1}' for i in range(len(CASES))]);ax.grid(axis='y',alpha=.2)
    axs[0,0].legend();fig.suptitle('Planner-only lateral cost trade-offs (not hardware feasibility)');fig.savefig(out/'comparison.png',dpi=160)
    if show: plt.show()
    else: plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--duration',type=float,default=6.);ap.add_argument('--eval-start',type=float,default=1.2);ap.add_argument('--speeds',type=float,nargs='+',default=[.02,.06]);ap.add_argument('--out',type=Path);ap.add_argument('--approx-home',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--show',action='store_true');args=ap.parse_args()
    parts=load_native(args.approx_home);cfg=parts[0];native=parts[4](cfg);verify_math(native)
    # Native baseline vs patched baseline with mathematically identical weights.
    b=collect(parts,.02,CASES[0],.8);p=collect(parts,.02,CASES[0],.8,True)
    err=max(maxabs(b[k]-p[k]) for k in FIELDS if k!='cycle_avg_vy_mps')
    require(err<1e-8,f'Patched baseline disagrees with native: {err:g}')
    print(f'[PASS] Native baseline parity, max absolute difference {err:.3g}')
    if args.check:return
    T=cfg.gait_period
    require(np.isfinite([args.duration,args.eval_start,*args.speeds]).all(),'Nonfinite arguments')
    require(args.eval_start>=0 and args.duration-args.eval_start>=2*T-1e-9,'Need at least two complete cycles for evaluation')
    require(all(abs(t/T-round(t/T))<1e-8 for t in (args.duration,args.eval_start)),'Duration and eval-start must be complete gait cycle boundaries (multiples of 0.4 s)')
    require(all(abs(v)<=cfg.max_vx+1e-12 for v in args.speeds) and len(set(round(v*1000) for v in args.speeds))==len(args.speeds),'Invalid/duplicate speeds')
    out=(args.out or ROOT/'main copy'/'lipm_lateral_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];all_d={};x_keys=[k for k in FIELDS if k in ('zmp_ref_x_m','zmp_x_m','com_x_m','vx_mps','ax_mps2','jerk_x_mps3')];y_keys=['zmp_ref_y_m','zmp_y_m','com_y_m','vy_mps','ay_mps2','jerk_y_mps3','support_lo_y_m','support_hi_y_m']
    for vx in args.speeds:
        v=int(round(vx*1000));data=[]
        for case in CASES:
            print(f'Running {v} mm/s | {case[0]}',flush=True);d=collect(parts,vx,case,args.duration)
            if data:
                e=max(maxabs(d[k]-data[0][k]) for k in x_keys);require(e<1e-10,f'X changed: {e:g}')
                require(maxabs(d['zmp_ref_y_m']-data[0]['zmp_ref_y_m'])<1e-12,'Nominal ZMP changed')
                require(np.array_equal(d['dsp'],data[0]['dsp']),'Contact schedule changed')
            if all_d:
                first=next(iter(all_d.values()))[len(data)];require(max(maxabs(d[k]-first[k]) for k in y_keys)<1e-9,'Unexpected Y dependence on vx')
            data.append(d);rows.append(metrics(d,case,vx,cfg,args.eval_start,args.duration))
            save_csv(out/f'{case[0]}_{v}mmps.csv',[{k:float(d[k][i]) for k in FIELDS} for i in range(len(d['t_s']))])
        all_d[v]=data
    save_csv(out/'comparison.csv',rows)
    try: head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except Exception: head=None
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'main copy').glob('*.py')}
    manifest=dict(git_head=head,source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),home=parts[-1],initial_com_m=parts[5].tolist(),initial_feet_m=parts[6].tolist(),floor_z=parts[7],cases=CASES,q_zmp_y=QZ,r_jerk_y=RJ,config=vars(cfg),speeds_mps=args.speeds,eval_start_s=args.eval_start,duration_s=args.duration,baseline_parity_max=err,method='Native MotionPlanner, instance-only Y cost override; sum over N-M+1 average windows including j=0; no physics stepping')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    plots(out,all_d,rows,cfg,args.eval_start,args.duration,args.show)
    for r in rows: print(f"{r['vx_mmps']:3d} {r['case']:17s} ZMP RMSE {r['zmp_y_rmse_mm']:7.3f} mm | Vy peak {r['vy_peak_mmps']:7.2f} mm/s | Ay peak {r['ay_peak_mps2']:6.3f} | jerk peak {r['jerk_y_peak_mps3']:7.2f}")
    print('Results:',out)

if __name__=='__main__':main()
