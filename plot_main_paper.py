#!/usr/bin/env python3
"""Paper-style plots for Open Duck Mini V7 / main paper (bal05, wrench5_active).

Run from repo root: python plot_main_paper.py
Default: main paper/results/variable if available, otherwise vx20 or vx60.
No simulation or controller modifications.
Dependencies: numpy, pandas, matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

JOINTS = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle')
JOINT_LABELS = ('Hip yaw', 'Hip roll', 'Hip pitch', 'Knee', 'Ankle')
LEGS = ('L', 'R')
SIDES = ('Left leg', 'Right leg')
AXES = ('x', 'y', 'z')
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#8B6914')
ACTUAL, REF, COMMAND = '#0072B2', '#009E73', '#333333'
WRENCH = [f'w_cmd_F_{leg}_{c}' for leg in LEGS for c in ('fx','fy','fz','mx','my','mz')]
TAU = [f'tau_actual_{leg}_{j}' for leg in LEGS for j in JOINTS]
CTLCOLS = ['t_start_s','t_end_s','plan_L','plan_R','vx_command_mps'] + [f'{s}_{a}' for s in ('com','com_ref','vel','vel_ref') for a in AXES] + [f'rpy_deg_{a}' for a in ('roll','pitch','yaw')] + WRENCH + [f'omega_{a}' for a in AXES] + [f'{s}_{a}' for s in ('zmp','zmp_ref') for a in ('x','y')]
PHYCOLS = ['t_start_s','t_end_s','plan_L','plan_R'] + TAU


def read_csv(path, required, optional=()):
    header = pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns
    missing = sorted(set(required)-set(header))
    if missing:
        raise ValueError(f'{path}: missing columns: {missing}')
    cols = list(dict.fromkeys([*required, *(k for k in optional if k in header)]))
    d = pd.read_csv(path, usecols=cols, encoding='utf-8-sig')
    if d.empty:
        raise ValueError(f'Empty CSV: {path}')
    for k in cols:
        d[k] = pd.to_numeric(d[k], errors='raise')
    if not np.isfinite(d.to_numpy(dtype=float)).all():
        raise ValueError(f'Non-finite samples: {path}')
    t0, t1 = d.t_start_s.to_numpy(), d.t_end_s.to_numpy()
    if (t1 <= t0).any() or (np.diff(t0) <= 0).any() or not np.allclose(t0[1:],t1[:-1],rtol=0,atol=1e-7):
        raise ValueError(f'Invalid or discontinuous time intervals: {path}')
    if not np.isin(d[['plan_L','plan_R']].to_numpy(), [0,1]).all():
        raise ValueError(f'Invalid planned contact mask: {path}')
    return d


def locate(args):
    if args.control is not None and args.case is not None:
        raise ValueError('Use --control OR --case, not both.')
    if args.control is not None:
        control = args.control.resolve()
    else:
        case = args.case
        if case is None:
            base = args.repo.resolve() / 'main paper' / 'results'
            candidates = []
            for name in ('variable','vx20','vx60'):
                candidates = sorted((base/name).glob('*_control.csv'))
                if candidates: break
            if not candidates:
                candidates = sorted(base.rglob('*_control.csv'))
            if len(candidates) != 1:
                raise ValueError(f'Expected one selected CSV under {base}; found {len(candidates)}. Use --control or --case.')
            control = candidates[0]
        else:
            files = list(case.resolve().glob('*_control.csv'))
            if len(files)!=1:
                raise ValueError(f'Expected exactly one *_control.csv in {case}; found {len(files)}.')
            control = files[0]
    if not control.name.endswith('_control.csv') and args.physics is None:
        raise ValueError('For a nonstandard control filename, specify --physics.')
    stem = control.name.removesuffix('_control.csv')
    physics = args.physics.resolve() if args.physics else control.with_name(stem+'_physics.csv')
    summary_file = control.with_name(stem+'_summary.json')
    for p in (control,physics):
        if not p.is_file(): raise FileNotFoundError(p)
    summary = json.loads(summary_file.read_text(encoding='utf-8-sig')) if summary_file.is_file() else {}
    if summary:
        for key, expected in [('srbd_formulation','wrench5_active'),('mpc_weight_profile','bal05'),('velocity_gain',2.0)]:
            if key in summary and summary[key]!=expected:
                raise ValueError(f'Not the selected main paper configuration: {key}={summary[key]!r}, expected {expected!r}.')
        if summary.get('ff_source') not in (None,'LIPM'):
            raise ValueError(f"Expected LIPM velocity FF, got {summary['ff_source']!r}")
    else:
        print('WARNING: summary absent; formulation metadata not independently checked.')
    return control,physics,summary


def style():
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
        'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':8.5,
        'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.7,'lines.linewidth':1.1,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.facecolor':'white',
        'figure.facecolor':'white','legend.frameon':False,'mathtext.fontset':'stix'})


def axes_style(ax, ylabel=None, xlabel=False):
    if ylabel: ax.set_ylabel(ylabel)
    if xlabel: ax.set_xlabel('Time [s]')
    ax.grid(True,alpha=.22,lw=.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(direction='in',length=3)


def save(fig, out, name, dpi, vector):
    fig.savefig(out/(name+'.png'),dpi=dpi,bbox_inches='tight',pad_inches=.05)
    if vector: fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def held(ax,c,key,**kw):
    # MPC output belongs to [t_start, t_end), not the measured end timestamp.
    t=np.r_[c.t_start_s.to_numpy(),c.t_end_s.iloc[-1]]
    y=np.r_[c[key].to_numpy(),c[key].iloc[-1]]
    return ax.step(t,y,where='post',**kw)


def shade(ax,c,leg=None):
    # Gray background = scheduled DSP; green/amber = individual stance/swing.
    a=c.t_start_s.to_numpy(); b=c.t_end_s.to_numpy()
    state=(c.plan_L.astype(bool)&c.plan_R.astype(bool)).to_numpy() if leg is None else c[f'plan_{leg}'].astype(bool).to_numpy()
    edges=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1,len(state)]
    for i,j in zip(edges[:-1],edges[1:]):
        if leg is None and not state[i]: continue
        col='#DCE2E8' if leg is None else ('#DCEFE5' if state[i] else '#FFF0D5')
        ax.axvspan(a[i],b[j-1],color=col,alpha=.62,lw=0,zorder=0)


def cycle_means(c, period):
    dt=(c.t_end_s-c.t_start_s).to_numpy()
    nominal=float(np.median(dt)); n=round(period/nominal)
    if n<1 or not np.isclose(n*nominal,period,rtol=0,atol=1e-7):
        raise ValueError('Gait period must be an integer multiple of the control timestep.')
    # Only complete uniform cycles; exclude partial last interval on early stop.
    t=[]; measured=[]; ref=[]
    for i in range(0,len(c)-n+1,n):
        b=c.iloc[i:i+n]; w=dt[i:i+n]
        if not np.allclose(w,nominal,rtol=0,atol=1e-7): continue
        t.append(.5*(b.t_start_s.iloc[0]+b.t_end_s.iloc[-1]))
        measured.append(np.average(b.vel_x,weights=w)); ref.append(np.average(b.vx_command_mps,weights=w))
    return np.asarray(t),np.asarray(measured),np.asarray(ref)


def plot_velocity(c,out,args,span):
    t=c.t_end_s
    fig,ax=plt.subplots(2,1,figsize=(7.0,4.3),sharex=True,layout='constrained')
    ax[0].plot(t,c.vel_x,color=ACTUAL,label='Actual')
    ax[0].plot(t,c.vel_ref_x,color=REF,ls='-.',label='LIPM reference')
    ax[0].plot(t,c.vx_command_mps,color=COMMAND,ls='--',label='Command')
    ax[0].legend(ncol=3,loc='best'); axes_style(ax[0],r'$v_x$ [m/s]')
    tc,v,vr=cycle_means(c,args.gait_period)
    ax[1].plot(tc,v,'o-',ms=2.5,color=ACTUAL,label='Actual cycle mean')
    ax[1].plot(tc,vr,ls='--',color=COMMAND,label='Command cycle mean')
    ax[1].legend(ncol=2); axes_style(ax[1],r'Mean $v_x$ [m/s]',True)
    ax[0].set_title('Forward velocity tracking'); ax[-1].set_xlim(*span)
    save(fig,out,'01_velocity_tracking',args.dpi,args.vector)
    return tc,v,vr


def plot_com(c,out,args,span):
    fig,ax=plt.subplots(3,2,figsize=(7.1,5.6),sharex=True,layout='constrained')
    for i,a in enumerate(AXES):
        ax[i,0].plot(c.t_end_s,c[f'com_{a}'],color=ACTUAL,label='Actual')
        ax[i,0].plot(c.t_end_s,c[f'com_ref_{a}'],color=REF,ls='--',label='LIPM reference')
        ax[i,1].plot(c.t_end_s,c[f'vel_{a}'],color=ACTUAL,label='Actual')
        ax[i,1].plot(c.t_end_s,c[f'vel_ref_{a}'],color=REF,ls='--',label='LIPM reference')
        axes_style(ax[i,0],f'$p_{a}$ [m]',i==2); axes_style(ax[i,1],f'$v_{a}$ [m/s]',i==2)
    ax[0,0].set_title('CoM position'); ax[0,1].set_title('CoM velocity')
    for a in ax[0]: a.legend(loc='best')
    ax[-1,0].set_xlim(*span)
    save(fig,out,'02_com_states',args.dpi,args.vector)


def plot_attitude(c,out,args,span):
    fig,ax=plt.subplots(2,1,figsize=(7,4.3),sharex=True,layout='constrained')
    for i,k in enumerate(('roll','pitch','yaw')):
        ax[0].plot(c.t_end_s,c[f'rpy_deg_{k}'],color=COLORS[i],label=k.title())
    ax[0].axhline(0,color=COMMAND,ls='--',lw=.85,label='Reference')
    ax[0].legend(ncol=4); ax[0].set_title('Body orientation'); axes_style(ax[0],'Angle [deg]')
    for i,k in enumerate(AXES):
        ax[1].plot(c.t_end_s,c[f'omega_{k}'],color=COLORS[i],label=rf'$\omega_{k}$')
    ax[1].axhline(0,color=COMMAND,ls='--',lw=.85,label='Reference')
    ax[1].set_title('Body angular velocity (world frame)'); ax[1].legend(ncol=4)
    axes_style(ax[1],'Angular velocity [rad/s]',True); ax[1].set_xlim(*span)
    save(fig,out,'03_body_orientation',args.dpi,args.vector)


def plot_zmp(c,out,args,span):
    fig,ax=plt.subplots(2,1,figsize=(7,4.0),sharex=True,layout='constrained')
    for i,k in enumerate(('x','y')):
        ax[i].plot(c.t_end_s,c[f'zmp_ref_{k}'],color=COMMAND,ls='--',label='Nominal ZMP')
        ax[i].plot(c.t_end_s,c[f'zmp_{k}'],color=ACTUAL,label='LIPM planned ZMP')
        axes_style(ax[i],rf'$z_{{{k}}}$ [m]',i==1)
    ax[0].legend(ncol=2); ax[0].set_title('ZMP planning'); ax[-1].set_xlim(*span)
    save(fig,out,'04_zmp_planning',args.dpi,args.vector)


def plot_wrench(c,out,args,span,suffix='',shading=False):
    fig,ax=plt.subplots(2,2,figsize=(7.2,4.3),sharex=True,sharey='row',layout='constrained')
    for j,leg in enumerate(LEGS):
        ax[0,j].set_title(SIDES[j])
        for i,key in enumerate(('fx','fy','fz')): held(ax[0,j],c,f'w_cmd_F_{leg}_{key}',color=COLORS[i],label=f'$F_{key[-1]}$')
        # Mx = 0 at the nominal contact-line midpoint F; plot only My and Mz.
        for i,key in enumerate(('my','mz'), start=1): held(ax[1,j],c,f'w_cmd_F_{leg}_{key}',color=COLORS[i],label=f'$M_{key[-1]}$')
        for i in range(2):
            if shading: shade(ax[i,j],c,leg)
            axes_style(ax[i,j],('Force [N]' if i==0 else 'Moment [N m]') if j==0 else None,i==1)
            if j==0: ax[i,j].legend(ncol=3,loc='best')
    ax[1,0].set_xlim(*span)
    save(fig,out,'05_mpc_contact_wrench'+suffix,args.dpi,args.vector)


def plot_torques(p,c,out,args,span,suffix='',shading=False):
    fig,ax=plt.subplots(2,1,figsize=(7,4.5),sharex=True,sharey=True,layout='constrained')
    # Actual actuator generalized torque at the joint (not tau_cmd).
    # Keep native physics resolution; axis cropping does not change data.
    for j,leg in enumerate(LEGS):
        if shading: shade(ax[j],c,leg)
        for i,k in enumerate(JOINTS): ax[j].plot(p.t_end_s,p[f'tau_actual_{leg}_{k}'],color=COLORS[i],label=JOINT_LABELS[i],lw=.85)
        ax[j].axhline(args.torque_limit,color='#222222',ls='--',lw=.8,label='Torque limit')
        ax[j].axhline(-args.torque_limit,color='#222222',ls='--',lw=.8)
        ax[j].set_title(SIDES[j]); axes_style(ax[j],'Joint torque [N m]',j==1)
    ax[0].legend(ncol=3,loc='best'); ax[-1].set_xlim(*span)
    save(fig,out,'06_joint_torques'+suffix,args.dpi,args.vector)


def plot_timing(c,out,args,span):
    if 'qp_ms' not in c or 'controller_ms' not in c:
        print('Skipping timing: qp_ms or controller_ms absent.'); return
    fig,ax=plt.subplots(2,1,figsize=(7,4.2),sharex=True,layout='constrained')
    ax[0].plot(c.t_start_s,c.qp_ms,color=ACTUAL,label='SRBD MPC (total)')
    if 'solver_ms' in c: ax[0].plot(c.t_start_s,c.solver_ms,color=REF,label='QP solver only')
    ax[0].legend(); axes_style(ax[0],'Time [ms]')
    ax[1].plot(c.t_start_s,c.controller_ms,color=ACTUAL,label='Controller total')
    ax[1].axhline(1000*args.control_dt,color=COMMAND,ls='--',label='Control period')
    ax[1].legend(); axes_style(ax[1],'Time [ms]',True); ax[-1].set_xlim(*span)
    save(fig,out,'07_computation_time',args.dpi,args.vector)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--case',type=Path,help='Directory with one matching control/physics CSV pair')
    ap.add_argument('--control',type=Path,help='Explicit *_control.csv')
    ap.add_argument('--physics',type=Path,help='Explicit matching *_physics.csv')
    ap.add_argument('--out',type=Path,help='Output directory; default main paper/figures/<case>')
    ap.add_argument('--timing',action='store_true',help='Optional timing figure; metrics are always saved')
    ap.add_argument('--zoom',nargs=2,type=float,default=None,metavar=('START','END'),help='Detailed wrench and torque plots, stance/swing shading')
    ap.add_argument('--no-zoom',action='store_true')
    ap.add_argument('--gait-period',type=float,default=.4)
    ap.add_argument('--line-half-length',type=float,default=.036)
    ap.add_argument('--mu',type=float,default=.8)
    ap.add_argument('--point-cap',type=float,default=15.)
    ap.add_argument('--foot-cap',type=float,default=30.)
    ap.add_argument('--torque-limit',type=float,default=3.3245)
    ap.add_argument('--dpi',type=int,default=300)
    ap.add_argument('--no-pdf',dest='vector',action='store_false',help='Only export PNG')
    args=ap.parse_args()
    if not np.isfinite([*(args.zoom or (0.,1.)),args.gait_period,args.torque_limit]).all() or args.gait_period<=0 or args.torque_limit<=0 or args.dpi<=0 or (args.zoom is not None and args.zoom[0]>=args.zoom[1]): ap.error('Invalid plotting settings')
    if not np.isfinite([args.line_half_length,args.mu,args.point_cap,args.foot_cap]).all() or min(args.line_half_length,args.mu,args.point_cap,args.foot_cap)<=0: ap.error('Invalid contact parameters')
    control,physics,summary=locate(args)
    c=read_csv(control,CTLCOLS,('qp_ms','solver_ms','controller_ms'))
    p=read_csv(physics,PHYCOLS)
    if not np.allclose([c.t_start_s.iloc[0],c.t_end_s.iloc[-1]],[p.t_start_s.iloc[0],p.t_end_s.iloc[-1]],rtol=0,atol=1e-6): raise ValueError('Control and physics CSV time spans do not match.')
    # Check the phase masks match at each physics interval start.
    index=np.searchsorted(c.t_end_s.to_numpy(),p.t_start_s.to_numpy()+1e-8,side='right')
    if (index>=len(c)).any() or not np.array_equal(c[['plan_L','plan_R']].to_numpy()[index],p[['plan_L','plan_R']].to_numpy()):
        raise ValueError('Control and physics CSV scheduled phases do not match.')
    args.control_dt=float(np.median(c.t_end_s-c.t_start_s))
    span=(float(c.t_start_s.iloc[0]),float(c.t_end_s.iloc[-1]))
    out=(args.out or (args.repo/'main paper'/'figures'/control.parent.name)).resolve(); out.mkdir(parents=True,exist_ok=True); style()
    print('Control:',control,'\nPhysics:',physics,'\nSamples:',len(c),len(p))
    mx_peak=max(float(c[f'w_cmd_F_{leg}_mx'].abs().max()) for leg in LEGS)
    if mx_peak>1e-9:
        raise ValueError(f'Mx not zero at F (peak {mx_peak:g} Nm). Check that this is main paper / wrench5_active data.')
    tc,v,vr=plot_velocity(c,out,args,span)
    plot_com(c,out,args,span); plot_attitude(c,out,args,span); plot_zmp(c,out,args,span)
    plot_wrench(c,out,args,span); plot_torques(p,c,out,args,span)
    if args.timing: plot_timing(c,out,args,span)
    if not args.no_zoom:
        zoom=args.zoom or ((8.,8.8) if span[1]>=8.8 else (max(span[0],span[1]-1.6),max(span[0],span[1]-1.6)+.8))
        lo,hi=max(zoom[0],span[0]),min(zoom[1],span[1])
        if hi<=lo: print('Zoom outside observed interval; skipped. Use --zoom START END.')
        else:
            plot_wrench(c,out,args,(lo,hi),'_zoom',True)
            plot_torques(p,c,out,args,(lo,hi),'_zoom',True)
    rmse=lambda e:float(np.sqrt(np.mean(np.square(e))))
    metrics={'control_csv':str(control),'physics_csv':str(physics),'summary_stop':summary.get('stop'),
        'srbd_formulation':summary.get('srbd_formulation'), 'max_abs_Mx_Nm':mx_peak,
        'zmp_planning_rmse_m':{a:rmse(c[f'zmp_{a}']-c[f'zmp_ref_{a}']) for a in ('x','y')},
        'body_rpy_rmse_deg':{a:rmse(c[f'rpy_deg_{a}']) for a in ('roll','pitch','yaw')},
        'body_omega_rmse_rad_s':{a:rmse(c[f'omega_{a}']) for a in AXES},
        'duration_s':span[1]-span[0],'control_samples':len(c),'physics_samples':len(p),'gait_period_s':args.gait_period,
        'complete_cycles':len(tc),'vx_rmse_mps':rmse(c.vel_x-c.vx_command_mps),
        'vx_cycle_mean_rmse_mps':rmse(v-vr) if len(tc) else None,
        'com_rmse_m':{a:rmse(c[f'com_{a}']-c[f'com_ref_{a}']) for a in AXES},
        'peak_actual_joint_torque_Nm':float(np.abs(p[TAU].to_numpy()).max()),
        'torque_limit_Nm':args.torque_limit,
        'joint_samples_above_limit':int((np.abs(p[TAU].to_numpy())>args.torque_limit+1e-8).sum())}
    metrics['line_contact_parameters']={'a_m':args.line_half_length,'mu':args.mu,'point_cap_N':args.point_cap,'foot_cap_N':args.foot_cap}
    metrics['optimal_wrench_checks']={}
    for leg in LEGS:
        fx,fy,fz,mx,my,mz=(c[f'w_cmd_F_{leg}_{k}'].to_numpy() for k in ('fx','fy','fz','mx','my','mz'))
        hz,tz=(fz+my/args.line_half_length)/2,(fz-my/args.line_half_length)/2
        hy,ty=(fy-mz/args.line_half_length)/2,(fy+mz/args.line_half_length)/2
        violations=np.stack((-hz,-tz,hz-args.point_cap,tz-args.point_cap,fz-args.foot_cap,
           np.abs(hy)-args.mu*hz,np.abs(ty)-args.mu*tz,np.abs(fx)+np.abs(hy)+np.abs(ty)-args.mu*fz))
        swing=c[f'plan_{leg}'].to_numpy()==0
        metrics['optimal_wrench_checks'][leg]={'peak_abs_F_N':{k:float(np.max(np.abs(v))) for k,v in zip(('x','y','z'),(fx,fy,fz))},
          'peak_abs_M_Nm':{k:float(np.max(np.abs(v))) for k,v in zip(('x','y','z'),(mx,my,mz))},
          'max_projected_constraint_violation_N':float(max(0.,violations.max())),
          'max_swing_force_N':float(np.abs(np.stack((fx,fy,fz))[:,swing]).max()) if swing.any() else None,
          'max_swing_moment_Nm':float(np.abs(np.stack((mx,my,mz))[:,swing]).max()) if swing.any() else None}
    if 'controller_ms' in c:
        metrics.update(controller_p95_ms=float(np.percentile(c.controller_ms,95)),controller_overruns=int((c.controller_ms>args.control_dt*1000).sum()))
    (out/'plot_metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding='utf-8')
    print('Results:',out)


if __name__=='__main__':
    main()
