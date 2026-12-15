"""Add true standing startup to main paper, preserving existing zero-hold runs.
Run from repo root: python add_startup_standing.py
Then: python -m "main paper.run" --variable --duration 18 --stand-time 1.2 --gui --out "main paper/results/variable_linear_stand"
"""
from pathlib import Path
import argparse

METHODS = '''    def configure_startup(self, stand_time):
        """Stand with both feet down; keep absolute command and local walking clocks."""
        stand_time = float(stand_time)
        ticks = round(stand_time / self.planning.dt)
        if not np.isfinite(stand_time) or stand_time < 0 or abs(ticks*self.planning.dt-stand_time)>1e-9:
            raise ValueError('stand-time must be a nonnegative multiple of control dt')
        if abs(float(self.data.time)) > 1e-9:
            raise ValueError('Configure startup before stepping physics')
        self._stand_time = ticks*self.planning.dt
        self._walking_profile = self.profile
        self._startup_transition_done = False
        self.profile = VelocityPreview(initial=self._walking_profile.initial,
            ramps=tuple((t+self._stand_time,d,v) for t,d,v in self._walking_profile.ramps))

    def _compute_startup_standing(self, state):
        """Reuse validated standing controller; no swing and no walking clock advance."""
        from .motion_planner import MotionPreview
        M = self.planning.preview_ticks
        m = M+1
        p0 = self.com_home.copy()
        feet0 = self.feet_home.copy()
        cmd = StandingCommand(p0, np.ones(2,dtype=bool), feet0)
        q,out,ff,inv,proj = self.compute(state,cmd)
        ref = standing_reference(state,p0,dt=self.dt,N=self.N,contact=cmd.contact)
        feet = np.tile(feet0,(m,1,1))
        fp = feet.copy(); fp[:,:,2] = self.planner.floor_z
        # Static ZMP target for the hold, NOT a solved LIPM prediction.
        # contact_pos retains MotionPreview's existing E-projection convention.
        z = np.tile(p0[:2],(m,1))
        p = MotionPreview(
            time=state.time+np.arange(m)*self.planning.dt,
            com_pos=np.tile(p0,(m,1)), com_vel=np.zeros((m,3)), com_acc=np.zeros((m,3)),
            zmp_ref=z.copy(), zmp=z.copy(), velocity_ref=np.zeros((m,2)),
            contact=np.ones((m,2),dtype=bool), feet_pos=feet, contact_pos=fp,
            feet_vel=np.zeros_like(feet), feet_acc=np.zeros_like(feet),
            landing=np.tile(feet0[1],(m,1)), stance=np.full(m,-1,dtype=int),
            step=np.full(m,-1,dtype=int),
            srbd_indices=np.arange(self.planning.srbd_steps+1)*self.planning.ticks(self.planning.srbd_dt),
            jerk=np.zeros((M,2)), jerk_substeps=np.zeros((M,self.planning.lipm_substeps,2)))
        return WalkingOutput(q,p,ref,out,ff,inv,cmd,proj,np.zeros(2),self.lookahead)

'''

def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Expected exactly one source anchor: '+repr(old[:160]))
    return s.replace(old,new,1)


def patch_controller(s):
    s=once(s,'from dataclasses import dataclass\n','from dataclasses import dataclass, replace\n')
    s=once(s,'from .srbd_mpc import SRBDConfig, reference_from_preview','from .srbd_mpc import SRBDConfig, reference_from_preview, standing_reference')
    s=once(s,'    def compute_walking(self,state):\n        p=self.planner.advance(self.profile)\n',METHODS+'''    def compute_walking(self,state):
        hold = getattr(self,'_stand_time',0.)
        if hold > 0 and state.time < hold-1e-8:
            return self._compute_startup_standing(state)
        if hold > 0:
            if not self._startup_transition_done:
                # Re-anchor at settled state, without resetting MuJoCo or actuator.
                self.planner.reset(state.com_pos,state.feet_pos,self._walking_profile,com_vel=state.com_vel)
                self._startup_transition_done = True
            p=self.planner.advance(self._walking_profile)
            # Local planner clock -> absolute simulation clock for SRBD and CSV.
            p=replace(p,time=p.time+hold)
        else:
            p=self.planner.advance(self.profile)
''')
    return s


def patch_runner(s):
    s=once(s,'    dt=float(m.opt.timestep); n=round(cfg.dt/dt); K=round(args.duration/cfg.dt)', '''    if args.stand_time > 0:
        c.configure_startup(args.stand_time)
    dt=float(m.opt.timestep); n=round(cfg.dt/dt); K=round(args.duration/cfg.dt)''')
    s=once(s,"    ctl=[]; phy=[]; stop='completed'; qprev=", "    if args.stand_time > 0: stem+=f'_stand{args.stand_time:g}s'\n    if args.variable: stem+='_variable'\n    ctl=[]; phy=[]; stop='completed'; qprev=")
    s=once(s,"'tick':k,'step':int(p.step[0])", "'tick':k,'mode':'standing' if p.step[0]<0 else 'walking','step':int(p.step[0])")
    s=once(s,"row={'t_start_s':t0,'t_end_s':float(d.time),'step':", "row={'t_start_s':t0,'t_end_s':float(d.time),'mode':'standing' if p.step[0]<0 else 'walking','step':")
    s=once(s,"    summary['command_profile']='variable_20_60_40' if args.variable else 'constant_target'", "    summary['command_profile']='variable_20_60_40' if args.variable else 'constant_target'\n    summary['stand_time_s']=args.stand_time\n    summary['velocity_ramp']='linear'\n    summary['command_ramps']=list(c.profile.ramps)")
    s=once(s,"dsp=plan.all(axis=1); ssp=plan.sum(axis=1)==1; both=actual.all(axis=1); tail=(tp>=1-1e-8)&(tp<6-1e-8)","walking=tp>=args.stand_time-1e-8; dsp=plan.all(axis=1)&walking; ssp=(plan.sum(axis=1)==1)&walking; both=actual.all(axis=1); tail=(tp>=args.stand_time+1-1e-8)&(tp<args.stand_time+6-1e-8)")
    s=once(s,"    for k in range(0,len(err)-b+1,b): blocks.append(float(np.mean(err[k:k+b])))", "    walk_err=err[get(ctl,'t_start_s')>=args.stand_time-1e-8]\n    for k in range(0,len(walk_err)-b+1,b): blocks.append(float(np.mean(walk_err[k:k+b])))")
    s=once(s,"    print(f'Control {cfg.dt*1000:g} ms", "    require(np.isfinite(args.stand_time) and 0<=args.stand_time<args.duration and abs(round(args.stand_time/cfg.dt)*cfg.dt-args.stand_time)<1e-9,'Invalid stand-time (must align to dt and be less than duration)')\n    print(f'Control {cfg.dt*1000:g} ms")
    s=once(s,"p.add_argument('--variable',action='store_true',help='0.02 -> 0.06 -> 0.04 m/s at 0,6,12 s'); args=p.parse_args()", "p.add_argument('--variable',action='store_true',help='0.02 -> 0.06 -> 0.04 m/s at walking time 0,6,12 s'); p.add_argument('--stand-time',type=float,default=0.,help='Initial standing duration before gait starts [s]'); args=p.parse_args()")
    return s


def patch_velocity(s):
    old1='out+=(new-old)*s**3*(10+s*(-15+6*s)); old=new'
    old2='r=dur*s**4*(2.5+s*(-3+s))+np.maximum(x-dur,0.)'
    new1='out+=(new-old)*s; old=new'
    new2='r=0.5*dur*s**2+np.maximum(x-dur,0.)'
    # Recognize equivalent formatting of the previously delivered linear file.
    compact=lambda v: ''.join(v.split())
    if compact(new1) in compact(s) and any(compact(v) in compact(s) for v in (new2,new2.replace("0.5", ".5"))):
        return s
    s=once(s,old1,new1); s=once(s,old2,new2)
    return s.replace('exact quintic ramp integration','exact linear ramp integration')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path.cwd())
    ap.add_argument('--check',action='store_true',help='Validate source anchors without writing')
    args=ap.parse_args(); folder=args.repo/'main paper'
    changes={}
    for name,fn in [('walking_controller.py',patch_controller),('test_walking_controller.py',patch_runner),('velocity_preview.py',patch_velocity)]:
        p=folder/name; old=p.read_text(encoding='utf-8'); new=fn(old)
        compile(new,str(p),'exec')
        if new!=old: changes[p]=(old,new)
    for p in changes:
        if p.with_suffix(p.suffix+'.before_startup').exists():
            raise FileExistsError('Backup already exists: '+str(p))
    if args.check:
        print('[PASS] source anchors and syntax; no files changed'); return
    for p,(old,new) in changes.items():
        p.with_suffix(p.suffix+'.before_startup').write_text(old,encoding='utf-8')
        p.write_text(new,encoding='utf-8')
        print('Updated:',p)
    print('[PASS] backups created; run the 18 s scenario with --stand-time 1.2')

if __name__=='__main__': main()
