"""Replay one no-load data suite with BAM 1.2.0 and MuJoCo.
Supports old 10-case BAM suites and combined 20-case BAM+amplitude suites.
No parameter identification, optimization, or fitted time shift.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from importlib.metadata import distribution

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT.parent / ".bam12_deps"
if (OVERLAY / "bam" / "__init__.py").is_file():
    sys.path.insert(0, str(OVERLAY))
import bam
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bam.model import load_model
from bam.mujoco import MujocoController

dist = distribution("better-actuator-models")
if dist.version != "1.2.0" or Path(bam.__file__).resolve() != Path(dist.locate_file("bam/__init__.py")).resolve():
    raise RuntimeError("BAM 1.2.0 required")
parser=argparse.ArgumentParser()
parser.add_argument("--suite",default=None,help="Folder name under actuator_validation/data")
parser.add_argument("--voltage",choices=["both","measured","median"],default="both")
parser.add_argument("--delay-mode",choices=["estimated","fixed"],default="estimated",
                    help="Default: per-command RTT/2 timestamps; fixed is a reference comparison")
parser.add_argument("--delay-ms",type=float,default=5.0,help="Only used with --delay-mode fixed")
args=parser.parse_args()
if args.delay_ms<0 or not math.isfinite(args.delay_ms):
    raise ValueError("Invalid delay")
DT=.0005
FIXED_DELAY=args.delay_ms/1000
RAD=2*np.pi/4096
KPS=[32,16]
BAM_NAMES=["steps","half_sine","up_and_down","sin_sin","sin_time_square"]
AMP_NAMES=[f"sine_A{a:02d}" for a in [10,20,30,45,60]]
DATA=ROOT/"data"
if args.suite:
    SUITE=DATA/args.suite
else:
    suites=sorted(p for p in DATA.glob("bam_suite_*") if p.is_dir())
    if not suites:
        raise RuntimeError("No BAM dataset found")
    SUITE=suites[-1]
if not SUITE.is_dir():
    raise RuntimeError(f"Dataset folder not found: {SUITE}")
delay_tag = "delay_estimated" if args.delay_mode=="estimated" else f"delay_fixed{args.delay_ms:g}ms"
OUT=ROOT/"results"/f"{SUITE.name}_{delay_tag}"
OUT.mkdir(parents=True,exist_ok=True)
MODE_LIST=["measured","median"] if args.voltage=="both" else [args.voltage]

XML="""
<mujoco model="unloaded_sts3215">
  <option timestep="0.0005" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="shaft">
      <inertial pos="0 0 0" mass="0.000001" diaginertia="1e-9 1e-9 1e-9"/>
      <joint name="shaft_joint" type="hinge" axis="0 0 1"
             damping="0" frictionloss="0" armature="0"/>
    </body>
  </worldbody>
  <actuator><motor name="shaft_motor" joint="shaft_joint" gear="1"/></actuator>
</mujoco>
"""

def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))

def timing_and_arrival(c,f):
    ct=c["t_s"]
    command_fields=set(c.dtype.names or ())
    feedback_fields=set(f.dtype.names or ())
    has_timing={"t_ack_s","command_rtt_s","estimated_delay_s","t_arrival_est_s"} <= command_fields
    if has_timing:
        send=ct
        ack=c["t_ack_s"]
        rtt=ack-send
        estimate=rtt/2
        midpoint=(send+ack)/2
        if not all(np.all(np.isfinite(x)) for x in (send,ack,rtt,midpoint)) or np.any(rtt<0):
            raise RuntimeError("Invalid command timing data")
        for got,wanted in [(c["command_rtt_s"],rtt),(c["estimated_delay_s"],estimate),
                           (c["t_arrival_est_s"],midpoint)]:
            if not np.allclose(got,wanted,atol=1e-7,rtol=0):
                raise RuntimeError("Command timing columns disagree")
    else:
        rtt=estimate=midpoint=None

    if args.delay_mode=="estimated":
        if not has_timing:
            raise RuntimeError("No RTT timing columns. Record with updated record_step.py, or choose --delay-mode fixed")
        arrival=midpoint
    else:
        arrival=ct+FIXED_DELAY
    if np.any(np.diff(arrival)<=0):
        raise RuntimeError("Non-monotonic estimated command arrival times")

    read_rtt=None
    if {"t_read_start_s","t_read_end_s","read_rtt_s"} <= feedback_fields:
        read_rtt=f["t_read_end_s"]-f["t_read_start_s"]
        if not np.all(np.isfinite(read_rtt)) or np.any(read_rtt<0):
            raise RuntimeError("Invalid feedback read RTT")
        if not np.allclose(f["read_rtt_s"],read_rtt,atol=1e-7,rtol=0):
            raise RuntimeError("Feedback RTT column disagrees")
        if not np.allclose(f["t_s"],(f["t_read_start_s"]+f["t_read_end_s"])/2,atol=1e-7,rtol=0):
            raise RuntimeError("Feedback timestamp midpoint disagrees")

    def percentile_ms(x,p):
        return float(np.percentile(x,p)*1000) if x is not None else None

    stats=dict(delay_mode=args.delay_mode,
               applied_delay_median_ms=percentile_ms(arrival-ct,50),
               applied_delay_p95_ms=percentile_ms(arrival-ct,95),
               command_rtt_median_ms=percentile_ms(rtt,50),
               command_rtt_p95_ms=percentile_ms(rtt,95),
               estimated_oneway_median_ms=percentile_ms(estimate,50),
               estimated_oneway_p95_ms=percentile_ms(estimate,95),
               estimated_oneway_max_ms=percentile_ms(estimate,100),
               feedback_rtt_median_ms=percentile_ms(read_rtt,50),
               feedback_rtt_p95_ms=percentile_ms(read_rtt,95),
               command_count=len(c),feedback_count=len(f))
    return arrival,stats


def simulate(meta,c,f,mode):
    ct=c["t_s"]; cq=c["q_ref_rad"]
    ft=f["t_s"]; fq=f["q_rad"]; fdq=f["speed_raw"]*RAD; fv=f["voltage_V"]
    if not all(np.all(np.isfinite(x)) for x in [ct,cq,ft,fq,fdq,fv]):
        raise RuntimeError("Non-finite data")
    if len(ct)<2 or len(ft)<2 or np.any(np.diff(ct)<=0) or np.any(np.diff(ft)<=0):
        raise RuntimeError("Invalid timestamps")
    if np.any(f["status"]!=0):
        raise RuntimeError("Servo alarm in dataset")

    arrival,timing=timing_and_arrival(c,f)
    median_v=float(np.median(fv))
    m5=load_model(motor_name="feetech_sts3215_7_4V",model="m5")
    m5.actuator.kp=float(meta["kp"])
    m5.actuator.vin=float(fv[0])
    m5.actuator.profile_acceleration=float(m5.actuator.register_acceleration(
        meta["acceleration"],meta["maximum_acceleration"],meta["acceleration_multiplier"]))
    m=mujoco.MjModel.from_xml_string(XML)
    d=mujoco.MjData(m)
    d.qpos[0]=fq[0]; d.qvel[0]=fdq[0]
    mujoco.mj_forward(m,d)
    ctrl=MujocoController(m5,"shaft_motor",m,d)
    ctrl.reset()
    ctrl.torque_enable=True
    if not np.isclose(m.dof_armature[0],m5.actuator.get_extra_inertia()):
        raise RuntimeError("BAM armature mismatch")

    n=math.ceil(ft[-1]/DT)
    t=np.arange(n+1)*DT
    q=np.empty(n+1); dq=np.empty(n+1)
    q[0]=d.qpos[0]; dq[0]=d.qvel[0]
    # Apply each command at its estimated arrival; do not add the original 5 ms again.
    ci=np.searchsorted(arrival,t[:-1],side="right")-1
    vi=np.clip(np.searchsorted(ft,t[:-1],side="right")-1,0,len(ft)-1)
    for k in range(n):
        m5.actuator.vin=float(fv[vi[k]]) if mode=="measured" else median_v
        ctrl.set_q_target("shaft_motor",float(cq[ci[k]]) if ci[k]>=0 else 0.0)
        ctrl.update()
        mujoco.mj_step(m,d)
        q[k+1]=d.qpos[0]; dq[k+1]=d.qvel[0]
        if not np.isfinite(q[k+1]+dq[k+1]):
            raise RuntimeError(f"Simulation diverged at {t[k]} s")

    qs=np.interp(ft,t,q);dqs=np.interp(ft,t,dq)
    eq=np.rad2deg(qs-fq);ev=dqs-fdq
    steady_start=float(meta.get("steady_start_s",0))
    mask=ft>=steady_start
    if not mask.any():
        raise RuntimeError("No steady evaluation samples")
    amp=meta.get("amplitude_deg")
    stats=dict(kp=meta["kp"],trajectory=meta["trajectory"],group=meta.get("group","bam"),
               amplitude_deg=amp,frequency_hz=meta.get("frequency_hz"),
               voltage_mode=mode,median_voltage_V=median_v,
               physics_dt_s=DT,
               profile_acceleration_rad_s2=float(m5.actuator.profile_acceleration),
               identified_max_velocity_rad_s=float(m5.max_velocity.value),
               identified_armature_kg_m2=float(m.dof_armature[0]),
               rmse_angle_deg=rmse(eq),rmse_velocity_rad_s=rmse(ev),
               max_angle_error_deg=float(np.max(abs(eq))),
               steady_start_s=steady_start,steady_rmse_angle_deg=rmse(eq[mask]),
               steady_rmse_velocity_rad_s=rmse(ev[mask]),
               normalized_rmse_percent=100*rmse(eq[mask])/float(amp) if amp else None,
               samples=len(ft))
    stats.update(timing)
    return qs,dqs,stats

cases={}
for mf in SUITE.glob("*_config.json"):
    meta=json.loads(mf.read_text(encoding="utf-8"))
    if not meta.get("completed") or meta.get("load")!="unloaded":
        raise RuntimeError(f"Incomplete or loaded experiment: {mf.name}")
    if meta["kd"]!=0 or meta["ki"]!=0 or meta.get("mode",0)!=0:
        raise RuntimeError(f"Servo configuration mismatch: {mf.name}")
    key=(meta["kp"],meta["trajectory"])
    if key in cases:
        raise RuntimeError(f"Duplicate case {key}")
    cases[key]=(mf,meta)

has_amp=any(name in AMP_NAMES for _,name in cases)
names=BAM_NAMES+AMP_NAMES if has_amp else BAM_NAMES
expected={(kp,name) for kp in KPS for name in names}
if set(cases)!=expected:
    raise RuntimeError(f"Missing/unexpected cases: {expected-set(cases)} / {set(cases)-expected}")

summary=[]
timing_summary=[]
plots={}
for name in names:
    for kp in KPS:
        mf,meta=cases[kp,name]
        prefix=mf.name.replace("_config.json","")
        c=np.genfromtxt(SUITE/f"{prefix}_commands.csv",delimiter=",",names=True)
        f=np.genfromtxt(SUITE/f"{prefix}_feedback.csv",delimiter=",",names=True)
        for mode in MODE_LIST:
            qs,dqs,stats=simulate(meta,c,f,mode)
            summary.append(stats)
            if mode==MODE_LIST[0]:
                timing_summary.append({k:stats[k] for k in ("kp","trajectory","delay_mode","command_count","feedback_count","applied_delay_median_ms","applied_delay_p95_ms","command_rtt_median_ms","command_rtt_p95_ms","estimated_oneway_median_ms","estimated_oneway_p95_ms","estimated_oneway_max_ms","feedback_rtt_median_ms","feedback_rtt_p95_ms")})
                print(f"  Applied delay median: {stats['applied_delay_median_ms']:.3f} ms, p95: {stats['applied_delay_p95_ms']:.3f} ms")
            print(f"{prefix} | {mode} | angle RMSE {stats['rmse_angle_deg']:.3f} deg | velocity RMSE {stats['rmse_velocity_rad_s']:.3f}")
            np.savetxt(OUT/f"{prefix}_m5_{mode}.csv",
                np.column_stack([f["t_s"],f["q_ref_rad"],f["q_rad"],qs,f["speed_raw"]*RAD,dqs,f["voltage_V"]]),
                delimiter=",",comments="",header="t_s,q_ref_rad,q_real_rad,q_m5_rad,dq_real_rad_s,dq_m5_rad_s,voltage_V")
            if mode==("measured" if "measured" in MODE_LIST else "median"):
                plots[kp,name]=(c,f,qs,dqs,stats)

with (OUT/"summary.csv").open("w",newline="",encoding="utf-8") as file:
    w=csv.DictWriter(file,fieldnames=list(summary[0]))
    w.writeheader();w.writerows(summary)

with (OUT/"timing_summary.csv").open("w",newline="",encoding="utf-8") as file:
    w=csv.DictWriter(file,fieldnames=list(timing_summary[0]))
    w.writeheader();w.writerows(timing_summary)

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
groups=[("bam",BAM_NAMES)]
if has_amp: groups.append(("amplitude",AMP_NAMES))
for group,gnames in groups:
    for quantity in ("position","velocity"):
        fig,ax=plt.subplots(len(gnames),2,figsize=(12,11),sharex=True)
        for i,name in enumerate(gnames):
            for j,kp in enumerate(KPS):
                c,f,qs,dqs,s=plots[kp,name]
                a=ax[i,j]
                if quantity=="position":
                    a.step(c["t_s"],np.rad2deg(c["q_ref_rad"]),where="post",color="gray",ls="--",label="Command")
                    a.plot(f["t_s"],np.rad2deg(f["q_rad"]),color="#215F91",label="Real")
                    a.plot(f["t_s"],np.rad2deg(qs),color="#DB721F",label="M5")
                    a.set_ylabel("Angle (deg)")
                    a.set_title(f"{name} | Kp={kp} | RMSE {s['rmse_angle_deg']:.2f}°")
                else:
                    a.plot(f["t_s"],f["speed_raw"]*RAD,color="#215F91",label="Real")
                    a.plot(f["t_s"],dqs,color="#DB721F",label="M5")
                    a.set_ylabel("Velocity (rad/s)")
                    a.set_title(f"{name} | Kp={kp} | RMSE {s['rmse_velocity_rad_s']:.2f}")
                a.grid(True,alpha=.3)
                if i==len(gnames)-1:a.set_xlabel("Time (s)")
        ax[0,1].legend(loc="upper right",fontsize=8,frameon=False)
        fig.suptitle(f"No-load {group}: measured vs M5 | {quantity} | {args.delay_mode} delay",fontsize=15)
        fig.tight_layout()
        fig.savefig(OUT/f"{group}_{quantity}_comparison.png",dpi=180)
        plt.close(fig)

if has_amp:
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    primary_mode="measured" if "measured" in MODE_LIST else "median"
    for kp in KPS:
        selected=sorted([s for s in summary if s["group"]=="amplitude" and s["kp"]==kp and s["voltage_mode"]==primary_mode],key=lambda x:x["amplitude_deg"])
        a=[s["amplitude_deg"] for s in selected]
        axes[0].plot(a,[s["steady_rmse_angle_deg"] for s in selected],"o-",label=f"Kp={kp}")
        axes[1].plot(a,[s["normalized_rmse_percent"] for s in selected],"o-",label=f"Kp={kp}")
    for a in axes:
        a.set_xlabel("Sine amplitude (deg)");a.grid(True,alpha=.3);a.legend(frameon=False)
    axes[0].set_ylabel("Position RMSE (deg)")
    axes[1].set_ylabel("RMSE / amplitude (%)")
    fig.suptitle("Amplitude sweep at 0.5 Hz | Last two cycles")
    fig.tight_layout();fig.savefig(OUT/"amplitude_metrics.png",dpi=200);plt.close(fig)

print(f"\nALL {len(summary)} SIMULATIONS COMPLETED")
print("Results:",OUT)