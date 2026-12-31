"""Replay recorded no-load STS3215 step commands in BAM 1.2.0/MuJoCo."""
import argparse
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
    raise RuntimeError(f"Expected BAM 1.2.0; loaded {dist.version} from {bam.__file__}")

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", default="servo_09_step_20261231_094352")
parser.add_argument("--match", default=None)
parser.add_argument("--voltage", choices=["measured", "median"], default="measured")
parser.add_argument("--delay-ms", type=float, default=5.0,
                    help="V8 nominal command delay (not fitted)")
args = parser.parse_args()
if args.delay_ms < 0 or not math.isfinite(args.delay_ms):
    raise ValueError("Invalid delay")
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
prefix = args.prefix
command = np.genfromtxt(DATA / f"{prefix}_commands.csv", delimiter=",", names=True)
feedback = np.genfromtxt(DATA / f"{prefix}_feedback.csv", delimiter=",", names=True)
servo, timestamp = prefix.split("_step_", 1)
if args.match:
    match_path = DATA / args.match
else:
    candidates = sorted(p for p in DATA.glob(f"{servo}_matched_*.json")
                        if p.stem.rsplit("_matched_", 1)[1] <= timestamp)
    if not candidates:
        raise RuntimeError("No matching configuration recorded before the step test")
    match_path = candidates[-1]
config = json.loads(match_path.read_text(encoding="utf-8"))
assert config["servo_id"] == int(servo.split("_")[-1])
assert config["after"]["kd"] == 0 and config["after"]["ki"] == 0
assert config["after"]["mode"] == 0
ct = command["t_s"]
cq = command["q_ref_rad"]
ft = feedback["t_s"]
fv = feedback["voltage_V"]
fq = feedback["q_rad"]
fdq = feedback["speed_raw"] * (2 * np.pi / 4096)
for a in (ct, cq, ft, fv, fq, fdq):
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite data")
if len(ct) < 2 or len(ft) < 2 or np.any(np.diff(ct) <= 0) or np.any(np.diff(ft) <= 0):
    raise ValueError("Invalid timestamps")

DT = 0.0005
delay = args.delay_ms / 1000
m5 = load_model(motor_name="feetech_sts3215_7_4V", model="m5")
m5.actuator.kp = float(config["m5"]["kp"])
m5.actuator.vin = float(fv[0])
m5.actuator.profile_acceleration = float(config["m5"]["profile_acceleration"])
assert np.isclose(m5.max_velocity.value, config["m5"]["identified_max_velocity"])
# Minimal numerical inertia; BAM inserts the identified motor armature itself.
xml = """
<mujoco model="unloaded_sts3215">
  <compiler angle="radian"/>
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
mj = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(mj)
d.qpos[0] = fq[0]
d.qvel[0] = fdq[0]
mujoco.mj_forward(mj, d)
controller = MujocoController(m5, "shaft_motor", mj, d)
controller.reset()
assert np.isclose(mj.dof_armature[0], m5.actuator.get_extra_inertia())
controller.torque_enable = True

# Hold the most recent recorded command and measured supply voltage.
n = math.ceil(ft[-1] / DT)
t = np.arange(n+1) * DT
q = np.empty(n+1)
dq = np.empty(n+1)
q[0], dq[0] = d.qpos[0], d.qvel[0]
cmd_indices = np.clip(np.searchsorted(ct, t[:-1] - delay, side="right") - 1, 0, len(ct)-1)
vol_indices = np.clip(np.searchsorted(ft, t[:-1], side="right") - 1, 0, len(ft)-1)
median_v = float(np.median(fv))
for k in range(n):
    m5.actuator.vin = float(fv[vol_indices[k]]) if args.voltage == "measured" else median_v
    controller.set_q_target("shaft_motor", float(cq[cmd_indices[k]]))
    controller.update()  # exactly once per physics step
    mujoco.mj_step(mj, d)
    q[k+1], dq[k+1] = d.qpos[0], d.qvel[0]
    if not np.isfinite(q[k+1] + dq[k+1]):
        raise RuntimeError(f"Simulation diverged at {t[k]:.6f} s")

# Compare on the actual feedback timestamps (no fitting or time alignment).
qs = np.interp(ft, t, q)
dqs = np.interp(ft, t, dq)
err_q = np.rad2deg(qs - fq)
err_dq = dqs - fdq
rmse_q = float(np.sqrt(np.mean(err_q**2)))
rmse_dq = float(np.sqrt(np.mean(err_dq**2)))
tag = f"{prefix}_m5_{args.voltage}_delay{args.delay_ms:g}ms"
out_csv = OUT / f"{tag}.csv"
np.savetxt(out_csv, np.column_stack([ft, feedback["q_ref_rad"], fq, qs, fdq, dqs,
    fv, np.full_like(fv, median_v) if args.voltage == "median" else fv,
    err_q, err_dq]), delimiter=",", comments="",
    header="t_s,q_ref_rad,q_real_rad,q_m5_rad,dq_real_rad_s,dq_m5_rad_s,voltage_meas_V,voltage_mode_V,error_deg,error_velocity_rad_s")
summary = dict(bam_version=dist.version, mujoco_version=mujoco.__version__,
               matched_config=match_path.name, voltage_mode=args.voltage,
               voltage_median_V=median_v, command_delay_ms=args.delay_ms,
               physics_dt=DT, feedback_samples=len(ft),
               kp=float(m5.actuator.kp), profile_acceleration_rad_s2=float(m5.actuator.profile_acceleration),
               identified_max_velocity_rad_s=float(m5.max_velocity.value),
               identified_armature_kg_m2=float(mj.dof_armature[0]),
               position_rmse_deg=rmse_q, velocity_rmse_rad_s=rmse_dq,
               max_abs_position_error_deg=float(np.max(np.abs(err_q))))
(OUT / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(3, 1, figsize=(12, 7.8), sharex=True, gridspec_kw={"height_ratios": [2, 1.25, 1]})
ax[0].step(ct, np.rad2deg(cq), where="post", color="#6e7782", lw=1.4, ls="--", label="Command")
ax[0].plot(ft, np.rad2deg(fq), color="#215F91", lw=1.8, label="Measured")
ax[0].plot(ft, np.rad2deg(qs), color="#D66A22", lw=1.5, label="M5")
ax[0].legend(loc="upper right", ncol=3, frameon=False)
ax[0].set_ylabel("Angle (deg)")
ax[1].plot(ft, fdq, color="#215F91", lw=1.4, label="Measured")
ax[1].plot(ft, dqs, color="#D66A22", lw=1.4, label="M5")
ax[1].set_ylabel("Velocity (rad/s)")
ax[2].plot(ft, err_q, color="#7954A1", lw=1.5)
ax[2].axhline(0, color="#808080", lw=.7)
ax[2].set_ylabel("M5 - measured (deg)")
ax[2].set_xlabel("Time (s)")
for a in ax:
    a.grid(True, color="#DCE2E8", alpha=.8)
    a.set_xlim(0, ft[-1])
fig.suptitle(f"STS3215 no-load: measured vs BAM M5\nVoltage: {args.voltage} | delay {args.delay_ms:g} ms | angle RMSE {rmse_q:.2f} deg",
             fontsize=15)
fig.tight_layout()
fig.savefig(OUT / f"{tag}.png", dpi=200)
plt.close(fig)
print("Saved:", out_csv)