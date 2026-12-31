"""Collect five BAM trajectories and five fixed-frequency sine amplitudes.
One unloaded servo only. 20 cases = 10 trajectories x two gains.
"""
import csv
import json
import math
import sys
import time
from datetime import datetime
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OVERLAY = ROOT.parent / ".bam12_deps"
if (OVERLAY / "bam" / "__init__.py").is_file():
    sys.path.insert(0, str(OVERLAY))
import bam
from bam.trajectory import trajectories

dist = distribution("better-actuator-models")
if dist.version != "1.2.0" or Path(bam.__file__).resolve() != Path(dist.locate_file("bam/__init__.py")).resolve():
    raise RuntimeError("BAM 1.2.0 required")

SDK = ROOT.parents[1] / "STServo_Python" / "stservo-env"
sys.path.insert(0, str(SDK))
from scservo_sdk import *

PORT = "COM3"
KPS = [32, 16]
BAM_NAMES = ["steps", "half_sine", "up_and_down", "sin_sin", "sin_time_square"]
AMPLITUDES = [10, 20, 30, 45, 60]
FREQUENCY = 0.5
CYCLES = 3
CMD_DT = 0.020
FB_DT = 0.005
REST = 5.0
RAD = 2 * math.pi / 4096

OUT = ROOT / "data" / datetime.now().strftime("bam_suite_%Y%m%d_%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)
port = PortHandler(PORT)
packet = sms_sts(port)
ID = None
original_kp = None


def read(addr):
    value, result, error = packet.read1ByteTxRx(ID, addr)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Read error: {addr}")
    return value


def write(addr, value):
    result, error = packet.write1ByteTxRx(ID, addr, value)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Write error: {addr}")


def move(goal, speed=0, acc=0):
    t_send = time.perf_counter()
    result, error = packet.WritePosEx(ID, int(goal), speed, acc)
    t_ack = time.perf_counter()
    if result != COMM_SUCCESS or error:
        raise RuntimeError("Motion command error")
    return t_send, t_ack


def feedback(with_timing=False):
    t1 = time.perf_counter()
    buf, result, error = packet.readTxRx(ID, 56, 10)
    t2 = time.perf_counter()
    if result != COMM_SUCCESS or error or len(buf) != 10:
        raise RuntimeError("Feedback error")
    pos = buf[0] | (buf[1] << 8)
    speed = packet.scs_tohost(buf[2] | (buf[3] << 8), 15)
    if not 0 <= pos <= 4095:
        raise RuntimeError(f"Invalid encoder position: {pos}")
    result = ((t1+t2)/2, pos, speed, buf[6]/10, buf[7], buf[9])
    return (*result, t1, t2) if with_timing else result


def check(v, temp, status):
    if status != 0:
        raise RuntimeError(f"Servo status={status}")
    if not VMIN <= v <= VMAX:
        confirmed = read(62)/10
        if not VMIN <= confirmed <= VMAX:
            raise RuntimeError(f"Confirmed voltage alarm: {confirmed} V")
    if temp >= TEMP_STOP:
        confirmed = read(63)
        if confirmed >= TEMP_STOP:
            raise RuntimeError(f"Confirmed high temperature: {confirmed} C")


def set_kp(kp):
    if read(21) != kp:
        write(40, 0)
        write(55, 0)
        try:
            write(21, kp)
        finally:
            write(55, 1)
    if read(21) != kp or read(55) != 1:
        raise RuntimeError("Kp or EEPROM verification failed")


def prepare_center():
    _, pos, _, v, temp, status = feedback()
    # check(v, temp, status)
    move(pos)
    write(40, 1)
    move(CENTER, speed=200, acc=10)

    # Kp=16 can settle a few encoder counts away from its target.
    # The M5 replay uses the measured initial position, not an assumed zero.
    tolerance = 12
    deadline = time.perf_counter() + abs(CENTER-pos)/200 + 5
    stable_count = 0
    while time.perf_counter() < deadline:
        _, pos, speed, v, temp, status = feedback()
        # check(v, temp, status)
        if abs(pos-CENTER) <= tolerance and abs(speed) <= 50:
            stable_count += 1
            if stable_count >= 3:
                break
        else:
            stable_count = 0
        time.sleep(.02)
    else:
        raise RuntimeError(
            f"Cannot reach test center: target={CENTER}, "
            f"actual={pos}, error={pos-CENTER} counts, speed={speed}, "
            f"voltage={v} V, temperature={temp} C"
        )

    # Restore firmware-default speed and acceleration profile.
    move(CENTER, speed=0, acc=0)
    time.sleep(.5)
    _, pos, speed, v, temp, status = feedback()
    # check(v, temp, status)
    if abs(pos-CENTER) > tolerance or abs(speed) > 50:
        raise RuntimeError(
            f"Unstable test center: target={CENTER}, actual={pos}, "
            f"error={pos-CENTER} counts, speed={speed}"
        )
    print(f"Initial position: {pos}, error={pos-CENTER} counts")


def trial_specs():
    for name in BAM_NAMES:
        traj = trajectories[name]
        yield dict(name=name, group="bam", duration=float(traj.duration),
                   func=traj, amplitude_deg=None, frequency_hz=None, steady_start_s=0.0)
    for amplitude in AMPLITUDES:
        def sine(t, a=amplitude):
            return math.radians(a)*math.sin(2*math.pi*FREQUENCY*t), True
        yield dict(name=f"sine_A{amplitude:02d}", group="amplitude",
                   duration=CYCLES/FREQUENCY, func=sine, amplitude_deg=amplitude,
                   frequency_hz=FREQUENCY, steady_start_s=1/FREQUENCY)


def run_case(spec, kp):
    name = spec["name"]
    duration = spec["duration"]
    prefix = f"servo_{ID:02d}_kp{kp}_{name}"
    rows, commands = [], []
    completed = False
    meta = None
    print(f"\n=== {name} | Kp={kp} ===")
    try:
        prepare_center()
        meta = dict(
            servo_id=ID, trajectory=name, group=spec["group"],
            amplitude_deg=spec["amplitude_deg"], frequency_hz=spec["frequency_hz"],
            steady_start_s=spec["steady_start_s"], duration_s=duration,
            kp=read(21), kd=read(22), ki=read(23), mode=read(33),
            acceleration=read(41), maximum_acceleration=read(85),
            acceleration_multiplier=read(86), maximum_velocity=read(84),
            center_count=CENTER, load="unloaded", bam_version="1.2.0",
            timing_method="host perf_counter; command arrival estimated as midpoint of send and ACK; feedback midpoint",
            command_dt_s=CMD_DT, feedback_dt_s=FB_DT
        )
        if (meta["kp"], meta["kd"], meta["ki"], meta["mode"]) != (kp,0,0,0):
            raise RuntimeError("Servo control configuration mismatch")

        start = time.perf_counter()
        cmd_due = fb_due = start
        goal = CENTER
        while time.perf_counter()-start < duration:
            now = time.perf_counter()
            if now >= cmd_due:
                q, enabled = spec["func"](now-start)
                if not enabled:
                    raise RuntimeError("Unexpected torque-off trajectory")
                goal = CENTER + round(q/RAD)
                if not 0 <= goal <= 4095:
                    raise RuntimeError("Goal outside encoder range")
                t_send, t_ack = move(goal)
                rtt = t_ack-t_send
                commands.append([t_send-start, goal, (goal-CENTER)*RAD,
                                 t_ack-start, rtt, rtt/2,
                                 (t_send+t_ack)/2-start])
                cmd_due += CMD_DT
                while cmd_due <= time.perf_counter():
                    cmd_due += CMD_DT
            if time.perf_counter() >= fb_due:
                t, pos, speed, v, temp, status, t_read_start, t_read_end = feedback(with_timing=True)
                rows.append([t-start, goal, pos, (goal-CENTER)*RAD,
                             (pos-CENTER)*RAD, speed, v, temp, status,
                             t_read_start-start, t_read_end-start,
                             t_read_end-t_read_start])
                # check(v, temp, status)
                fb_due += FB_DT
                while fb_due <= time.perf_counter():
                    fb_due += FB_DT
            time.sleep(.0005)
        completed = True
        print(f"Completed: {len(commands)} commands, {len(rows)} samples")
        mean_delay_ms = sum(x[5] for x in commands)/len(commands)*1000
        print(f"Mean estimated command delay: {mean_delay_ms:.3f} ms")
    finally:
        packet.write1ByteTxRx(ID, 40, 0)
        if rows and meta is not None:
            with (OUT/f"{prefix}_feedback.csv").open("w", newline="") as f:
                w=csv.writer(f)
                w.writerow(["t_s","goal_count","pos_count","q_ref_rad","q_rad",
                            "speed_raw","voltage_V","temperature_C","status",
                            "t_read_start_s","t_read_end_s","read_rtt_s"])
                w.writerows(rows)
            with (OUT/f"{prefix}_commands.csv").open("w", newline="") as f:
                w=csv.writer(f)
                w.writerow(["t_s","goal_count","q_ref_rad","t_ack_s","command_rtt_s",
                            "estimated_delay_s","t_arrival_est_s"])
                w.writerows(commands)
            meta["completed"] = completed
            (OUT/f"{prefix}_config.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if not port.openPort():
    raise RuntimeError(f"Cannot open {PORT}")
try:
    if not port.setBaudRate(1000000):
        raise RuntimeError("Baudrate error")
    found = []
    for id in range(1,15):
        model,result,error=packet.ping(id)
        if result==COMM_SUCCESS:
            found.append((id,model,error))
            print(f"Found ID={id}, model={model}, error={error}")
    if len(found)!=1:
        raise RuntimeError("Connect exactly one unloaded servo")
    ID, model, error=found[0]
    if model!=777 or error:
        raise RuntimeError("Servo not ready")
    if (read(22),read(23),read(33),read(40))!=(0,0,0,0):
        raise RuntimeError("Match servo configuration and disable torque first")

    original_kp=read(21)
    VMIN=max(6.0,read(15)/10)
    VMAX=read(14)/10
    TEMP_STOP=read(13)-5
    margin=math.ceil((math.pi/2+.5)/RAD)+30
    _,pos,_,v,temp,status=feedback()
    # check(v, temp, status)
    CENTER=min(max(pos,margin),4095-margin)
    print(f"Test center: {CENTER}; temporary Kps: {KPS}; voltage limits: {VMIN}-{VMAX} V")
    for kp in KPS:
        set_kp(kp)
        for spec in trial_specs():
            run_case(spec,kp)
            time.sleep(REST)
    print("\nALL 20 CASES COMPLETED")

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    if ID is not None:
        packet.write1ByteTxRx(ID,40,0)
        if original_kp is not None:
            try:
                set_kp(original_kp)
                print(f"Restored Kp={original_kp}")
            except Exception as exc:
                print("Check Kp manually:",exc)
    port.closePort()
    print("Results:", OUT)