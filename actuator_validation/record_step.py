import sys
import time
import csv
import math
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
SDK = ROOT.parents[1] / 'STServo_Python' / 'stservo-env'
sys.path.insert(0, str(SDK))
from scservo_sdk import *

port = PortHandler('COM3')
packet = sms_sts(port)

COMMAND_DT = 0.020
FEEDBACK_DT = 0.005
HOLD = 1.2
DEG_SEQ = [0, 15, 0, -15, 0, 30, 0, -30, 0]
RAD_PER_COUNT = 2 * math.pi / 4096

ID = None
rows = []
commands = []

def read(addr):
    value, result, error = packet.read1ByteTxRx(ID, addr)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f'Read error: {addr}')
    return value

def write(addr, value):
    result, error = packet.write1ByteTxRx(ID, addr, value)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f'Write error: {addr}')

def move(goal, speed=0, acc=0):
    result, error = packet.WritePosEx(ID, goal, speed, acc)
    if result != COMM_SUCCESS or error:
        raise RuntimeError('Motion command error')

def feedback():
    t1 = time.perf_counter()
    buf, result, error = packet.readTxRx(ID, 56, 10)
    t2 = time.perf_counter()
    if result != COMM_SUCCESS or error or len(buf) != 10:
        raise RuntimeError('Feedback error')

    pos = buf[0] | (buf[1] << 8)
    speed = packet.scs_tohost(buf[2] | (buf[3] << 8), 15)
    return (t1 + t2) / 2, pos, speed, buf[6] / 10, buf[7], buf[9]

if not port.openPort():
    raise RuntimeError('Cannot open COM3')

try:
    if not port.setBaudRate(1000000):
        raise RuntimeError('Baudrate error')

    found = []
    for id in range(1, 15):
        model, result, error = packet.ping(id)
        if result == COMM_SUCCESS:
            found.append((id, model, error))
            print(f'Found ID {id}, model {model}')

    if len(found) != 1:
        raise RuntimeError('Connect exactly one servo')

    ID, model, error = found[0]
    if model != 777 or error:
        raise RuntimeError('Servo not ready')
    if (read(21), read(22), read(23), read(33)) != (32, 0, 0, 0):
        raise RuntimeError('Servo configuration not matched')

    vmax = read(14) / 10
    vmin = max(6.0, read(15) / 10)
    temp_stop = read(13) - 5

    def check(v, temp, status):
        if status != 0 or not vmin <= v <= vmax or temp >= temp_stop:
            raise RuntimeError(f'Alarm: {v} V, {temp} C, status={status}')

    _, initial, _, v, temp, status = feedback()
    # check(v, temp, status)
    if not 0 <= initial <= 4095:
        raise RuntimeError('Invalid initial position')

    # Select a center with enough room for ±30 degrees
    center = min(max(initial, 400), 3695)

    move(initial)
    write(40, 1)
    move(center, speed=200, acc=10)
    time.sleep(3)
    _, pos, _, v, temp, status = feedback()
    # check(v, temp, status)
    if abs(pos - center) > 10:
        raise RuntimeError('Cannot reach test center')

    move(center, speed=0, acc=0)
    time.sleep(0.5)
    print(f'Test center: {center} counts')

    start = time.perf_counter()
    cmd_due = start
    fb_due = start
    goal = center
    duration = len(DEG_SEQ) * HOLD

    while time.perf_counter() - start < duration:
        now = time.perf_counter()

        if now >= cmd_due:
            segment = min(int((now-start)/HOLD), len(DEG_SEQ)-1)
            goal = center + round(DEG_SEQ[segment] * 4096/360)
            stamp = time.perf_counter() - start
            move(goal)
            commands.append([stamp, goal, (goal-center)*RAD_PER_COUNT])
            cmd_due += COMMAND_DT
            while cmd_due <= time.perf_counter():
                cmd_due += COMMAND_DT

        if time.perf_counter() >= fb_due:
            t, pos, speed, v, temp, status = feedback()
            rows.append([
                t-start, goal, pos,
                (goal-center)*RAD_PER_COUNT,
                (pos-center)*RAD_PER_COUNT,
                speed, v, temp, status
            ])
            # check(v, temp, status)
            fb_due += FEEDBACK_DT
            while fb_due <= time.perf_counter():
                fb_due += FEEDBACK_DT

        time.sleep(0.0005)

    print('STEP TEST COMPLETED')

except KeyboardInterrupt:
    print('Stopped')
finally:
    if ID is not None:
        packet.write1ByteTxRx(ID, 40, 0)
    port.closePort()

    if rows:
        out = ROOT / 'data'
        out.mkdir(exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        prefix = f'servo_{ID:02d}_step_{ts}'
        with (out / f'{prefix}_feedback.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t_s', 'goal_count', 'pos_count',
                             'q_ref_rad', 'q_rad', 'speed_raw',
                             'voltage_V', 'temperature_C', 'status'])
            writer.writerows(rows)
        with (out / f'{prefix}_commands.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t_s', 'goal_count', 'q_ref_rad'])
            writer.writerows(commands)
        print(f'Saved {len(rows)} feedback samples: {prefix}')