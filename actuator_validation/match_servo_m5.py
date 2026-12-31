import sys
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from master_thesis.baseline.actuator_interface import ActuatorInterface
from bam.model import load_model

ActuatorInterface._validate_bam_version()
m5 = load_model(motor_name='feetech_sts3215_7_4V', model='m5')

SDK = ROOT.parents[1] / 'STServo_Python' / 'stservo-env'
sys.path.insert(0, str(SDK))
from scservo_sdk import *

port = PortHandler('COM3')
packet = sms_sts(port)

registers = {
    'kp': 21,
    'kd': 22,
    'ki': 23,
    'mode': 33,
    'torque_enable': 40,
    'acceleration': 41,
    'eeprom_lock': 55,
    'voltage': 62,
    'temperature': 63,
    'status': 65,
    'maximum_velocity': 84,
    'maximum_acceleration': 85,
    'acceleration_multiplier': 86
}

def read(id, addr):
    value, result, error = packet.read1ByteTxRx(id, addr)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f'Read error: ID {id}, register {addr}')
    return value

def write(id, addr, value):
    result, error = packet.write1ByteTxRx(id, addr, value)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f'Write error: ID {id}, register {addr}')

def read_config(id):
    return {name: read(id, addr) for name, addr in registers.items()}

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
            print(f'Found ID={id}, model={model}, error={error}')

    if len(found) != 1:
        raise RuntimeError('Connect exactly one servo')

    ID, model, error = found[0]
    if model != 777 or error:
        raise RuntimeError('Servo not ready')

    before = read_config(ID)
    if (before['kp'] != 32 or before['ki'] != 0 or
        before['mode'] != 0 or before['torque_enable'] != 0 or
        before['status'] != 0):
        raise RuntimeError('Unexpected initial configuration')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = ROOT / 'data'
    out.mkdir(exist_ok=True)
    backup = out / f'servo_{ID:02d}_before_match_{timestamp}.json'
    backup.write_text(json.dumps(before, indent=4), encoding='utf-8')

    # Only change Kd to match the BAM P controller
    if before['kd'] != 0:
        write(ID, 55, 0)
        try:
            write(ID, 22, 0)
        finally:
            write(ID, 55, 1)

    after = read_config(ID)
    if after['kd'] != 0 or after['eeprom_lock'] != 1:
        raise RuntimeError('Verification failed')

    # Match known operating conditions, keep identified M5 parameters
    m5.actuator.kp = float(after['kp'])
    m5.actuator.vin = after['voltage'] / 10.0
    m5.actuator.profile_acceleration = float(
        m5.actuator.register_acceleration(
            after['acceleration'],
            after['maximum_acceleration'],
            after['acceleration_multiplier']
        )
    )

    matched = {
        'servo_id': ID,
        'before': before,
        'after': after,
        'm5': {
            'kp': m5.actuator.kp,
            'initial_voltage': m5.actuator.vin,
            'profile_acceleration': m5.actuator.profile_acceleration,
            'identified_max_velocity': float(m5.max_velocity.value)
        }
    }

    path = out / f'servo_{ID:02d}_matched_{timestamp}.json'
    path.write_text(json.dumps(matched, indent=4), encoding='utf-8')

    print('\n===== MATCH SUCCESS =====')
    print(f'Kd: {before["kd"]} -> {after["kd"]}')
    print(json.dumps(matched['m5'], indent=4))
    print('Saved:', path)

finally:
    port.closePort()