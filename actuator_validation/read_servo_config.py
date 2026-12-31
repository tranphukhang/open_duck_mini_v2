import sys
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
SDK = ROOT.parents[1] / 'STServo_Python' / 'stservo-env'
sys.path.insert(0, str(SDK))
from scservo_sdk import *

PORT = 'COM3'
BAUDRATE = 1000000

registers = [
    (0, 1, 'firmware_major'),
    (1, 1, 'firmware_minor'),
    (5, 1, 'id'),
    (9, 2, 'min_angle'),
    (11, 2, 'max_angle'),
    (13, 1, 'max_temperature'),
    (14, 1, 'max_voltage'),
    (15, 1, 'min_voltage'),
    (16, 2, 'max_torque'),
    (18, 1, 'phase'),
    (19, 1, 'protection_flags'),
    (21, 1, 'kp'),
    (22, 1, 'kd'),
    (23, 1, 'ki'),
    (26, 1, 'deadzone_positive'),
    (27, 1, 'deadzone_negative'),
    (28, 2, 'protection_current'),
    (30, 1, 'angle_resolution'),
    (31, 2, 'position_offset'),
    (33, 1, 'mode'),
    (40, 1, 'torque_enable'),
    (41, 1, 'acceleration'),
    (46, 2, 'goal_speed'),
    (48, 2, 'torque_limit'),
    (55, 1, 'eeprom_lock'),
    (62, 1, 'present_voltage'),
    (63, 1, 'temperature'),
    (65, 1, 'status'),
    (80, 1, 'moving_speed_threshold'),
    (81, 1, 'firmware_dt_ms'),
    (82, 1, 'speed_unit_coefficient'),
    (83, 1, 'minimum_velocity'),
    (84, 1, 'maximum_velocity'),
    (85, 1, 'maximum_acceleration'),
    (86, 1, 'acceleration_multiplier'),
]

port = PortHandler(PORT)
packet = sms_sts(port)

if not port.openPort():
    raise RuntimeError(f'Cannot open {PORT}')

try:
    if not port.setBaudRate(BAUDRATE):
        raise RuntimeError('Baudrate error')

    found = []
    print('Scanning ID 1-14...')
    for id in range(1, 15):
        model, result, error = packet.ping(id)
        if result == COMM_SUCCESS:
            found.append((id, model, error))
            print(f'Found ID={id}, model={model}, error={error}')

    if len(found) != 1:
        raise RuntimeError(f'Expected one servo, found {len(found)}')

    ID, model, ping_error = found[0]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    data = {
        'timestamp': timestamp,
        'port': PORT,
        'baudrate': BAUDRATE,
        'servo_id': ID,
        'model_number': model,
        'ping_error': ping_error,
        'registers': {}
    }

    print(f'\n--- Servo ID {ID} ---')
    for addr, size, name in registers:
        read = packet.read1ByteTxRx if size == 1 else packet.read2ByteTxRx
        value, result, error = read(ID, addr)

        data['registers'][name] = {
            'address': addr,
            'raw': value if result == COMM_SUCCESS else None,
            'comm_result': result,
            'error': error
        }

        if result != COMM_SUCCESS:
            print(f'{name}: READ FAILED')
        elif 'voltage' in name:
            print(f'{name}: {value/10:.1f} V')
        else:
            print(f'{name}: {value} (error={error})')

    out = ROOT / 'data'
    out.mkdir(exist_ok=True)
    path = out / f'servo_{ID:02d}_config_{timestamp}.json'
    path.write_text(json.dumps(data, indent=4), encoding='utf-8')
    print(f'\nSaved: {path}')

finally:
    port.closePort()