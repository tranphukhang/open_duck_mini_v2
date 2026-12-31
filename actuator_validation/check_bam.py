import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from master_thesis.baseline.actuator_interface import ActuatorInterface, bam
from bam.model import load_model

ActuatorInterface._validate_bam_version()
model = load_model(motor_name='feetech_sts3215_7_4V', model='m5')

print('BAM 1.2.0: PASS')
print(bam.__file__)
print(type(model).__name__)
print('Voltage:', model.actuator.vin)