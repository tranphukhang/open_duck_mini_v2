"""BAM actuator interface without command transmission delay."""

from collections import deque

from capture_point.model_based.actuator_interface import (
    ActuatorInterface as BaseActuatorInterface,
)


class ActuatorInterface(BaseActuatorInterface):

    def __init__(self, model, data, joint_names):
        super().__init__(model, data, joint_names)

        # Disable command transmission delay
        self.command_delay = 0.0
        self.delay_steps = 0
        self.delay_buffer = deque(maxlen=1)