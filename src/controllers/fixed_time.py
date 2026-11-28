"""A fixed-time controller, written against the Controller interface.

It asks to switch once its group has had its nominal green. It knows nothing about
minimum green, yellow, clearance intervals, pedestrians, buses or ambulances,
because none of that is a controller's job. The supervisor owns all of it.

This is also the shape every other controller takes, including the DQN at M6. If a
controller needs more than an Observation to decide, the Observation is wrong.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from observation import ActionRequest


class FixedTimeController:
    name = "fixed_time"

    def __init__(self, green_seconds=30.0):
        self.green_seconds = green_seconds

    def decide(self, obs):
        if obs.elapsed_in_phase >= self.green_seconds:
            return ActionRequest.REQUEST_SWITCH
        return ActionRequest.HOLD
