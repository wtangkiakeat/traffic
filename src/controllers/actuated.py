"""Gap-based actuated control, written as a Python controller.

This exists as a Python controller rather than as SUMO's native actuated program for
one reason, measured at M4: running a baseline natively and the learned policy behind
the supervisor is not a fair comparison. The supervisor changes the numbers, by up to
19 percent on an oversaturated scenario even with its fairness floor switched off.
Every arm has to take the same path.

It also sidesteps a SUMO quirk. A native detector only extends a phase where all of
its lane's connections have unconditional green, and on the east-west phase both E2C
lanes carry a permissive connection, so the native actuated program may have been
gapping out on the westbound approach alone.

The rule: hold the green while vehicles are still arriving on the approaches being
served, and give it up once no vehicle has been seen for max_gap seconds. Minimum
and maximum green are the supervisor's job, not this controller's.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import APPROACHES_OF_GROUP
from observation import ActionRequest


class ActuatedController:
    name = "actuated"

    def __init__(self, max_gap=3.0, dt=1.0):
        self.max_gap = max_gap
        self.dt = dt
        self._since_vehicle = {}

    def decide(self, obs):
        group = obs.phase_group
        if group is None:
            return ActionRequest.HOLD

        for approach in APPROACHES_OF_GROUP[group]:
            # Presence, not queue. A queue of zero under free flow means traffic is
            # streaming through, which is exactly when the green should be held.
            present = obs.presence.get(approach, obs.queues.get(approach, 0))
            if present > 0:
                self._since_vehicle[approach] = 0.0
            else:
                self._since_vehicle[approach] = self._since_vehicle.get(approach, 0.0) + self.dt

        smallest_gap = min(self._since_vehicle.get(a, 0.0)
                           for a in APPROACHES_OF_GROUP[group])
        if smallest_gap >= self.max_gap:
            return ActionRequest.REQUEST_SWITCH
        return ActionRequest.HOLD
