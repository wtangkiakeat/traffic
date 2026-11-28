"""Max-pressure control.

Pressure on a phase is the incoming queue minus the outgoing queue of the movements
it serves. The controller serves the phase with the highest pressure and holds a
minimum duration, which the supervisor enforces. Varaiya proved the policy maximises
throughput for a network of signalized intersections.

An honest caveat, and it matters for how strong a baseline this is. At one isolated
intersection the exits are free, so the outgoing queue is always zero and pressure
reduces to the incoming queue. What runs here is therefore max-queue, which is the
degenerate case of max-pressure. The policy only becomes genuinely different from
max-queue once a downstream intersection can back traffic up into this one, which is
the corridor stretch goal.

Say that plainly when presenting it. "We implemented max-pressure" invites a judge
who knows the method to ask what the downstream term was, and the answer is zero.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import APPROACHES_OF_GROUP, other_group
from observation import ActionRequest


class MaxPressureController:
    name = "max_pressure"

    def __init__(self, margin=0):
        # A switch needs the opposing pressure to exceed the current one by this
        # much. Zero means switch on any advantage, which chatters; the supervisor's
        # minimum green stops that from becoming unsafe, but a small margin stops it
        # from being silly.
        self.margin = margin

    def decide(self, obs):
        group = obs.phase_group
        if group is None:
            return ActionRequest.HOLD
        mine = sum(obs.queues.get(a, 0) for a in APPROACHES_OF_GROUP[group])
        theirs = sum(obs.queues.get(a, 0) for a in APPROACHES_OF_GROUP[other_group(group)])
        if theirs > mine + self.margin:
            return ActionRequest.REQUEST_SWITCH
        return ActionRequest.HOLD
