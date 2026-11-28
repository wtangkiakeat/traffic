"""The typed observation every controller receives, and the action it may request.

A controller takes an Observation and returns an ActionRequest. It never imports
traci, never reads a file, and never writes a signal state. That is what makes a
controller testable without a simulator running, and it is what stops a learned
policy from ever producing an unsafe signal colour: the action space contains no
colours to produce.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple


class ActionRequest(Enum):
    """What a controller may ask for. Note what is absent: there is no way to name
    a phase, a colour, or a duration. The supervisor owns all three."""
    HOLD = "hold"
    REQUEST_SWITCH = "request_switch"


@dataclass(frozen=True)
class BusRequest:
    """A bus on an approach, with how late it is against its schedule."""
    vehicle_id: str
    approach: str
    lateness_seconds: float


@dataclass(frozen=True)
class EmergencyRequest:
    """An emergency vehicle on an approach. A request, not a command. It is served
    through the normal transition machinery and never shortens a clearance interval."""
    vehicle_id: str
    approach: str


@dataclass(frozen=True)
class Observation:
    """Everything a controller is allowed to see, in fixed units.

    time                simulation time in seconds
    phase_group         "ns" or "ew", the group currently being served, or None
                        during an interphase
    phase_name          the exact phase, for logging only
    elapsed_in_phase    seconds since the current phase began
    queues              halting vehicles per approach
    waits               longest accumulated wait of any vehicle on that approach,
                        in seconds
    red_time            seconds since this approach's group last had green
    ped_request         a pedestrian is waiting at the crossing
    ped_wait            longest pedestrian wait at the crossing, in seconds
    bus                 a late bus asking for priority, or None
    emergency           an emergency vehicle asking for a green, or None
    sensor_age          seconds since each approach's detector last reported
    sensors_healthy     False when any detector is stale, which is the watchdog input
    """
    time: float
    phase_group: Optional[str]
    phase_name: str
    elapsed_in_phase: float
    queues: Dict[str, int] = field(default_factory=dict)
    # Vehicles present on the approach detector, halting or moving. A gap-based
    # controller needs presence rather than queue, because a queue of zero under
    # free flow would gap the green out while traffic is still streaming through.
    presence: Dict[str, int] = field(default_factory=dict)
    waits: Dict[str, float] = field(default_factory=dict)
    red_time: Dict[str, float] = field(default_factory=dict)
    ped_request: bool = False
    ped_wait: float = 0.0
    bus: Optional[BusRequest] = None
    emergency: Optional[EmergencyRequest] = None
    sensor_age: Dict[str, float] = field(default_factory=dict)
    sensors_healthy: bool = True

    def worst_wait(self) -> Tuple[Optional[str], float]:
        """The approach waiting longest, and how long. This is the fairness input
        and it is also a primary metric, so it is computed in exactly one place."""
        if not self.waits:
            return None, 0.0
        approach = max(self.waits, key=lambda a: self.waits[a])
        return approach, self.waits[approach]


@dataclass(frozen=True)
class ExecutedAction:
    """What the supervisor actually did, which is not always what was requested.

    requested   the controller's request
    executed    the request after the supervisor had its say
    reason      why, in words, for the event log and the demo overlay
    overridden  True when the supervisor changed the controller's request
    phase_name  the phase now running
    state       the 17 character signal state string now displayed
    mode        "normal", "fallback_actuated" or "fallback_fixed"
    """
    requested: ActionRequest
    executed: ActionRequest
    reason: str
    overridden: bool
    phase_name: str
    state: str
    mode: str
