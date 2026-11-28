"""The only module that imports traci.

It reads the simulation and returns a typed Observation, and it writes the signal
state the supervisor decided. Everything else in src/ is pure Python that can be
tested without a simulator.

On writing the signal: this uses setRedYellowGreenState, which puts the program
into an online mode where SUMO stops managing the signal itself. That is normally a
trap, because you then own every yellow and every red clearance and a missed
interphase becomes a silent signal violation rather than an error. It is safe here
for one specific reason: the supervisor emits every interphase explicitly from the
transition table in phases.py, and tests/test_supervisor.py proves it cannot skip
one. Do not use this call from anywhere else.
"""

import os
import sys

import traci

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import phases
from config import BUS_SCHEDULE, GROUP_OF_APPROACH, SENSOR_STALENESS_LIMIT_SECONDS
from observation import BusRequest, EmergencyRequest, Observation

TLS = "C"
DETECTORS = {
    "N2C": ("det_N2C_1", "det_N2C_2"),
    "E2C": ("det_E2C_1", "det_E2C_2"),
    "S2C": ("det_S2C_1", "det_S2C_2"),
    "W2C": ("det_W2C_1", "det_W2C_2"),
}
BUS_TYPE = "bus"
AMBULANCE_TYPE = "ambulance"


class SumoAdapter:
    """Wraps one running simulation.

    failure_windows is a list of (start, end) simulation times during which the
    detectors report nothing. The bus and emergency requests keep arriving during a
    failure, because in a real deployment those come from a transponder or an
    automatic vehicle location feed, not from the loop detectors that just died.
    """

    def __init__(self, binary, net, add, routes, failure_windows=None, extra_args=None,
                 wait_refresh_steps=1):
        self.binary = binary
        self.net = net
        self.add = add
        self.routes = routes
        self.failure_windows = failure_windows or []
        self.extra_args = extra_args or []
        # Accumulated waiting time costs one call per vehicle per step, which
        # dominates the loop. The fairness floor is 90 s, so refreshing the waits
        # every few steps changes no decision and makes the matrix affordable.
        self.wait_refresh_steps = max(1, wait_refresh_steps)
        self._step_count = 0
        self._cached_waits = {}
        self._last_good = {"queues": {}, "presence": {}, "waits": {}}
        self._last_good_time = 0.0
        self._green_since = {"ns": 0.0, "ew": 0.0}

    def start(self):
        traci.start([
            self.binary,
            "-n", self.net,
            "-a", self.add,
            "-r", self.routes,
            "--no-step-log",
            "--time-to-teleport", "-1",
            "--pedestrian.model", "striping",
        ] + self.extra_args)

    def close(self):
        if traci.isLoaded():
            traci.close()

    # -- reading ---------------------------------------------------------------

    def _sensors_failed(self, now):
        return any(start <= now < end for start, end in self.failure_windows)

    def _read_detectors(self):
        refresh_waits = (self._step_count % self.wait_refresh_steps == 0
                         or not self._cached_waits)
        queues, presence, waits = {}, {}, {}
        for approach, detector_ids in DETECTORS.items():
            queue = 0
            present = 0
            worst = 0.0
            for detector in detector_ids:
                queue += traci.lanearea.getLastStepHaltingNumber(detector)
                present += traci.lanearea.getLastStepVehicleNumber(detector)
                if refresh_waits:
                    for vehicle in traci.lanearea.getLastStepVehicleIDs(detector):
                        worst = max(worst, traci.vehicle.getAccumulatedWaitingTime(vehicle))
            queues[approach] = queue
            presence[approach] = present
            waits[approach] = worst if refresh_waits else self._cached_waits.get(approach, 0.0)
        if refresh_waits:
            self._cached_waits = dict(waits)
        return queues, presence, waits

    def _find_priority_vehicles(self, now):
        """Buses and ambulances on an approach. This feed is independent of the
        loop detectors, so it survives a detector failure."""
        bus = None
        emergency = None
        for vehicle in traci.vehicle.getIDList():
            type_id = traci.vehicle.getTypeID(vehicle)
            if type_id not in (BUS_TYPE, AMBULANCE_TYPE):
                continue
            road = traci.vehicle.getRoadID(vehicle)
            if road not in DETECTORS:
                continue
            if type_id == AMBULANCE_TYPE and emergency is None:
                emergency = EmergencyRequest(vehicle_id=vehicle, approach=road)
            elif type_id == BUS_TYPE:
                scheduled = BUS_SCHEDULE.get(vehicle)
                if scheduled is None:
                    continue
                lateness = now - scheduled
                if bus is None or lateness > bus.lateness_seconds:
                    bus = BusRequest(vehicle_id=vehicle, approach=road,
                                     lateness_seconds=lateness)
        return bus, emergency

    def _read_pedestrians(self):
        """A pedestrian standing still in the junction's walking areas is waiting
        to cross. One already on the crossing is crossing, not waiting."""
        waiting = False
        worst = 0.0
        for person in traci.person.getIDList():
            road = traci.person.getRoadID(person)
            if not road.startswith(":C_w"):
                continue
            if traci.person.getSpeed(person) < 0.1:
                waiting = True
                worst = max(worst, traci.person.getWaitingTime(person))
        return waiting, worst

    def observe(self, phase_name, elapsed_in_phase):
        now = traci.simulation.getTime()
        self._step_count += 1
        failed = self._sensors_failed(now)

        if failed:
            queues = dict(self._last_good["queues"])
            presence = dict(self._last_good.get("presence", {}))
            waits = dict(self._last_good["waits"])
            age = now - self._last_good_time
        else:
            queues, presence, waits = self._read_detectors()
            self._last_good = {"queues": dict(queues), "presence": dict(presence),
                               "waits": dict(waits)}
            self._last_good_time = now
            age = 0.0

        bus, emergency = self._find_priority_vehicles(now)
        ped_request, ped_wait = self._read_pedestrians()

        group = None
        if phase_name.startswith("ns"):
            group = "ns"
        elif phase_name.startswith("ew"):
            group = "ew"

        return Observation(
            time=now,
            phase_group=group,
            phase_name=phase_name,
            elapsed_in_phase=elapsed_in_phase,
            queues=queues,
            presence=presence,
            waits=waits,
            red_time={a: now - self._green_since[GROUP_OF_APPROACH[a]] for a in DETECTORS},
            ped_request=ped_request,
            ped_wait=ped_wait,
            bus=bus,
            emergency=emergency,
            sensor_age={a: age for a in DETECTORS},
            sensors_healthy=age < SENSOR_STALENESS_LIMIT_SECONDS,
        )

    # -- writing ---------------------------------------------------------------

    def apply(self, state):
        traci.trafficlight.setRedYellowGreenState(TLS, state)

    def step(self):
        traci.simulationStep()

    @property
    def time(self):
        return traci.simulation.getTime()

    @property
    def version(self):
        return traci.getVersion()[1]

    def instantaneous_delay(self):
        total = 0.0
        for vehicle in traci.vehicle.getIDList():
            allowed = traci.vehicle.getAllowedSpeed(vehicle)
            if allowed > 0:
                total += max(0.0, 1.0 - traci.vehicle.getSpeed(vehicle) / allowed)
        return total

    def set_program(self, program):
        traci.trafficlight.setProgram(TLS, program)

    def note_green(self, group, now):
        self._green_since[group] = now

    @staticmethod
    def running():
        return traci.simulation.getMinExpectedNumber() > 0
