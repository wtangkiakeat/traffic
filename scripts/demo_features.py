"""Runs the feature scenario and reports evidence for all four additions:
the ambulance, the pedestrians, the bus, and the backup when the system breaks.

Everything printed is measured during the run. Nothing is asserted that the run
did not produce.

Usage, from the project root:
    .\\.venv\\Scripts\\python.exe scripts\\demo_features.py
"""

import argparse
import csv
import os
import sys

if "--gui" not in sys.argv:
    os.environ["LIBSUMO_AS_TRACI"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "src", "controllers"))

import phases
from adapter import SumoAdapter
from config import BUS_LATENESS_THRESHOLD_SECONDS, GROUP_OF_APPROACH
from fixed_time import FixedTimeController
from supervisor import SafetySupervisor, MODE_NORMAL

NET = os.path.join("scenarios", "net", "intersection.net.xml")
ADD = os.path.join("scenarios", "net", "intersection.add.xml")
ROUTES = os.path.join("scenarios", "routes", "features.rou.xml")
EVENT_LOG = os.path.join("results", "feature_events.csv")
END = 900

# The detectors die here. The ambulance arrives at 600 and clears well before,
# so the two features are demonstrated separately rather than on top of each other.
FAILURE_WINDOWS = [(700.0, 780.0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="show the SUMO visualization")
    parser.add_argument("--delay", type=float, default=100,
                        help="milliseconds between GUI steps (default: 100)")
    args = parser.parse_args()
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        print("SUMO_HOME is not set. Source scripts/env.sh or scripts/env.ps1 first.")
        return 1
    binary_name = "sumo-gui" if args.gui else "sumo"
    if os.name == "nt":
        binary_name += ".exe"
    binary = os.path.join(sumo_home, "bin", binary_name)

    os.makedirs("results", exist_ok=True)
    os.makedirs("scratch", exist_ok=True)
    adapter = SumoAdapter(binary, NET, ADD, ROUTES, failure_windows=FAILURE_WINDOWS,
                          extra_args=["--tripinfo-output", os.path.join("scratch", "demo.tripinfo.xml"),
                                      "--tripinfo-output.write-unfinished",
                                      "--personinfo-output", os.path.join("scratch", "demo.personinfo.xml")]
                          + (["--start", "--delay", str(args.delay)] if args.gui else []))
    supervisor = SafetySupervisor()
    controller = FixedTimeController(green_seconds=30.0)

    rows = []
    mode_steps = {}
    walk_intervals = 0
    previous_phase = supervisor.phase
    max_ped_wait = 0.0

    bus_seen = {}          # bus id -> (first seen time, lateness at that moment)
    bus_priority_given = set()
    ev_seen = {}           # ambulance id -> (first seen time, approach)
    ev_green = {}          # ambulance id -> time its approach first went green
    ev_preempted = set()   # ambulances that actually caused a preemption

    adapter.start()
    try:
        while adapter.running() and adapter_time() < END:
            obs = adapter.observe(supervisor.phase, supervisor.decision_elapsed)
            request = controller.decide(obs)
            action = supervisor.step(obs, request)
            adapter.apply(action.state)

            mode_steps[action.mode] = mode_steps.get(action.mode, 0) + 1
            max_ped_wait = max(max_ped_wait, obs.ped_wait)

            if action.phase_name == "ew_green_walk" and previous_phase != "ew_green_walk":
                walk_intervals += 1
            if action.phase_name in ("ns_green", "ew_green", "ew_green_walk", "ew_green_ped_clear"):
                group = "ns" if action.phase_name.startswith("ns") else "ew"
                adapter.note_green(group, obs.time)
            previous_phase = action.phase_name

            if obs.bus is not None:
                if obs.bus.vehicle_id not in bus_seen:
                    bus_seen[obs.bus.vehicle_id] = (obs.time, obs.bus.lateness_seconds)
                if "bus priority" in action.reason:
                    bus_priority_given.add(obs.bus.vehicle_id)

            if obs.emergency is not None:
                ev_id = obs.emergency.vehicle_id
                if ev_id not in ev_seen:
                    ev_seen[ev_id] = (obs.time, obs.emergency.approach)
                if "emergency preemption" in action.reason:
                    ev_preempted.add(ev_id)
                ev_group = GROUP_OF_APPROACH[obs.emergency.approach]
                serving = ("ns" if action.phase_name.startswith("ns") else
                           "ew" if action.phase_name.startswith("ew") else None)
                is_green = action.phase_name in ("ns_green", "ew_green",
                                                 "ew_green_walk", "ew_green_ped_clear")
                if ev_id not in ev_green and is_green and serving == ev_group:
                    ev_green[ev_id] = obs.time

            if action.overridden or action.mode != MODE_NORMAL or obs.emergency or obs.bus:
                rows.append({
                    "time": obs.time,
                    "phase": action.phase_name,
                    "mode": action.mode,
                    "requested": action.requested.value,
                    "executed": action.executed.value,
                    "overridden": action.overridden,
                    "reason": action.reason,
                    "ped_waiting": obs.ped_request,
                    "sensors_healthy": obs.sensors_healthy,
                })

            adapter.step()
    finally:
        adapter.close()

    with open(EVENT_LOG, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["time"])
        writer.writeheader()
        writer.writerows(rows)

    report(supervisor, mode_steps, walk_intervals, max_ped_wait,
           bus_seen, bus_priority_given, ev_seen, ev_green, ev_preempted)
    return 0


def adapter_time():
    import traci
    return traci.simulation.getTime()


def report(supervisor, mode_steps, walk_intervals, max_ped_wait,
           bus_seen, bus_priority_given, ev_seen, ev_green, ev_preempted):
    import xml.etree.ElementTree as ET

    print("=" * 70)
    print("AMBULANCE")
    if not ev_seen:
        print("  no emergency vehicle was detected on an approach")
    for ev_id, (seen, approach) in sorted(ev_seen.items()):
        green_at = ev_green.get(ev_id)
        preempted = "yes" if ev_id in ev_preempted else "no, its approach was already green"
        print("  %s on %s" % (ev_id, approach))
        print("      detected at t=%.0f s, preemption required: %s" % (seen, preempted))
        if green_at is None:
            print("      its approach never received green")
        else:
            print("      green at t=%.0f s, clearance time %.0f s" % (green_at, green_at - seen))
    if ev_seen:
        print("  Clearance is never zero when a switch is needed, because the yellow")
        print("  and red clearance intervals are served in full. The MUTCD forbids")
        print("  shortening them even for preemption, and the supervisor tests prove")
        print("  the code cannot.")

    print()
    print("PEDESTRIANS")
    print("  walk intervals inserted on demand: %d" % walk_intervals)
    print("  longest pedestrian wait observed:  %.0f s" % max_ped_wait)
    try:
        root = ET.parse(os.path.join("scratch", "demo.personinfo.xml")).getroot()
        walks = [(float(w.get("duration")), float(w.get("timeLoss", 0)))
                 for p in root.iter("personinfo") for w in p.iter("walk")]
        if walks:
            print("  pedestrians who completed a crossing: %d" % len(walks))
            print("  walk duration mean %.1f s, walk timeLoss mean %.1f s, max %.1f s"
                  % (sum(w[0] for w in walks) / len(walks),
                     sum(w[1] for w in walks) / len(walks),
                     max(w[1] for w in walks)))
            print("  timeLoss is the pedestrian delay metric. personinfo waitingTime")
            print("  means time waiting for a vehicle and is always 0 here.")
    except (OSError, ET.ParseError) as error:
        print("  could not read the person output: %s" % error)

    print()
    print("BUS, priority conditioned on lateness")
    print("  threshold is %.0f s behind schedule" % BUS_LATENESS_THRESHOLD_SECONDS)
    for bus_id, (seen, lateness) in sorted(bus_seen.items()):
        granted = "granted" if bus_id in bus_priority_given else "not granted"
        print("  %-12s first seen t=%.0f s, %+.0f s against schedule, priority %s"
              % (bus_id, seen, lateness, granted))
    if not bus_seen:
        print("  no bus was detected on an approach")

    print()
    print("BACKUP WHEN THE SYSTEM BREAKS")
    total = sum(mode_steps.values())
    for mode, steps in sorted(mode_steps.items()):
        print("  %-20s %5d steps  %5.1f%%" % (mode, steps, 100.0 * steps / total))
    print("  fallback activations: %d" % supervisor.fallback_activations)
    print("  detectors were taken offline for %s"
          % ", ".join("t=%.0f to %.0f s" % w for w in FAILURE_WINDOWS))

    print()
    print("SUPERVISOR")
    print("  decisions: %d" % supervisor.decision_count)
    print("  overridden: %d  (%.1f%%)" % (supervisor.override_count, 100.0 * supervisor.override_rate))
    print("  the override rate belongs beside every controller result. A controller")
    print("  overridden most of the time is not the thing producing the numbers.")
    print()
    print("event log written to %s" % EVENT_LOG)
    print("=" * 70)


if __name__ == "__main__":
    sys.exit(main())
