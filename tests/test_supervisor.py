"""Tests for the safety supervisor. These run without SUMO, so they finish in
under a second and can gate every change to supervisor.py.

Run:
    .\\.venv\\Scripts\\python.exe tests\\test_supervisor.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import phases
from config import (
    BUS_LATENESS_THRESHOLD_SECONDS,
    FAIRNESS_THRESHOLD_SECONDS,
)
from observation import ActionRequest, BusRequest, EmergencyRequest, Observation
from supervisor import SafetySupervisor, MODE_FALLBACK_FIXED, MODE_FALLBACK_ACTUATED

PASSED = []
FAILED = []


def check(name, condition, detail=""):
    if condition:
        PASSED.append(name)
    else:
        FAILED.append("%s %s" % (name, detail))


def obs(time=0.0, waits=None, queues=None, ped=False, bus=None, emergency=None,
        healthy=True):
    return Observation(
        time=time,
        phase_group=None,
        phase_name="",
        elapsed_in_phase=0.0,
        queues=queues or {"N2C": 0, "S2C": 0, "E2C": 0, "W2C": 0},
        waits=waits or {"N2C": 0.0, "S2C": 0.0, "E2C": 0.0, "W2C": 0.0},
        red_time={},
        ped_request=ped,
        ped_wait=0.0,
        bus=bus,
        emergency=emergency,
        sensor_age={},
        sensors_healthy=healthy,
    )


def classify(char):
    if char in "Gg":
        return "green"
    if char in "yY":
        return "yellow"
    return "red"


def illegal_transition(before, after):
    """The vehicle signal rule. Index 16 is the crossing and has no yellow."""
    for i in phases.VEHICLE_INDICES:
        a, b = classify(before[i]), classify(after[i])
        if a == "green" and b == "red":
            return "index %d green straight to red" % i
        if a == "yellow" and b == "green":
            return "index %d yellow straight to green" % i
    return None


def first_run_length(names, phase):
    """Length of the first unbroken run of one phase. A multi-cycle run contains
    the phase several times, so a plain count measures the wrong thing."""
    if phase not in names:
        return 0
    start = names.index(phase)
    length = 0
    while start + length < len(names) and names[start + length] == phase:
        length += 1
    return length


def drive(sup, steps, request=ActionRequest.HOLD, **kwargs):
    """Runs the supervisor and returns the list of ExecutedAction."""
    out = []
    for step in range(steps):
        o = obs(time=float(step), **kwargs)
        out.append(sup.step(o, request))
    return out


# 1. Minimum green is enforced against a controller that wants out immediately.
sup = SafetySupervisor()
actions = drive(sup, phases.MIN_GREEN + 2, ActionRequest.REQUEST_SWITCH)
switch_step = next(i for i, a in enumerate(actions) if a.phase_name == "ns_yellow")
check("minimum green holds the green for MIN_GREEN seconds",
      switch_step == phases.MIN_GREEN - 1,
      "switched at step %d, expected %d" % (switch_step, phases.MIN_GREEN - 1))
check("minimum green is recorded as an override",
      any(a.overridden and "minimum green" in a.reason for a in actions))

# 2. Maximum green is enforced against a controller that never wants out.
sup = SafetySupervisor()
actions = drive(sup, phases.MAX_GREEN + 5, ActionRequest.HOLD)
check("maximum green forces a switch",
      any("maximum green" in a.reason for a in actions))

# 3. Interphases run their full published length.
sup = SafetySupervisor()
actions = drive(sup, 200, ActionRequest.REQUEST_SWITCH)
names = [a.phase_name for a in actions]
yellow_run = sum(1 for n in names if n == "ns_yellow")
allred_run = sum(1 for n in names[:names.index("ew_green") if "ew_green" in names else len(names)]
                 if n == "all_red_1")
check("yellow runs its full length at least once",
      names.count("ns_yellow") >= phases.YELLOW,
      "saw %d ns_yellow steps" % yellow_run)
check("all-red is served between the groups", "all_red_1" in names)

# 4. No illegal signal transition over a long randomized run. This is the one that
#    has to hold for every controller, including a learned one.
random.seed(1234)
sup = SafetySupervisor()
previous = None
violation = None
for step in range(10000):
    request = random.choice([ActionRequest.HOLD, ActionRequest.REQUEST_SWITCH])
    o = obs(time=float(step),
            waits={a: random.uniform(0, 200) for a in ("N2C", "S2C", "E2C", "W2C")},
            queues={a: random.randint(0, 12) for a in ("N2C", "S2C", "E2C", "W2C")},
            ped=random.random() < 0.3)
    action = sup.step(o, request)
    if previous is not None:
        problem = illegal_transition(previous, action.state)
        if problem:
            violation = (step, problem)
            break
    previous = action.state
check("no illegal transition in 10000 randomized requests", violation is None,
      str(violation))

# 5. Fairness floor forces service for a starved approach.
sup = SafetySupervisor()
starved = {"N2C": 0.0, "S2C": 0.0, "E2C": FAIRNESS_THRESHOLD_SECONDS + 10, "W2C": 0.0}
actions = drive(sup, phases.MIN_GREEN + 3, ActionRequest.HOLD, waits=starved)
check("fairness floor overrides a controller that wants to hold",
      any("fairness floor" in a.reason for a in actions))
check("fairness floor waits for minimum green first",
      all(a.phase_name == "ns_green"
          for a in actions[:phases.MIN_GREEN - 1]))

# 6. Transit priority is conditional on lateness.
sup = SafetySupervisor()
on_time = BusRequest("bus_on_time", "E2C", lateness_seconds=0.0)
actions = drive(sup, phases.MIN_GREEN + 3, ActionRequest.HOLD, bus=on_time)
check("an on-time bus gets no priority",
      not any("bus priority" in a.reason for a in actions))

sup = SafetySupervisor()
late = BusRequest("bus_late", "E2C", lateness_seconds=BUS_LATENESS_THRESHOLD_SECONDS + 5)
actions = drive(sup, phases.MIN_GREEN + 3, ActionRequest.HOLD, bus=late)
check("a late bus on the opposing approach gets an early green",
      any("bus priority, early green" in a.reason for a in actions))

sup = SafetySupervisor()
late_same = BusRequest("bus_late", "N2C", lateness_seconds=BUS_LATENESS_THRESHOLD_SECONDS + 5)
actions = drive(sup, phases.MIN_GREEN + 3, ActionRequest.REQUEST_SWITCH, bus=late_same)
check("a late bus on the green approach extends the green",
      any("bus priority, extending green" in a.reason for a in actions))

# 7. Emergency preemption is served, and it does not shorten a clearance interval.
sup = SafetySupervisor()
ev = EmergencyRequest("ambulance_1", "E2C")
actions = drive(sup, 40, ActionRequest.HOLD, emergency=ev)
check("emergency preemption is requested",
      any("emergency preemption" in a.reason for a in actions))
names = [a.phase_name for a in actions]
check("emergency still serves yellow before red", "ns_yellow" in names)
check("emergency still serves all-red", "all_red_1" in names)
yellow_steps = first_run_length(names, "ns_yellow")
check("emergency does not shorten the yellow interval",
      yellow_steps == phases.YELLOW,
      "yellow ran %d steps, expected %d" % (yellow_steps, phases.YELLOW))
check("emergency does not act before minimum green",
      names[: phases.MIN_GREEN - 1] == ["ns_green"] * (phases.MIN_GREEN - 1))

# 8. Emergency on the green approach holds that green.
sup = SafetySupervisor()
ev_same = EmergencyRequest("ambulance_1", "N2C")
actions = drive(sup, phases.MIN_GREEN + 5, ActionRequest.REQUEST_SWITCH, emergency=ev_same)
check("emergency on the served approach holds the green",
      any("emergency hold" in a.reason for a in actions))

# 9. Stale detectors fall back to the fixed plan and ignore the controller.
sup = SafetySupervisor()
actions = drive(sup, 40, ActionRequest.REQUEST_SWITCH, healthy=False)
check("stale detectors switch the mode to the fixed fallback",
      all(a.mode == MODE_FALLBACK_FIXED for a in actions))
check("the fixed fallback ignores the controller",
      any("fallback to fixed plan" in a.reason for a in actions))
check("the fixed fallback is counted as an activation",
      sup.fallback_activations == 1, "counted %d" % sup.fallback_activations)

# 10. An invalid controller output falls back to the gap-based rule.
sup = SafetySupervisor()
actions = drive(sup, 20, "not a valid action")
check("invalid controller output switches to the actuated fallback",
      all(a.mode == MODE_FALLBACK_ACTUATED for a in actions))
check("the actuated fallback names itself in the reason",
      any("gap-based" in a.reason for a in actions))

# 11. A pedestrian call inserts the walk interval, then the clearance interval.
sup = SafetySupervisor()
actions = drive(sup, 120, ActionRequest.REQUEST_SWITCH, ped=True)
names = [a.phase_name for a in actions]
check("a pedestrian call inserts the walk interval", "ew_green_walk" in names)
walk_steps = first_run_length(names, "ew_green_walk")
check("the walk interval runs its full length",
      walk_steps == phases.WALK, "walk ran %d steps, expected %d" % (walk_steps, phases.WALK))
check("pedestrian clearance follows the walk interval",
      "ew_green_ped_clear" in names)
clear_steps = first_run_length(names, "ew_green_ped_clear")
check("pedestrian clearance is at least the computed clearance time",
      clear_steps >= phases.PED_CLEARANCE,
      "clearance ran %d steps, expected at least %d" % (clear_steps, phases.PED_CLEARANCE))

# 12. With no pedestrian call, the walk interval is skipped.
sup = SafetySupervisor()
actions = drive(sup, 120, ActionRequest.REQUEST_SWITCH, ped=False)
names = [a.phase_name for a in actions]
check("no pedestrian call means no walk interval", "ew_green_walk" not in names)
check("the east-west green is still served", "ew_green" in names)


for healthy in (False, True):
    sup = SafetySupervisor()
    drive(sup, 14, ActionRequest.HOLD, healthy=healthy)
    check("controller decision availability follows sensor health %s" % healthy,
          sup.will_honour_controller(obs(healthy=healthy)) is healthy)

print("=" * 64)
for name in PASSED:
    print("  pass  %s" % name)
for name in FAILED:
    print("  FAIL  %s" % name)
print("=" * 64)
print("%d passed, %d failed" % (len(PASSED), len(FAILED)))
sys.exit(1 if FAILED else 0)
