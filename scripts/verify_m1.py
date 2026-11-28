"""Verifies the M1 network and signal programs. Rerun this after any change to
scenarios/net/, and read the verdict at the bottom.

What it checks, per program:
  1. Every signal state string is exactly 17 characters.
  2. No VEHICLE index goes from green straight to red, and none goes from yellow
     straight to green. The MUTCD forbids both, so this is the invariant that any
     phase plan or future supervisor must preserve.
  3. The crossing is held red for at least the pedestrian clearance time before any
     movement that crosses it is released. SUMO models a crossing with green and red
     only, with no yellow and no flashing indication, so the green-to-yellow rule in
     check 2 does not apply to index 16. The real requirement is this clearance gap.
  4. Green durations, which tells us whether an actuated program is really
     actuating or is silently behaving as a fixed timer.

Usage, from the project root with the environment set up:
    .\\.venv\\Scripts\\python.exe scripts\\verify_m1.py
"""

import os
import sys
from collections import defaultdict

import traci

NET = os.path.join("scenarios", "net", "intersection.net.xml")
ADD = os.path.join("scenarios", "net", "intersection.add.xml")
ROUTES = os.path.join("scratch", "m1.rou.xml")
TLS = "C"
EXPECTED_WIDTH = 17
STEPS = 1200

# Index 16 is the pedestrian crossing on the north leg.
CROSSING_INDEX = 16
# Vehicle signal indices, which are the ones the green-to-yellow-to-red rule governs.
VEHICLE_INDICES = range(0, 16)
# Movements that traverse the crossing and are held red while it is green, so they
# must wait out the pedestrian clearance time. Indices 4 and 15 are excluded because
# they are permissive, meaning they may run concurrently and yield to pedestrians.
CROSSING_CONFLICT_INDICES = (0, 1, 2, 3, 9, 10)
# 12.80 m crossing at the MUTCD walking speed of 3.5 ft/s.
PED_CLEARANCE_SECONDS = 12.0

GREEN = "Gg"
YELLOW = "yY"
RED = "r"


def classify(char):
    if char in GREEN:
        return "green"
    if char in YELLOW:
        return "yellow"
    if char in RED:
        return "red"
    return "other:" + char


def run_program(program, sumo_binary):
    """Runs one program and returns its state-change log."""
    traci.start([
        sumo_binary,
        "-n", NET,
        "-a", ADD,
        "-r", ROUTES,
        "--no-step-log",
        "--time-to-teleport", "-1",
        "--duration-log.statistics",
    ])
    traci.trafficlight.setProgram(TLS, program)

    log = []
    previous = None
    for _ in range(STEPS):
        traci.simulationStep()
        state = traci.trafficlight.getRedYellowGreenState(TLS)
        if state != previous:
            log.append((traci.simulation.getTime(), traci.trafficlight.getPhase(TLS), state))
            previous = state

    programs = [logic.programID for logic in traci.trafficlight.getAllProgramLogics(TLS)]
    traci.close()
    return log, programs


def check_widths(log):
    bad = [(t, s) for t, _, s in log if len(s) != EXPECTED_WIDTH]
    return bad


def check_transitions(log):
    """Every vehicle green must pass through yellow before red, and no vehicle
    yellow may go straight to green. Index 16 is excluded because SUMO models a
    pedestrian crossing with green and red only. check_ped_clearance covers it."""
    violations = []
    for i in range(1, len(log)):
        _, _, prev = log[i - 1]
        t_now, _, now = log[i]
        for index in VEHICLE_INDICES:
            a, b = classify(prev[index]), classify(now[index])
            if a == "green" and b == "red":
                violations.append((t_now, index, "green straight to red"))
            if a == "yellow" and b == "green":
                violations.append((t_now, index, "yellow straight to green"))
    return violations


def check_ped_clearance(log):
    """After the crossing goes red, every movement that traverses it must stay red
    for at least the pedestrian clearance time."""
    violations = []
    gaps = []
    for i in range(1, len(log)):
        _, _, prev = log[i - 1]
        t_red, _, now = log[i]
        went_red = (classify(prev[CROSSING_INDEX]) == "green"
                    and classify(now[CROSSING_INDEX]) == "red")
        if not went_red:
            continue
        for j in range(i, len(log)):
            t_later, _, later = log[j]
            if any(classify(later[k]) == "green" for k in CROSSING_CONFLICT_INDICES):
                gap = t_later - t_red
                gaps.append(gap)
                if gap < PED_CLEARANCE_SECONDS:
                    violations.append((t_red, gap))
                break
    return violations, gaps


def green_durations(log):
    """Duration of each green interval, keyed by the phase name we can infer
    from which side is green."""
    spans = defaultdict(list)
    for i in range(len(log) - 1):
        t_start, _, state = log[i]
        t_end = log[i + 1][0]
        ns_green = any(classify(c) == "green" for c in state[0:4] + state[8:12])
        ew_green = any(classify(c) == "green" for c in state[4:8] + state[12:16])
        yellow = any(classify(c) == "yellow" for c in state)
        if yellow:
            continue
        if ns_green:
            spans["ns_green"].append(t_end - t_start)
        elif ew_green:
            spans["ew_green"].append(t_end - t_start)
    return spans


def main():
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        print("SUMO_HOME is not set. Dot-source scripts/env.ps1 first.")
        return 1
    sumo_binary = os.path.join(sumo_home, "bin", "sumo.exe")
    if not os.path.exists(sumo_binary):
        sumo_binary = "sumo"

    for path in (NET, ADD, ROUTES):
        if not os.path.exists(path):
            print("missing input: %s" % path)
            return 1

    failures = 0
    for program in ("fixed", "fixed_ped", "actuated"):
        print("=" * 64)
        print("program: %s" % program)
        log, programs = run_program(program, sumo_binary)
        print("  programs defined on %s: %s" % (TLS, ", ".join(programs)))
        print("  state changes in %d steps: %d" % (STEPS, len(log)))

        bad = check_widths(log)
        if bad:
            print("  FAIL state string width: %d states not %d characters" % (len(bad), EXPECTED_WIDTH))
            failures += 1
        else:
            print("  pass  every state string is %d characters" % EXPECTED_WIDTH)

        violations = check_transitions(log)
        if violations:
            print("  FAIL illegal transitions: %d" % len(violations))
            for t, index, kind in violations[:5]:
                print("        t=%s index=%d %s" % (t, index, kind))
            failures += 1
        else:
            print("  pass  no green-to-red and no yellow-to-green on indices 0 to 15")

        ped_violations, ped_gaps = check_ped_clearance(log)
        if not ped_gaps:
            print("  note  the crossing is never served by this program, so there is")
            print("        no pedestrian clearance to check. Expected for fixed and actuated.")
        elif ped_violations:
            print("  FAIL pedestrian clearance shorter than %.0f s on %d occasions"
                  % (PED_CLEARANCE_SECONDS, len(ped_violations)))
            for t_red, gap in ped_violations[:5]:
                print("        crossing went red at t=%s, conflict released after %.0f s" % (t_red, gap))
            failures += 1
        else:
            print("  pass  pedestrian clearance always at least %.0f s (observed min %.0f s)"
                  % (PED_CLEARANCE_SECONDS, min(ped_gaps)))

        spans = green_durations(log)
        for name in ("ns_green", "ew_green"):
            values = spans.get(name, [])
            if not values:
                print("  note  %s never ran" % name)
                continue
            complete = values[1:-1] if len(values) > 2 else values
            at_max = sum(1 for v in complete if v >= 50)
            print("  %s: n=%d min=%.0f max=%.0f mean=%.1f  at_max_green=%d" % (
                name, len(complete), min(complete), max(complete),
                sum(complete) / len(complete), at_max))

        if program == "actuated":
            ns = spans.get("ns_green", [])[1:-1]
            ew = spans.get("ew_green", [])[1:-1]
            both = ns + ew
            varied = len(set(round(v) for v in both)) > 1
            if varied:
                print("  pass  green durations vary, so the program is actuating")
            else:
                print("  FAIL green durations are all identical, so it is a fixed timer")
                failures += 1

    print("=" * 64)
    print("VERDICT: %s" % ("PASS" if failures == 0 else "FAIL (%d checks)" % failures))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
