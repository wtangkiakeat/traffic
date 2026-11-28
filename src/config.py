"""Thresholds and schedules, in one place so no value is defined twice.

Every number here is a policy choice, unlike the numbers in phases.py which are
computed from published equations. Change these freely. Changing phases.py means
rebuilding the network.
"""

SIM_CAP_SECONDS = 5400
MAX_DEPART_DELAY = 900
WAIT_REFRESH_STEPS = 5

# Selected on training seeds 1 to 3. See results/tuning_log.md.
ACT_MAX_GAP = 2.0
MP_MARGIN = 2

# How long an approach may wait for service before the supervisor forces a request.
# This is a fairness floor, not a guarantee of instant service. The approach is
# served at the next safe opportunity, which still means minimum green, yellow and
# red clearance are served first.
FAIRNESS_THRESHOLD_SECONDS = 90.0

# A bus asks for priority only when it is at least this far behind schedule.
# Unconditional priority for anything shaped like a bus is the common mistake.
# FHWA credits Portland's schedule-conditioned approach with improved reliability.
BUS_LATENESS_THRESHOLD_SECONDS = 45.0

# Detector data older than this is treated as failed.
SENSOR_STALENESS_LIMIT_SECONDS = 5.0

# Scheduled arrival at the stop line, per bus. Lateness is the current time minus
# this value, measured while the bus is on an approach.
# bus_on_time departs at 120 and needs about 15 s, so it runs to time.
# bus_late departs at 470 against a schedule of 420, so it starts already late.
BUS_SCHEDULE = {
    "bus_on_time": 135.0,
    "bus_late": 420.0,
}

# Which phase group serves each approach.
GROUP_OF_APPROACH = {
    "N2C": "ns",
    "S2C": "ns",
    "E2C": "ew",
    "W2C": "ew",
}

APPROACHES_OF_GROUP = {
    "ns": ("N2C", "S2C"),
    "ew": ("E2C", "W2C"),
}


def other_group(group):
    return "ew" if group == "ns" else "ns"
