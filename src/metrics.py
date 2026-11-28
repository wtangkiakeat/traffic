"""Metric definitions and the two CSV schemas. This module is the only place a
metric is defined, so the results table, the plots and the slides cannot disagree.

WHY THE DEFINITIONS MATTER MORE THAN THE CODE
=============================================
SUMO has four different quantities a reader will call "waiting time", and mixing
them makes a results table meaningless. These are the four, with what each one
actually is:

  tripinfo waitingTime      Time with speed at or below 0.1 m/s. Scheduled stops
                            are excluded.
  tripinfo timeLoss         Time lost by driving below the ideal speed, relative to
                            the vehicle's own speed factor. Includes standing time.
  summary meanWaitingTime   Mean time vehicles waited to be INSERTED. This is not
                            junction delay and must never be used as such.
  personinfo waitingTime    Time a person spent waiting for a VEHICLE. It is not
                            time spent waiting to cross, and it is 0 for every
                            pedestrian in this project.

This project uses:

  Primary 1, efficiency     mean_time_loss, the mean of tripinfo timeLoss over
                            vehicles that departed in the measurement window.
  Primary 2, fairness       worst_approach_mean_wait, the highest per-approach mean
                            of tripinfo waitingTime. Mean delay hides a starved
                            approach, so this is reported beside it, not below it.
  Pedestrian delay          the walk stage timeLoss from personinfo. Never
                            waitingTime, for the reason above.

Three numbers are mandatory context and belong in the same table, not in a
footnote, because each one can make a bad controller look good:

  unfinished   Vehicles that never completed a trip. tripinfo is written only on
               arrival unless --tripinfo-output.write-unfinished is passed, so
               without this a congested controller wins by survivorship.
  teleports    Should be 0, because the runner disables teleporting. Reported so
               that a non-zero value is visible rather than silent.
  total_depart_delay  Catches a controller that keeps demand out of the network. A
               controller that blocks insertion looks excellent on the delay of the
               vehicles that did get in.

THE MEASUREMENT WINDOW
======================
Vehicles that departed before WARMUP seconds are excluded, because the network
starts empty and the first arrivals see an unrealistically free intersection.
Vehicles are attributed to an approach by their id, which make_routes.py writes as
<approach>_<movement>_<n>.
"""

import csv
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

WARMUP_SECONDS = 300.0
APPROACHES = ("N2C", "E2C", "S2C", "W2C")

EPISODE_FIELDS = [
    "controller", "scenario", "seed",
    # primary
    "mean_time_loss", "worst_approach_mean_wait", "worst_approach",
    # mandatory context
    "unfinished", "teleports", "total_depart_delay",
    # secondary
    "vehicles_measured", "arrived", "throughput_veh_per_h",
    "mean_waiting_time", "mean_duration", "mean_depart_delay",
    "mean_wait_N2C", "mean_wait_E2C", "mean_wait_S2C", "mean_wait_W2C",
    # controller behaviour
    "override_rate", "fallback_activations", "decisions",
    # housekeeping
    "sim_end", "wall_clock_s",
]

STEP_FIELDS = [
    "controller", "scenario", "seed", "time", "phase", "mode",
    "requested", "executed", "overridden", "reason",
    "queue_N2C", "queue_E2C", "queue_S2C", "queue_W2C",
    "wait_N2C", "wait_E2C", "wait_S2C", "wait_W2C",
]


def approach_of(vehicle_id):
    """make_routes.py writes ids as <approach>_<movement>_<n>."""
    head = vehicle_id.split("_", 1)[0]
    return head if head in APPROACHES else None


def parse_tripinfo(path, warmup=WARMUP_SECONDS):
    """Aggregates one run's tripinfo file.

    A record without an 'arrival' attribute is a vehicle that never finished. Those
    are counted, and excluded from the delay means, because a vehicle still queued
    at the end has no final delay to average.
    """
    root = ET.parse(path).getroot()
    time_losses, waits, durations, depart_delays = [], [], [], []
    per_approach = defaultdict(list)
    unfinished = 0
    arrived = 0
    total_depart_delay = 0.0
    measured = 0

    for trip in root.iter("tripinfo"):
        depart = float(trip.get("depart"))
        if depart < warmup:
            continue
        measured += 1
        total_depart_delay += float(trip.get("departDelay", 0.0))
        if trip.get("arrival") is None or float(trip.get("arrival", -1)) < 0:
            unfinished += 1
            continue
        arrived += 1
        time_losses.append(float(trip.get("timeLoss")))
        waiting = float(trip.get("waitingTime"))
        waits.append(waiting)
        durations.append(float(trip.get("duration")))
        depart_delays.append(float(trip.get("departDelay", 0.0)))
        approach = approach_of(trip.get("id"))
        if approach:
            per_approach[approach].append(waiting)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    approach_means = {a: mean(per_approach.get(a, [])) for a in APPROACHES}

    # A scenario whose vehicle ids do not carry an approach prefix cannot be scored
    # per approach. Returning 0.0 there would read as perfect fairness, so return
    # -1 to mean "not measurable" and let the caller say so.
    attributed = sum(len(v) for v in per_approach.values())
    if attributed == 0:
        approach_means = {a: -1.0 for a in APPROACHES}
        worst_approach = "not measurable"
    else:
        worst_approach = max(approach_means, key=lambda a: approach_means[a])

    return {
        "mean_time_loss": mean(time_losses),
        "mean_waiting_time": mean(waits),
        "mean_duration": mean(durations),
        "mean_depart_delay": mean(depart_delays),
        "total_depart_delay": total_depart_delay,
        "unfinished": unfinished,
        "arrived": arrived,
        "vehicles_measured": measured,
        "worst_approach": worst_approach,
        "worst_approach_mean_wait": approach_means.get(worst_approach, -1.0),
        "approach_attributed": attributed,
        "mean_wait_N2C": approach_means["N2C"],
        "mean_wait_E2C": approach_means["E2C"],
        "mean_wait_S2C": approach_means["S2C"],
        "mean_wait_W2C": approach_means["W2C"],
    }


def parse_statistics(path):
    """Teleports, which should be zero because the runner disables them."""
    if not os.path.exists(path):
        return {"teleports": -1}
    root = ET.parse(path).getroot()
    for teleports in root.iter("teleports"):
        return {"teleports": int(teleports.get("total", 0))}
    return {"teleports": 0}


def parse_pedestrians(path):
    """Walk stage timeLoss, which is the pedestrian delay metric. Returns None when
    the scenario has no pedestrians."""
    if not os.path.exists(path):
        return None
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    losses = [float(w.get("timeLoss", 0.0))
              for person in root.iter("personinfo")
              for w in person.iter("walk")]
    if not losses:
        return None
    return {
        "pedestrians": len(losses),
        "ped_mean_time_loss": sum(losses) / len(losses),
        "ped_max_time_loss": max(losses),
    }


def write_episodes(rows, path):
    exists = os.path.exists(path)
    with open(path, "a" if exists else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EPISODE_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


class StepWriter:
    """One row per decision step. Off by default, because the full matrix produces
    hundreds of thousands of rows and the episode table is what you read."""

    def __init__(self, path, controller, scenario, seed):
        self.handle = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=STEP_FIELDS, extrasaction="ignore")
        self.writer.writeheader()
        self.context = {"controller": controller, "scenario": scenario, "seed": seed}

    def write(self, obs, action):
        row = dict(self.context)
        row.update({
            "time": obs.time,
            "phase": action.phase_name,
            "mode": action.mode,
            "requested": action.requested.value,
            "executed": action.executed.value,
            "overridden": action.overridden,
            "reason": action.reason,
        })
        for approach in APPROACHES:
            row["queue_%s" % approach] = obs.queues.get(approach, 0)
            row["wait_%s" % approach] = round(obs.waits.get(approach, 0.0), 1)
        self.writer.writerow(row)

    def close(self):
        self.handle.close()


def summarize(rows, key):
    """Mean and spread across seeds. SUMO is deterministic for a given seed, so this
    spread comes from the seed set and not from measurement noise. Say that when you
    report it, rather than implying repeated trials."""
    values = [float(r[key]) for r in rows]
    if not values:
        return 0.0, 0.0, 0.0
    mean = sum(values) / len(values)
    return mean, min(values), max(values)
