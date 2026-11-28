"""Versioned phase-relative inputs for the performance-training policy."""

import math

import numpy as np

import phases

METADATA_SCHEMA = 'phase_relative_v1'
GROUPS = {'ns': ('N2C', 'S2C'), 'ew': ('E2C', 'W2C')}
GROUP_COUNT_REF = 40.0
WAIT_REF_SECONDS = 120.0
PED_WAIT_REF_SECONDS = 60.0
FEATURE_NAMES = (
    'queue_current', 'queue_opposing', 'moving_current', 'moving_opposing',
    'wait_current', 'wait_opposing', 'phase_is_ns', 'phase_is_ew',
    'elapsed_norm', 'remaining_time_norm', 'ped_request', 'ped_wait_norm',
    'sensors_healthy',
)
N_FEATURES = len(FEATURE_NAMES)


def encode(obs, sim_cap_seconds=5400):
    """Use current detector data and time, without future traffic information.

    Counts are totals for the two approaches in a phase group. Wait is the
    group's longest accumulated vehicle wait. An interphase uses the north-south
    reference frame and clears both phase indicators.
    """
    if not math.isfinite(sim_cap_seconds) or sim_cap_seconds <= 0:
        raise ValueError('sim_cap_seconds must be finite and positive')
    current_group = 'ew' if obs.phase_group == 'ew' else 'ns'
    opposing_group = 'ns' if current_group == 'ew' else 'ew'
    current, opposing = GROUPS[current_group], GROUPS[opposing_group]
    queues = [sum(obs.queues.get(a, 0) for a in group)
              for group in (current, opposing)]
    moving = [sum(max(0, obs.presence.get(a, 0) - obs.queues.get(a, 0))
                  for a in group) for group in (current, opposing)]
    waits = [max(obs.waits.get(a, 0.0) for a in group)
             for group in (current, opposing)]
    values = [min(count / GROUP_COUNT_REF, 1.5) for count in queues + moving]
    values += [min(wait / WAIT_REF_SECONDS, 1.0) for wait in waits]
    values += [
        float(obs.phase_group == 'ns'), float(obs.phase_group == 'ew'),
        min(obs.elapsed_in_phase / phases.MAX_GREEN, 1.5),
        max(0.0, min(1.0, 1.0 - obs.time / sim_cap_seconds)),
        float(obs.ped_request), min(obs.ped_wait / PED_WAIT_REF_SECONDS, 1.5),
        float(obs.sensors_healthy),
    ]
    return np.asarray(values, dtype=np.float32)
