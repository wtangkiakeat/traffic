"""The feature vector a learned policy sees.

Shared by the training environment and by the controller that runs the trained
policy through the experiment harness, so the two cannot drift apart. If they drift,
the policy is evaluated on different inputs from the ones it trained on and the
results are meaningless.

Normalization uses fixed constants, never a per-episode maximum. Per-episode scaling
leaks the difficulty of the episode into the observation and makes the same raw
queue mean two different numbers in two scenarios.
"""

import numpy as np

import phases

APPROACHES = ("N2C", "E2C", "S2C", "W2C")

QUEUE_REF = 20.0     # halting vehicles on one approach that maps to 1.0
WAIT_REF = 120.0     # seconds of accumulated wait that maps to 1.0

FEATURE_NAMES = (
    ["phase_is_ns", "phase_is_ew", "elapsed_norm"]
    + ["queue_" + a for a in APPROACHES]
    + ["wait_" + a for a in APPROACHES]
    + ["ped_request", "sensors_healthy"]
)
N_FEATURES = len(FEATURE_NAMES)


def encode(obs):
    """Observation to a float32 vector. Order must match FEATURE_NAMES."""
    values = [
        1.0 if obs.phase_group == "ns" else 0.0,
        1.0 if obs.phase_group == "ew" else 0.0,
        min(obs.elapsed_in_phase / float(phases.MAX_GREEN), 1.5),
    ]
    values += [min(obs.queues.get(a, 0) / QUEUE_REF, 1.5) for a in APPROACHES]
    values += [min(obs.waits.get(a, 0.0) / WAIT_REF, 1.0) for a in APPROACHES]
    values += [
        1.0 if obs.ped_request else 0.0,
        1.0 if obs.sensors_healthy else 0.0,
    ]
    return np.asarray(values, dtype=np.float32)
