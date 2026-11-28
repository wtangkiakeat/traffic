"""The phase plan for junction C, and the legal transitions between phases.

This module is the single source of truth for the signal state string. Every other
module reads the map from here instead of hard-coding an index. If you change the
network in a way that changes the link indices, change this file in the same commit
and rerun scripts/verify_m1.py.

THE STATE STRING
================
SUMO describes the signal as one character per controlled link. This junction has
17 links, so every state string is exactly 17 characters.

    index   0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 13 14 15 | 16
    approach  N2C      |   E2C      |   S2C      |    W2C      | crossing
    movement  R  T  T  L | R  T  T  L | R  T  T  L | R  T  T  L | north leg

R is a right turn, T a through movement, L a left turn. Approach N2C arrives from
the north and travels south, so its right turn leads to C2W. The index order is
SUMO's own: clockwise from twelve o'clock, and within an approach the right turn
comes before the through movement, which comes before the left turn. Pedestrian
crossings take the last indices, which is why index 16 is the crossing and why this
string must never be reordered. Adding a second crossing appends index 17 and
invalidates every result measured before it.

Characters: G is unconditional green, g is permissive green and must yield, y is
yellow, r is red.

Left turns are permissive, so they yield to the opposing through movement. Index 4
and index 15 are permissive for a different reason: both enter edge C2N and so
traverse the pedestrian crossing, which means they yield to pedestrians when the
crossing is green.

The crossing has no yellow. SUMO models a crossing with green and red only, with no
flashing indication. The pedestrian clearance interval is therefore emulated by
holding the crossing red while the conflicting vehicle movements are still red. The
rule that a green must pass through yellow before red applies to indices 0 to 15
and not to index 16.

TIMING, computed from published equations rather than chosen
===========================================================
Approach speed is 13.89 m/s, which is 31.07 mph.

    yellow          3.28 s from the ITE kinematic equation
                    Y = t + 1.47v / (2(a + 32.2g)), t = 1.0 s, a = 10 ft/s2, g = 0.
                    Implemented as 4 s, inside the MUTCD range of 3 to 6 s.
    red clearance   1.93 s from R = (W + Lv) / 1.47v, where W = 20.80 m is the
                    measured through path inside the junction and Lv = 20 ft.
                    Implemented as 2 s, under the MUTCD maximum of 6 s.
    min green       10 s, inside the FHWA driver expectancy range of 7 to 15 s for
                    an arterial at 40 mph or less.
    max green       50 s.
    walk            7 s, the MUTCD minimum.
    ped clearance   12.0 s. The crossing is 12.80 m, which is 42.0 ft, at the MUTCD
                    walking speed of 3.5 ft/s.
"""

from typing import Dict, Tuple

# Approaches in the order their indices appear in the state string.
APPROACHES = ("N2C", "E2C", "S2C", "W2C")

# Which state-string indices belong to each approach.
APPROACH_INDICES: Dict[str, Tuple[int, ...]] = {
    "N2C": (0, 1, 2, 3),
    "E2C": (4, 5, 6, 7),
    "S2C": (8, 9, 10, 11),
    "W2C": (12, 13, 14, 15),
}

# Within an approach: right turn, two through movements, left turn.
MOVEMENTS = ("right", "through", "through", "left")

# The vehicle detector lane for each approach. Lane 0 is the sidewalk that netconvert
# guessed, so the vehicle lanes are 1 and 2. Lane 1 is rightmost.
APPROACH_LANES: Dict[str, Tuple[str, str]] = {
    "N2C": ("N2C_1", "N2C_2"),
    "E2C": ("E2C_1", "E2C_2"),
    "S2C": ("S2C_1", "S2C_2"),
    "W2C": ("W2C_1", "W2C_2"),
}

STATE_WIDTH = 17
CROSSING_INDEX = 16
VEHICLE_INDICES = tuple(range(0, 16))

# Movements that traverse the crossing and are held red while it is green. Indices 4
# and 15 are absent because they are permissive and may run concurrently, yielding.
CROSSING_CONFLICT_INDICES = (0, 1, 2, 3, 9, 10)

# Timing, in seconds. See the module docstring for where each number comes from.
YELLOW = 4
ALL_RED = 2
MIN_GREEN = 10
MAX_GREEN = 50
WALK = 7
PED_CLEARANCE = 12

# The state strings. These were read back from netconvert's own generated program,
# not written by hand, so the permissive and unconditional greens match what the
# network geometry actually requires.
NS_GREEN = "GGGgrrrrGGGgrrrrr"
NS_YELLOW = "yyyyrrrryyyyrrrrr"
ALL_RED_STATE = "rrrrrrrrrrrrrrrrr"
EW_GREEN = "rrrrgGGgrrrrGGGgr"
EW_GREEN_WALK = "rrrrgGGgrrrrGGGgG"
EW_YELLOW = "rrrryyyyrrrryyyyr"

# The two vehicle phase groups the controllers choose between. A controller requests
# a group. It never writes a state string, and it never names a yellow or a red.
PHASE_GROUPS = ("ns", "ew")

# Legal successors. A green may only be followed by its own yellow, a yellow only by
# all-red, and all-red only by the other group's green. The illegal transitions are
# not checked anywhere, because this table cannot express them.
TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "ns_green": ("ns_yellow",),
    "ns_yellow": ("all_red_1",),
    "all_red_1": ("ew_green_walk", "ew_green"),
    "ew_green_walk": ("ew_green_ped_clear",),
    "ew_green_ped_clear": ("ew_yellow",),
    "ew_green": ("ew_yellow",),
    "ew_yellow": ("all_red_2",),
    "all_red_2": ("ns_green",),
}

# The state string each phase name drives, and the minimum time it must be held.
PHASE_STATE: Dict[str, str] = {
    "ns_green": NS_GREEN,
    "ns_yellow": NS_YELLOW,
    "all_red_1": ALL_RED_STATE,
    "ew_green_walk": EW_GREEN_WALK,
    "ew_green_ped_clear": EW_GREEN,
    "ew_green": EW_GREEN,
    "ew_yellow": EW_YELLOW,
    "all_red_2": ALL_RED_STATE,
}

PHASE_MIN_DURATION: Dict[str, int] = {
    "ns_green": MIN_GREEN,
    "ns_yellow": YELLOW,
    "all_red_1": ALL_RED,
    "ew_green_walk": WALK,
    "ew_green_ped_clear": PED_CLEARANCE,
    "ew_green": MIN_GREEN,
    "ew_yellow": YELLOW,
    "all_red_2": ALL_RED,
}


def movement_of(index: int) -> str:
    """Names the movement a state-string index controls, for logs and the demo overlay."""
    if index == CROSSING_INDEX:
        return "crossing north leg"
    for approach, indices in APPROACH_INDICES.items():
        if index in indices:
            return "%s %s" % (approach, MOVEMENTS[indices.index(index)])
    raise ValueError("index %d is outside the %d character state string" % (index, STATE_WIDTH))


def _self_check() -> None:
    """Catches a state string that drifted out of step with the index map."""
    for name, state in PHASE_STATE.items():
        assert len(state) == STATE_WIDTH, "%s is %d characters, expected %d" % (
            name, len(state), STATE_WIDTH)
    assert set(TRANSITIONS) == set(PHASE_STATE) == set(PHASE_MIN_DURATION), \
        "the phase tables do not cover the same phases"
    for successors in TRANSITIONS.values():
        for successor in successors:
            assert successor in TRANSITIONS, "unknown successor %s" % successor
    covered = sorted(i for indices in APPROACH_INDICES.values() for i in indices)
    assert covered == list(VEHICLE_INDICES), "approach indices do not cover 0 to 15"
    # A green must never be followed by a state where the same vehicle index is red.
    for name, successors in TRANSITIONS.items():
        for successor in successors:
            before, after = PHASE_STATE[name], PHASE_STATE[successor]
            for i in VEHICLE_INDICES:
                if before[i] in "Gg":
                    assert after[i] not in "r", \
                        "%s to %s drops index %d from green to red" % (name, successor, i)


_self_check()

if __name__ == "__main__":
    print("state width: %d characters" % STATE_WIDTH)
    for i in range(STATE_WIDTH):
        print("  index %2d  %s" % (i, movement_of(i)))
    print("\nphase groups: %s" % ", ".join(PHASE_GROUPS))
    print("legal transitions:")
    for name in TRANSITIONS:
        print("  %-20s -> %s" % (name, ", ".join(TRANSITIONS[name])))
    print("\nself-check passed")
