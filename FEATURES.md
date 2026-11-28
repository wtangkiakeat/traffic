# Ambulance, pedestrians, bus, and the backup

Four features, all running against the simulator, all with measured evidence.

Run the demonstration:

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe scripts\demo_features.py
```

Run the logic tests, which need no simulator and finish in under a second:

```powershell
.\.venv\Scripts\python.exe tests\test_supervisor.py
```

## How they fit together

A controller returns `HOLD` or `REQUEST_SWITCH` and nothing else. It cannot name a
phase, a colour, or a duration. The supervisor turns that request into a transition,
and it is the only code that writes a signal state.

All four features live in the supervisor rather than in the controller, which is why
they keep working when the controller is replaced by a learned policy at M6.

The decision order is fixed, and the order is the design:

1. Minimum green. Nothing overrides it, including an ambulance.
2. Emergency vehicle preemption.
3. Maximum green.
4. Fairness floor.
5. Transit priority, conditioned on lateness.
6. The controller's request.

## Ambulance

An ambulance is `vClass="emergency"` in the route file. The supervisor treats it as a
request, not a command. It is served at the next safe opportunity, which means the
current green finishes its minimum, then the yellow and the red clearance run in full.

Measured in the demonstration run:

| Ambulance | Approach | Detected | Preemption needed | Green at | Clearance |
| --- | --- | --- | --- | --- | --- |
| `ambulance_1` | S2C | t=661 s | yes | t=667 s | 6 s |
| `ambulance_2` | E2C | t=761 s | yes | t=767 s | 6 s |
| `ambulance_3` | E2C | t=819 s | yes | t=825 s | 6 s |

The 6 s is not a tuning choice, and it is identical across all three because it is
the 4 s yellow plus the 2 s red clearance. The MUTCD forbids shortening or omitting
either, even when entering preemption. The test `emergency does not shorten the
yellow interval` fails if anyone changes that.

An ambulance that arrives while its own approach is already green is served with no
clearance delay at all, because no switch is needed. Earlier runs showed exactly
that. Whether any given ambulance meets a red depends on where it lands in the
cycle, and that alignment moves whenever the timing changes, so do not read a
clearance time of 0 s as a failure to preempt.

**Known gap.** There is no explicit recovery state after preemption. FHWA reports
real coordinated systems taking 30 seconds to 7 minutes to return to normal
operation. This prototype resumes immediately. At a single isolated intersection
with no coordination to recover, that is defensible, but say so rather than implying
the recovery problem does not exist.

**Deliberate exception.** An emergency hold is checked before the maximum green rule,
so an ambulance can hold a green past its maximum. That is what preemption does. It
is the only rule in the supervisor that can exceed maximum green.

## Pedestrians

The crossing has existed in the network since M1. What is new is pedestrian demand,
a walk interval served on demand, and a measured wait.

The walk interval is inserted only when someone is waiting, which is pedestrian
actuation rather than recall. With no pedestrian present, the east-west green runs
straight through and costs nothing.

Measured in the demonstration run:

| Quantity | Value |
| --- | --- |
| Walk intervals inserted on demand | 8 |
| Pedestrians who completed a crossing | 20 |
| Longest pedestrian wait observed | 179 s |
| Walk stage timeLoss, mean | 38.7 s |
| Walk stage timeLoss, maximum | 95.5 s |

**Emergency preemption made the worst pedestrian wait 2.5 times worse.** Before the
three ambulances preempted, the longest observed pedestrian wait in this scenario
was 73 s with 10 walk intervals served. With preemption it is 179 s with 8 walk
intervals. The cause is in the design: the MUTCD permits shortening or omitting
pedestrian intervals when entering preemption, the supervisor does exactly that, and
nothing gives pedestrians a floor to fall back on.

That is a real trade-off, measured rather than assumed, and it is worth putting in
front of judges rather than hiding. Ambulance response time was bought with
pedestrian wait. If the inclusion story matters, give pedestrians their own floor
and measure what it costs the ambulances.

**Use `timeLoss`, not `waitingTime`.** Every pedestrian in these runs has
`waitingTime="0.00"`, because in SUMO a person's `waitingTime` means time spent
waiting for a vehicle, as in public transport. It is not time spent waiting to cross.
The pedestrian delay metric is the walk stage `timeLoss`.

**A 179 s wait is long, and it is real.** Pedestrians are served once per cycle at
most, only on the east-west green, and not at all while an ambulance is being served.
The vehicle fairness floor is 90 s and does not apply to pedestrians.

**Routing pedestrians is harder than it looks.** The first version sent them from
`N2C` to `C2N`. Those two sidewalks meet again at the north end of the leg, so every
pedestrian took that short unsignalized detour, none ever reached the junction, and
the crossing went unused while the numbers looked fine. The trip now runs from `E2C`
to `C2W`, where the crossing is a 13 m path against a 300 m detour. If you change
pedestrian demand, check that they actually use the crossing before trusting any
pedestrian number.

## Bus

Priority is conditioned on lateness, not on the presence of a bus. The threshold is
in `src/config.py` and is currently 45 s behind schedule. A bus running to time gets
nothing.

Measured in the demonstration run:

| Bus | First seen | Against schedule | Priority |
| --- | --- | --- | --- |
| `bus_on_time` | t=121 s | 14 s early | not granted |
| `bus_late` | t=471 s | 51 s late | granted |

A late bus on the approach currently green gets its green extended, up to the
maximum. A late bus on the opposing approach gets an early green, after the current
minimum green and the full clearance intervals. The request is never allowed to skip
a pedestrian interval or shorten a clearance interval, and it can be denied.

Schedules live in `BUS_SCHEDULE` in `src/config.py`. Lateness is the current time
minus the scheduled arrival at the stop line.

## The backup, for when the system breaks

Two different failures, two different fallbacks, because they are not the same problem.

**The controller fails.** Its output is missing, out of range, or not a valid action.
The detectors are still healthy, so the supervisor falls back to a gap-based rule
that holds the green while vehicles are still queued and gives it up when they are
not. This is the `fallback_actuated` mode.

**The detectors fail.** The supervisor falls back to the fixed-time plan, not to the
gap-based rule, because gap-based control needs the detector data that just failed.
This is the `fallback_fixed` mode. The fairness floor is also suspended in this mode,
because the waits it reads would be stale. The fixed plan serves both groups every
cycle, which is the fairness guarantee while blind.

Data older than `SENSOR_STALENESS_LIMIT_SECONDS`, currently 5 s, counts as failed.

Measured in the demonstration run, with the detectors taken offline from t=700 to
t=780 s:

| Mode | Steps | Share |
| --- | --- | --- |
| `normal` | 824 | 91.6% |
| `fallback_fixed` | 76 | 8.4% |

One activation, and the controller returned to normal operation when the data came
back.

**Priority requests survive a detector failure.** Bus and ambulance requests come
from a separate feed, modelled on a transponder or an automatic vehicle location
system rather than loop detectors. An ambulance is still served when the loops are
dead. That is a modelling assumption and it is worth stating out loud, because it is
the difference between a fallback that is useful and one that is merely safe.

## Override rate

The supervisor counts how often it changed the controller's request. In the
demonstration run it was 5 of 699 decisions, which is 0.7 percent, because a
fixed-time controller rarely asks for anything the supervisor disagrees with.

It is not always that low. Measured at M4 on the held-out seeds, max-pressure runs
at a 45 percent override rate on `balanced` and 80 percent on `heavy`, because it
asks to switch constantly and the supervisor holds it at minimum green. Where the
rate is that high the supervisor is shaping the outcome and the controller is partly
being credited for the structure around it. Report it beside every result.
