# The intersection network

Built at M1. One four-way signalized junction, called `C`.

Rebuild it after editing any of the plain XML inputs:

```powershell
netconvert --node-files=intersection.nod.xml --edge-files=intersection.edg.xml --connection-files=intersection.con.xml --sidewalks.guess --walkingareas --no-turnarounds --tls.default-type static -o intersection.net.xml
```

The plain XML files are the source. `intersection.net.xml` is generated, and you
should read it rather than edit it. Opening the network in netedit and saving will
overwrite the generated file and silently diverge from the inputs, so if you edit in
netedit, port the change back into the plain XML.

## Layout

Four legs of 150 m, two vehicle lanes per direction, 13.89 m/s which is 50 km/h.
`netconvert` guessed a sidewalk on every edge, so on each approach lane 0 is the
sidewalk and the vehicle lanes are 1 and 2. Lane 1 is the rightmost vehicle lane and
takes right turns plus through traffic. Lane 2 is the leftmost and takes through
traffic plus left turns. U-turns are disabled.

One marked pedestrian crossing sits on the north leg, across the north-south
roadway, so pedestrians using it walk east to west. It conflicts with north-south
vehicle movements and runs concurrently with the east-west green.

The crossing exists now, with pedestrian demand at zero, on purpose. SUMO gives
pedestrian crossings the last indices in the signal state string. Adding a crossing
later lengthens that string, which breaks any stored action or observation encoding
and makes earlier results incomparable. The network supports pedestrians from M1.
The demand arrives in the strong version.

## Signal state string

17 characters. `src/phases.py` is the authoritative map and it prints itself:

```powershell
.\.venv\Scripts\python.exe src\phases.py
```

```
index   0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 13 14 15 | 16
approach  N2C      |   E2C      |   S2C      |    W2C      | crossing
movement  R  T  T  L | R  T  T  L | R  T  T  L | R  T  T  L | north leg
```

Left turns are permissive, written as lowercase `g`, and yield to the opposing
through movement. Index 4 and index 15 are also permissive, because both enter edge
`C2N` and therefore cross the pedestrian crossing.

## Programs

Three programs live in `intersection.add.xml`, alongside the default program `0`
that netconvert generated. Switch between them with `traci.trafficlight.setProgram`.

| Program | Use |
| --- | --- |
| `fixed` | Fixed-time, crossing never served. The MVP baseline while pedestrian demand is zero, and the fallback when detector data goes stale. |
| `fixed_ped` | Fixed-time with a 7 s walk interval and 12 s pedestrian clearance every cycle, which is pedestrian recall. Use when pedestrian demand is switched on. |
| `actuated` | Gap-based actuated. `minDur` and `maxDur` are set on every green, because `maxDur` silently defaults to `duration` when `minDur` is absent, which produces a fixed timer wearing an actuated label. |

Both fixed programs have a 72 s cycle, so they stay comparable.

All timing values are computed, not chosen. The derivations and their sources are in
the header of `intersection.add.xml` and in `src/phases.py`.

## Two known issues, neither resolved at M1

**SUMO warns that index 16 has no green phase** in the `fixed` and `actuated`
programs. That is correct and intended, since neither program serves the crossing.
The consequence is a foot-gun: running either program with pedestrian demand above
zero leaves pedestrians waiting forever. M3 should make `run_experiment.py` refuse
that combination rather than rely on everyone remembering.

**Actuation symmetry is unverified.** `scripts/verify_m1.py` confirms the actuated
program really actuates, with green durations varying between 10 and 28 s against a
50 s maximum. It does not confirm that both approaches on an axis drive that
actuation. SUMO only lets a detector extend a phase where all of its lane's
connections have unconditional green `G`, and on the east-west phase both `E2C`
lanes have a permissive connection, index 4 and index 7. So the east-west green may
be gapping out on the westbound approach alone. Check this at M4 before tuning,
because a baseline that only sees half its traffic is not a fair baseline.

## Verifying

```powershell
.\.venv\Scripts\python.exe scripts\verify_m1.py
```

It runs all three programs and checks the state string width, the transition rules
for vehicle signals, the pedestrian clearance time, and whether the actuated program
is actuating. It prints PASS or FAIL and exits non-zero on failure.

Visual confirmation is not automated. Driving sumo-gui from TraCI produced blank
screenshots and stalled twice, so that attempt was removed rather than left broken.
Look at it by hand instead:

```powershell
.\.venv\Scripts\sumo-gui.exe -n scenarios\net\intersection.net.xml -a scenarios\net\intersection.add.xml -r scratch\m1.rou.xml
```
