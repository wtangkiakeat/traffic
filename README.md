# Adaptive traffic signal prototype

One four-way signalized intersection in SUMO, controlled from Python, built to
compare controllers honestly rather than to win a demo.

The design idea is the split. A controller returns `HOLD` or `REQUEST_SWITCH` and
nothing else. A safety supervisor turns that request into a signal transition and is
the only code that writes a signal state. A learned policy therefore cannot produce
an unsafe signal, because the action space contains no signal colours to produce.

## Start here

```powershell
. .\scripts\env.ps1                                  # every new shell needs this
.\.venv\Scripts\python.exe tests\test_supervisor.py  # 28 checks, no simulator, ~1 s
.\.venv\Scripts\python.exe scripts\make_table.py     # the current results table
```

New machine: see [SETUP.md](SETUP.md).

## Where things are

| Path | What |
| --- | --- |
| `src/phases.py` | The signal state string map and the legal transition table. Self-checks on import. |
| `src/supervisor.py` | Minimum and maximum green, clearance intervals, fairness, bus priority, emergency preemption, both fallbacks. |
| `src/observation.py` | The typed interface between a controller and everything else. |
| `src/adapter.py` | The only module that imports traci. |
| `src/metrics.py` | Metric definitions and the two CSV schemas. Read this before quoting a number. |
| `src/controllers/` | Controllers. Currently fixed-time. |
| `scenarios/net/` | The network, built from plain XML. See its [README](scenarios/net/README.md). |
| `scenarios/routes/` | 120 committed route files, 4 scenarios by 30 seeds. |
| `scripts/` | Environment, route generation, the experiment runner, the table builder. |
| `results/` | `episodes.csv`, `results_table.md`, the feature event log. |

## Status

| Milestone | State |
| --- | --- |
| M0 environment | done |
| M1 network and phase plan | done |
| M2 demand and scenarios | done, 120 route files, reproducible |
| M3 metrics harness and fixed-time baseline | done, 40 runs, table generated |
| M4 tuned actuated and max-pressure baselines | done, max-pressure is the bar to beat |
| M5 safety, fairness, watchdog | done, 28 tests, equality check passed after a timing fix |
| M6 DQN agent | not started |
| M7 evaluation | not started |
| Ambulance, pedestrians, bus, backup | demonstrated, see [FEATURES.md](FEATURES.md) |

## Reproducing everything

```powershell
.\.venv\Scripts\python.exe scripts\make_routes.py --all
```

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --controller fixed_time --scenarios all --seeds eval
```

```powershell
.\.venv\Scripts\python.exe scripts\make_table.py
```

Route generation is deterministic per seed and the runner reproduces every metric
exactly, so these three commands regenerate every number in the results table.

## Rules that keep the comparison honest

1. Controllers never import traci. If a controller needs something an `Observation`
   does not carry, the `Observation` is wrong.
2. Route files are generated once, committed, and never edited by hand. Every arm
   sees the same traffic for a given scenario and seed.
3. Every arm runs through `run_experiment.py`. A controller that runs only in a
   personal notebook does not exist.
4. `--time-to-teleport` is negative, so SUMO never deletes the worst trips.
   `unfinished` and `teleports` are columns in the table, not footnotes.
5. Tune on the training seeds, 1 to 20. Report on the held-out seeds, 101 to 110.
6. The override rate goes beside every controller result.

## What is not true yet

There is no learned policy. The table compares three hand-written controllers, and
max-pressure is currently the best of them. Every percentage in
`results/results_table.md` is against fixed-time on this network with this demand,
and transfers to nothing else.

The bar for M6 is max-pressure, not fixed-time. Beating a fixed timer would prove
very little, and max-pressure already beats one by 16 to 75 percent depending on
the scenario.
