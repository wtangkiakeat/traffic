# Adaptive traffic signal prototype

The latest expert-assisted DQN meets the predefined delay target on untouched
traffic. Scenario-balanced mean time loss falls 10.00%, from 20.25 s to 18.23 s.
Read [the performance result](results/performance/final/report.md),
[the comparison figure](results/performance/final/comparison.png), and
[the method and trade-offs](PERFORMANCE.md).

One four-way intersection in SUMO, controlled from Python. The project compares
fixed-time, actuated, max-pressure, and DQN controllers on identical traffic.
A controller requests `HOLD` or `REQUEST_SWITCH`. The supervisor owns signal
states, clearance intervals, priority rules, and fallback control.

## Run locally

Run these commands from the project root. See [SETUP.md](SETUP.md) for dependencies
and Windows commands.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
source scripts/env.sh
python tests/test_supervisor.py
python scripts/demo_features.py
```

For the animated feature demo on macOS, start XQuartz, then run:

```sh
DISPLAY=:0 python scripts/demo_features.py --gui
```

The GUI delay defaults to 100 ms per simulated second. Set `--delay 250` to slow it.

## Complete M7 study

```sh
python scripts/run_m7.py --jobs 2
python scripts/run_m7.py --verify-only --out-dir results/m7
```

The study follows [M7_PROTOCOL.json](M7_PROTOCOL.json). Five independent learner
seeds train for 100,000 decisions each. The three tuned baselines and all five
policies then see identical traffic. Historical seeds 101 through 110 are reported
separately from confirmatory seeds 201 through 210. No model is selected using
these results.

The full protocol has 640 main episodes and 80 fairness ablations. Each learner
keeps a separate episode CSV. The report uses a crossed learner-by-traffic bootstrap
with descriptive intervals. It does not count each matrix cell as independent
training evidence.

Read [the reproduction guide](M7_GUIDE.md) for smoke runs, output checks, and the
statistical interpretation. The current acceptance record is
[M7_COMPLETION.md](M7_COMPLETION.md). M6's earlier single-learner record remains in
[ENGINEERING.md](ENGINEERING.md) and `results/m6/`.

## Verify the improved policy

```sh
bash scripts/verify_performance.sh
```

This reads saved evidence and checks the frozen target and hashes. It runs no
simulator or training. The selected algorithm uses observed moving presence,
teacher initialization, and actual duration-aware DQN updates. Inference calls
only the trained Q network. Teacher behavior is not a runtime fallback.

The final comparison contains 80 baseline episodes and 240 learned-policy episodes
across three learner seeds and untouched traffic seeds 301 through 320. All four
scenario means improve. Worst-approach wait improves on balanced and heavy traffic,
but increases by 1.26 s on side-road and 2.27 s on uneven traffic. The result is a
delay improvement, not a Pareto improvement or a from-scratch DQN claim.

Development also showed that the teacher clone was stronger than the TD-refined
network. The evidence supports this complete expert-assisted pipeline and does not
isolate an improvement caused by TD refinement alone. Earlier negative M6 and M7
results remain visible.

## Train and inspect one policy

```sh
python scripts/train_dqn.py --timesteps 100000 --tag local --seed 0
python scripts/verify_project.py --policy results/local_policy --out-dir scratch/local_verification
```

Training writes a checkpoint, a CSV log, and metadata with the model hash, input
hashes, package versions, and actual training routes. Existing outputs require a
new tag or explicit `--overwrite`. An interrupted overwrite leaves incomplete
metadata. Verification checks the training CSV hash as well as the checkpoint.

The DQN sees 13 normalized features and chooses between two actions. Training
queries it only when the supervisor can honor either action. Reward sums costs
across every simulated second until the next decision. The finite return uses
`gamma=1` and disables time-limit bootstrapping. An overridden agent action fails
training. Training routes use seeds 1 through 20 only.

The old `results/dqn_policy.zip` and M6 checkpoint are historical artifacts. New
M7 checkpoints are isolated under `results/m7/models/`. Their historical reports
retain the fingerprints of the code that produced them.

Default DQN inference uses performance learner 0 by protocol order, not by evaluation score.
Individual experiments write to `results/experiments/` unless you pass `--out`.
For one experiment:

```sh
python scripts/run_experiment.py --controller max_pressure --scenarios balanced --seeds 101 --out scratch/one_episode.csv
```

The tuned defaults are `ACT_MAX_GAP=2.0` and `MP_MARGIN=2`, selected on training
seeds 1 through 3 in [the tuning log](results/tuning_log.md). Effective settings
are recorded in every row. Max-pressure is the performance comparison target.

## Verification and status

The documented single-intersection prototype is complete through M7.

- M0 and M1 cover the installed simulator, network, and legal signal programs.
- M2 has 240 deterministic benchmark route files plus the feature scenario.
- M3 and M4 provide conserved-demand metrics and the tuned baseline comparison.
- M5 verifies the supervisor, priority rules, fairness, and fallbacks.
- M6 trains, saves, reloads, and records the provenance of DQN policies.
- M7 covers five learner seeds, historical and fresh traffic, crossed uncertainty,
  fairness ablations, exact repeats, and a saved-artifact verifier.

The final study passed 86 behavioral checks, 640 main episodes, 80 ablations, and
six deterministic repeats. All five checkpoints completed 100,000 decisions with
zero agent-action overrides. All main-study demand completed. Six vehicles were
uninserted in the fairness-off DQN heavy-demand ablation; its delay comparison is
marked censored. Collision and teleport counts were zero throughout the study.

The original M7 DQN did not meet the target. On its confirmatory traffic, mean DQN delay
exceeded max-pressure by 3.36 s on balanced, 14.28 s on heavy, 0.47 s on side-road,
and 0.53 s on uneven demand. The side-road and uneven descriptive intervals overlap
zero. This result applies to the recorded configuration and training budget. It
is not a claim that every DQN implementation must lose.

Read [the historical M7 study report](results/m7/report.md),
[the comparison figure](results/m7/comparison.png), and
[the verification certificate](results/m7/verification.json).
The M6 evidence remains available as a historical single-learner result.

GitHub Actions runs the same behavioral checks and M7 smoke command. Hosted CI
execution is separate from locally verified commands.

## Source map

- `src/phases.py` defines signal strings and legal transitions.
- `src/supervisor.py` applies timing, fairness, priorities, and fallbacks.
- `src/adapter.py` reads and writes SUMO state.
- `src/observation.py` defines controller inputs and actions.
- `src/controllers/` contains all four controllers.
- `src/env.py` and `src/features.py` define training transitions and observations.
- `src/metrics.py` defines delay, demand, and safety counters.
- `scripts/train_dqn.py` trains and records the model.
- `scripts/verify_project.py` checks one policy and supervisor features.
- `scripts/run_m7.py` reproduces the final study and audits its saved artifacts.
- `src/m7_analysis.py` validates the complete matrix and computes comparisons.
- `src/training_artifacts.py` verifies model, metadata, and training-log integrity.

## Limits of the comparison

Every controller uses the same supervisor, routes, detector refresh interval,
simulation cap, and disabled teleporting. The supervisor override rate belongs
beside delay. A high rate means the supervisor changed many controller requests.

Delay means use completed trips departing after the 300-second warmup. Demand,
uninserted vehicles, unfinished trips, and safety counters cover the whole episode.
Throughput divides the measured cohort's completed trips by actual simulation end
minus warmup. Read those counters beside delay to detect missing or blocked demand.

At this isolated junction, downstream queues are zero. Max-pressure therefore
reduces to selecting the larger incoming queue. Beating fixed-time alone does not
meet the project's performance target. DQN must be compared with tuned max-pressure.

The training scenarios contain no pedestrians, buses, ambulances, or detector
failures. Their behavior comes from the supervisor, demonstrated separately in
[FEATURES.md](FEATURES.md). Pedestrians have no fairness guarantee; the feature demo
observes a 179-second maximum wait. Signal logic tests do not certify a real junction.
