# Reproduce the final prototype study

Use Python 3.12 and install `requirements-rl.txt` as described in [SETUP.md](SETUP.md).
Run every command from the project root.

## Run the study

```sh
source scripts/env.sh
python scripts/run_m7.py --jobs 2
```

The default study follows [M7_PROTOCOL.json](M7_PROTOCOL.json). It trains five
policies for 100,000 decisions each, then evaluates historical and confirmatory
traffic separately. Baselines run once per traffic case. Each policy keeps its own
CSV so learner seeds cannot overwrite one another. The fairness ablation uses the
first learner seed and does not turn off clearance or minimum-green rules.

The default output directory is `results/m7`. Use a different output directory for
a separate study. Existing results are eligible for reuse only when their protocol,
source, input, and artifact checks pass. A source change requires a fresh study.

## Run a smoke check

```sh
python scripts/run_m7.py --smoke --out-dir scratch/m7_smoke --jobs 2
```

Smoke mode exercises two learner seeds with a smaller training budget and traffic
sample. Its reports identify it as a smoke check. Smoke results cannot establish
the full protocol's conclusions.

## Check saved evidence

```sh
python scripts/run_m7.py --verify-only --out-dir results/m7
```

This command checks persisted artifacts without training or simulation. Read the
study report for the measured performance outcome. A verified experiment can have
a negative performance result.

## Interpret the comparison

The primary result is DQN delay minus tuned max-pressure delay on matching traffic
seeds. Positive values mean higher DQN delay. The report separates historical
traffic, which was inspected during M6, from fresh confirmatory traffic.

The uncertainty calculation resamples learner seeds and traffic seeds as crossed
factors. All learners share the same resampled traffic cases. The report does not
treat all learner-by-traffic cells as independent observations. Its intervals are
descriptive and do not establish a multiple-comparison-corrected superiority claim.

The study covers one simulated junction and four demand patterns. Priority vehicle,
pedestrian, and failure behavior comes from the supervisor. The feature checks
verify that behavior separately. The DQN was not trained on those features.

The row-and-column resampling layout follows [Owen's pigeonhole bootstrap](https://arxiv.org/abs/0712.1111).
That paper explains why separately resampling crossed factors matters. The small
learner sample here still limits the precision of the reported intervals.

Uninserted and unfinished vehicles are reported as controller outcomes. They are
not removed from the study. The report marks completed-trip delay as censored when
a paired controller leaves demand unserved. A lower censored delay does not count
as a valid win. Demand conservation, collision, and teleport checks remain strict.
