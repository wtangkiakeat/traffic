# M7 evaluation

The experiment completed 640 main episodes and 80 fairness ablations.

Learner seeds: `[0, 1, 2, 3, 4]`.
Some policies left demand uninserted or unfinished. These outcomes remain in the study.
Unfinished=0, uninserted=6, running=0, waiting=0 across all episode rows.
Collision and teleport counters are zero.

Delay is conditional on completed trips. A censored comparison cannot establish a delay win.
DQN minus tuned max-pressure is paired by scenario and traffic seed. Negative means lower conditional DQN delay.
All prescribed seeds remain in each matrix, including policies with incomplete demand.
The 95% descriptive interval independently resamples learners and a shared traffic sample.
It is not a formal or multiplicity-adjusted superiority test.
Method reference: [Owen, 2007](https://arxiv.org/abs/0712.1111), separate row and column resampling.

## Historical traffic

| scenario | DQN delay (s) | max-pressure delay (s) | paired difference (s) | descriptive 95% interval (s) | lower conditional-delay pairs | delay comparison | DQN uninserted / unfinished | max-pressure uninserted / unfinished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | 16.88 | 13.57 | +3.31 | [+2.26, +4.51] | 0/50 | complete demand | 0 / 0 | 0 / 0 |
| heavy | 56.84 | 41.60 | +15.23 | [+9.84, +21.46] | 2/50 | complete demand | 0 / 0 | 0 / 0 |
| side_road | 12.86 | 10.97 | +1.89 | [+0.46, +4.26] | 8/50 | complete demand | 0 / 0 | 0 / 0 |
| uneven | 14.65 | 13.87 | +0.79 | [-0.14, +1.93] | 18/50 | complete demand | 0 / 0 | 0 / 0 |

Completion counts total actual episode rows: DQN has one row per learner and traffic seed; max-pressure has one per traffic seed.
Learner ranges, traffic ranges, per-learner completion counters, and secondary metrics are in `summary.json`.

## Confirmatory traffic

| scenario | DQN delay (s) | max-pressure delay (s) | paired difference (s) | descriptive 95% interval (s) | lower conditional-delay pairs | delay comparison | DQN uninserted / unfinished | max-pressure uninserted / unfinished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | 17.03 | 13.68 | +3.36 | [+2.34, +4.48] | 0/50 | complete demand | 0 / 0 | 0 / 0 |
| heavy | 54.59 | 40.31 | +14.28 | [+9.41, +19.62] | 1/50 | complete demand | 0 / 0 | 0 / 0 |
| side_road | 12.33 | 11.86 | +0.47 | [-0.71, +1.93] | 26/50 | complete demand | 0 / 0 | 0 / 0 |
| uneven | 14.56 | 14.03 | +0.53 | [-0.11, +1.27] | 19/50 | complete demand | 0 / 0 | 0 / 0 |

Completion counts total actual episode rows: DQN has one row per learner and traffic seed; max-pressure has one per traffic seed.
Learner ranges, traffic ranges, per-learner completion counters, and secondary metrics are in `summary.json`.

## Fairness ablation

The fairness rule is disabled only for max-pressure and learner seed 0 on confirmatory traffic.
Safety timing and clearance rules remain enabled. Values below are fairness-off minus fairness-on.
Count differences are totals across traffic seeds; delay differences are seed means.

| controller | scenario | conditional delay difference (s) | worst-approach wait difference (s) | uninserted difference | unfinished difference | delay comparison |
| --- | --- | --- | --- | --- | --- | --- |
| max_pressure | balanced | +0.00 | +0.00 | +0 | +0 | complete demand |
| max_pressure | heavy | +0.00 | +0.00 | +0 | +0 | complete demand |
| max_pressure | side_road | +0.00 | +0.00 | +0 | +0 | complete demand |
| max_pressure | uneven | +0.00 | +0.00 | +0 | +0 | complete demand |
| dqn | balanced | +0.24 | +0.34 | +0 | +0 | complete demand |
| dqn | heavy | +10.75 | +30.96 | +6 | +0 | censored |
| dqn | side_road | +21.85 | +12.58 | +0 | +0 | complete demand |
| dqn | uneven | +1.74 | +0.52 | +0 | +0 | complete demand |

## Limits

- One isolated road network.
- Historical traffic results had already been inspected.
- Confirmatory traffic has no model-selection role.
- The small learner-seed count limits training-variation precision.
- Pedestrians, priority vehicles and sensor faults are supervisor features, not learned behavior.
- These simulations do not certify road safety.

The performance target and experiment completion are separate. A complete study may retain a negative DQN result.
