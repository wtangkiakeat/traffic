# Achieve the learned-controller performance goal

Goal: train a learned DQN that beats tuned max-pressure and verify it on untouched traffic.
The previous workflow completion did not satisfy this goal. It remains open.

- [x] Read the hillclimb and prototype playbooks and inspect the existing learning loop.
- [x] Freeze training, validation, sealed evaluation sets, and measurable acceptance.
- [x] Diagnose behavior using training-only observations and contrasting controls.
- [x] Run at least three training-only improvement attempts and preserve every outcome.
- [x] Select using seeds 16 through 20, with no use of earlier evaluation results.
- [x] Freeze the algorithm and three learner checkpoints before opening seeds 301 through 320.
- [x] Require at least 5% mean delay improvement, no scenario worse by more than 2%, a paired interval below zero, and complete safe demand accounting.
- [x] Review implementation and verify the actual selected policy and final data independently.

The data shape stays a supervisor-controlled two-action observation transition.
Experiments may add an explicitly versioned feature encoder and a duration-aware
DQN target. A teacher can initialize network weights, but inference must use the
trained network and actual Bellman updates must be performed. Heuristic prototype
results are diagnostic evidence, not a DQN achievement.

A throwaway presence-based controller probes whether information missing from the
old feature vector can improve decisions. Separate learning probes will test reward
alignment and target conditioning. Historical M6/M7 artifacts remain unchanged.

The acceptance predicate in `PERFORMANCE_PROTOCOL.json` is separate from software
verification. Passing tests or completing an experiment does not close this goal.
Decision records continue in `decisions.tsv`.

## Selected procedure before final evaluation

Four actual learning attempts were measured on validation seeds 16 through 20.
A cold linear DQN was poor. Teacher-warmstarted queue-cost refinement improved
mean delay by 3.25%, below the target. Delay-cost refinement with per-second gamma
0.99 improved 7.99%, and gamma 0.995 improved 8.06% in development.

The selected procedure uses a phase-relative presence encoder, a linear Q network,
and an explicitly disclosed presence-and-wait teacher. A least-squares warmstart
fits demonstrated discounted returns and action differences. The network then
receives 10,000 real decision transitions and 2,500 DQN Bellman updates with
learning rate 0.00002. Replay discounts by executed simulated duration.

The teacher clone was better than the refined network in development. Therefore
any final gain is attributed to this complete expert-assisted pipeline. The data
do not establish an isolated benefit of TD refinement or a from-scratch DQN win.
Inference reads the saved network and current observations only. It does not call
the teacher or inspect traffic files.

All three independently refined learners passed validation together at 7.68%
lower mean delay. Their checkpoints and the original 5%/2%/interval/safety target
were frozen in `PERFORMANCE_SELECTION.json` before 80 final route files were
generated. No learner seed or final checkpoint may be dropped from the result.

## Untouched evaluation

The final procedure meets the predefined delay target. Across all three learners,
mean time loss averaged equally over four scenarios and twenty traffic seeds falls
from 20.253125 s to 18.227125 s, a 10.0034% improvement. The paired mean difference
is -2.026 s. The descriptive crossed learner/traffic interval is [-2.4843, -1.5469] s.
All four scenario means improve, by 9.84%, 9.97%, 6.60%, and 13.06% respectively.

Worst-approach wait improves by 0.73 s on balanced and 0.70 s on heavy traffic. It
worsens by 1.26 s on side-road and 2.27 s on uneven traffic. This trade-off remains
visible. All 320 final episodes conserve demand, with zero uninserted or unfinished
vehicles, collisions, or teleports. The safety supervisor is unchanged.

The selected policies use a linear Q network with an expert-assisted initialization,
followed by 2,500 genuine DQN updates per learner. The final network is the executed
controller. Presence, queue, wait, elapsed time, and remaining time are current
observations. No future route data or teacher decisions are available at inference.

The teacher clone's stronger development performance means the observed gain is
attributed to the complete pipeline, rather than an isolated benefit of DQN TD
refinement. No from-scratch learning or Pareto-dominance claim is supported.

## Evidence and reproduction

- `PERFORMANCE_PROTOCOL.json` defines the unchanged numerical target.
- `PERFORMANCE_SELECTION.json` freezes three checkpoints before final routes exist.
- `results/performance/development/` retains all measured learning attempts.
- `results/performance/dataset.json` signs training-only demonstrations and inputs.
- `results/performance/models/` contains three checkpoints, training logs, and metadata.
- `results/performance/validation/` records the pre-freeze validation gate.
- `results/performance/final/` contains all 320 raw rows and the recomputed result.

Run `bash scripts/verify_performance.sh` to verify the delivered bundle without
training or simulation. To reproduce training, use the frozen parameters in the
protocol with `scripts/improve_dqn.py collect` and `train` in a separate experiment
copy. Preserve this sealed result. Do not use seeds 301 through 320 to select a
replacement policy. A new selection requires another untouched evaluation plan.

## Final verification

Independent review recomputed all 320 rows, the crossed interval, every model and
input hash, actual Adam update counts, and the freeze-before-generation sequence.
All three saved linear Q policies contain finite weights and nonzero changes from
their clones. The report passes saved-evidence verification. All 16 repeated
scenario episodes match every metric except wall clock. The current test gate has
108 passing behavioral checks. The default DQN CLI loads the selected learner 0.

The result remains limited to three learners, one junction, and this demand family.
Hosted CI has not been run. Source and results remain local, without a commit,
push, deployment, or external message. The earlier negative M6/M7 results remain
preserved rather than being replaced by the new win.
