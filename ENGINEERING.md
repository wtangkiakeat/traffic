# M6 completion and verification

Historical record of the M6 run. See [M7_COMPLETION.md](M7_COMPLETION.md) for the
subsequent release fixes and final evaluation. Source fingerprints here identify
the earlier run, rather than the evolving M7 code.

Goal: finish the DQN training path described in README and verify its results against the same simulator and supervisor as the baselines.

## Completion criteria

- Training uses training seeds only and writes a reloadable model with its configuration and input hashes.
- An agent action in replay is the action executed by the supervisor.
- Reward accounts for the simulated interval; natural completion and the time limit have distinct outcomes.
- Freshly trained and reloaded policies run through the common experiment runner.
- Tests cover the identified faults. Live verification covers all four scenarios and the feature demonstration.
- Evaluation reports all ten held-out seeds per scenario, valid override rates, missing demand, and a measured time window.
- README distinguishes implemented M6 from evidence of beating max-pressure. An unsuccessful comparison stays visible.

## Work sequence

- [x] Read poteto-mode and its applicable principles.
- [x] Audit the training environment and experiment metrics independently.
- [x] Capture failing behavioral checks before fixes.
- [x] Fix training semantics and write training provenance.
- [x] Fix measurement and repeatable output generation.
- [x] Run simulator checks and fresh training, then reload and evaluate.
- [x] Review the diff independently and rerun affected checks.
- [x] Update setup, milestone status, and limitations from the measured evidence.

## Throughput checkpoint

- Blocking first steps: audit and reproduce faults before changing reward or metrics.
- Independent workstreams: read-only training and metric audits run concurrently.
- Shared mutable state: one writer per implementation area, isolated simulator output directories, sequential experiment rows.
- Smallest safe decomposition: one owner for the coupled environment and trainer; one owner for metrics and experiment verification.

## Experiment contract

Freeze training settings before held-out evaluation. Baseline tuning may use seeds 1 through 20. Evaluation uses seeds 101 through 110 on identical committed routes, with the same SUMO version and supervisor. Report per-scenario paired results and seed ranges. A single trained policy cannot establish robustness across training seeds. Runtime is recorded for reproducibility, not used to claim a speed improvement.

Decisions and evidence are recorded in `decisions.tsv`.

## Architecture decisions

Keep the existing 13-feature observation and two-action interface. A decision-only
transition contains a reward summed over its simulated seconds. A finite episode
uses an undiscounted return and disables timeout bootstrapping. A custom replay
buffer with duration-dependent discounting would add another learning algorithm
without being necessary for this bounded task.

Keep episode records as dictionaries with one explicit CSV schema. A dataclass
conversion layer would duplicate the existing parser and report boundaries.
Validate simulator output at those boundaries, then keep the comparisons paired.

## Principles and concrete choices

- Foundational Thinking defined the transition and episode record before edits.
- Fix Root Causes removed duration averaging and repaired whole-demand accounting.
- Prove It Works required fresh training, model reload, and actual SUMO execution.
- Explain the Number separated completed-trip delay from demand loss and actual duration.
- Build the Lever produced `scripts/verify_project.py` as the repeatable check.
- Test Behavior, Not Implementation produced checks for costs, termination, and reruns.
- Boundary Discipline put malformed-output checks in the XML, CSV, and report readers.
- Separate Before Serializing Shared State gave each simulator run its own output directory.
- Laziness Protocol retained standard DQN and the existing controller interface.
- Model the Domain kept signal transitions in the supervisor and controller choices in a registry.
- Sequence Work into Verifiable Units put failing checks before fixes and smoke runs before full training.

## Review

An independent agent found two additional faults. Comparison fingerprints omitted
network XML files. Failed reruns could retain an old successful verification JSON.
Both now have regression checks in `tests/test_runner.py`. A separate comment review
found no stale added comments. Cross-vendor review is unavailable in this session.

## Verified result

The fresh checkpoint completed 100,000 decisions, 24,500 optimizer updates, and 80
training episodes covering every configured scenario and seed pair. No agent action
was overridden. `results/m6_metadata.json` binds the model and input files to this run.

The current verifier passed 63 behavioral checks, all 120 route comparisons, native
signal checks, the feature demonstration, 160 held-out episodes, and three exact
repeats excluding wall-clock duration. Every demanded vehicle completed its trip.
Unfinished trips, uninserted demand, teleports, and collisions are zero.

M6's training implementation is verified. Its performance target is unmet. The
new policy loses to tuned max-pressure on all 40 paired traffic seeds. Mean DQN
excess delay and paired seed ranges are 3.96 s [3.27, 4.85] for balanced, 15.82 s
[7.05, 32.46] for heavy, 5.79 s [1.81, 19.02] for side-road, and 2.17 s [1.14, 5.63]
for uneven demand. These ranges describe traffic-seed variation, not uncertainty
across independently trained models. The constrained two-action interface and
supervisor limit the policy's choices. Training reward is a queue-cost objective,
not the evaluation's trip time-loss metric. This run does not isolate which
learning choice limits performance. No speed or optimality claim is made.

The result stays negative. Further model selection needs a validation split within
the training pool, independent learner seeds, and an evaluation plan fixed before
new held-out measurements. M7 remains incomplete. Pedestrian reward behavior is
untrained and no real-world safety or transfer claim is supported.

## Reproduce the evidence

Run `python scripts/verify_project.py --policy results/m6_policy` after sourcing the
environment. The ledger and checks are in `results/m6/`. The generated report is
`results/results_table.md`. Training data is `results/training_m6.csv`.

The GitHub Actions workflow is configured but has not run on a hosted runner in
this session. Changes remain local. No commit or push was requested.
