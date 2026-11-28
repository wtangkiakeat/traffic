# Complete the traffic prototype

Historical M7 delivery record. Subsequent work achieved the delay-performance
target with an expert-assisted DQN. See [PERFORMANCE.md](PERFORMANCE.md).

Goal: finish M7 and the remaining work for the documented single-intersection prototype.

## Acceptance checks

- [x] Read poteto-mode, the applicable principles, and current M6 evidence.
- [x] Freeze the experiment in `M7_PROTOCOL.json` before new training and evaluation.
- [x] Resolve concrete release defects before freezing executable inputs.
- [x] Add a rerunnable M7 command and behavioral checks for crossed seed accounting.
- [x] Train five independent DQN policies with unchanged settings and full provenance.
- [x] Evaluate 640 main episodes and 80 fairness ablation episodes with complete demand accounting.
- [x] Keep historical and fresh confirmatory traffic separate in results and uncertainty estimates.
- [x] Verify replay contracts, seeded repeatability, feature behavior, and artifact hashes.
- [x] Regenerate reports and figures, inspect them, and audit the delivery independently.
- [x] Update the README, setup instructions, and CI smoke flow for the completed prototype.

## Design and sequencing

Use five standard training outputs, one episode CSV per learner, one baseline CSV,
and a separate ablation CSV. The existing CSV key remains valid. A single combined
CSV would overwrite policies that share a controller, scenario, and traffic seed.

Use a crossed learner-by-traffic matrix. The uncertainty calculation independently
resamples learners and a shared traffic sample. Treating every matrix cell as an
independent experiment would overstate precision. Historical traffic was already
inspected during M6. Fresh seeds 201 through 210 are generated once after protocol
freeze and receive no model-selection role.

The coupled M7 runner and analysis have one implementation owner. A separate
read-only release audit identifies concrete defects. Simulator processes use
separate output directories. Training runs use at most two worker processes.
Training and evaluation never write the same model or ledger concurrently.

The project can finish with a negative result. Max-pressure remains the comparison
target. An unmet performance target is reported separately from implementation and
experiment completion. M7 does not add a new road network or certify road use.

Decisions and evidence continue in `decisions.tsv`.

## Release fixes and review

Training now invalidates its completion marker before overwriting outputs. Saved
bundle checks bind the training CSV to the model and metadata. Simulator startup
and version lookup are inside cleanup. M7 mode inference occurs after status
invalidation, including malformed saved protocols. The latter regression failed
before the fix and passes afterward.

Executable fingerprints include the tests, network files, and Python source. The
study manifest also binds the raw protocol bytes. Default DQN inference uses the
protocol-first M7 learner rather than a legacy model. This choice does not select
the learner with the best evaluation score.

Comment review found no blocking issues. Independent correctness review checked
matrix identities, learner isolation, crossed uncertainty, and artifact hashing.
Its stale-status finding is fixed. Only same-vendor review is available.

## Principles and choices

- Foundational Thinking kept learner identity in the data layout before implementation.
- Prove It Works requires real training, reload, evaluation, and saved-artifact checks.
- Explain the Number separates traffic variation, learner variation, and historical traffic.
- Build the Lever produced one rerunnable study command and a simulation-free verifier.
- Laziness Protocol retained the existing simulator runner and learning algorithm.
- Test Behavior, Not Implementation checks missing rows, altered bundles, and failure status.
- Separate Before Serializing Shared State gave every learner its own model and ledger.
- Fix Root Causes repaired stale completion markers at the publication boundary.
- Sequence Work into Verifiable Units puts smoke and regression checks before the full study.

## Protocol revision before the full study

Version 1 is retained at `protocols/M7_v1.json`. Its acceptance rule wrongly treated
unserved demand as invalid experimental data. The 3,000-decision smoke policy with
fairness disabled lost five of 1,826 side-road trips. All episode files were present,
and collisions and teleports were zero. Rejecting this case would hide a legitimate
negative ablation result.

Version 2 keeps every trial, requires conserved whole-demand counters, and flags
completed-trip delay as censored when demand is unserved. Collision and teleport
checks remain strict. Training settings, learner seeds, traffic sets, and baseline
settings did not change. No model selection used the smoke outcome. This correction
precedes the full five-learner training and evaluation.

## Final measured result

The full run completed five independent 100,000-decision training runs, 640 main
episodes, 80 fairness ablations, six exact repeated episodes, and 86 behavioral
checks. Model parameters are finite. All checkpoint, log, route, source, and report
hashes are recorded. Current evidence passed `--verify-only` without simulation.

All main-study demand completed. The fairness-off DQN heavy-demand ablation left
six vehicles uninserted. Those six remain in the ledger, and the affected delay
comparison is censored. Collisions, teleports, and unfinished trips are zero.

Mean confirmatory DQN excess delay versus max-pressure is 3.36 s for balanced,
14.28 s for heavy, 0.47 s for side-road, and 0.53 s for uneven demand. The latter two
descriptive intervals overlap zero. The performance target is unmet. No checkpoint
or seed was selected using these results. Learner 0 remains the default by protocol
order. These data do not establish an optimized RL algorithm or road deployment.

Results are in `results/m7/report.md`, `summary.json`, and `comparison.png`.
The certificate is `results/m7/verification.json`. The current M0 through M7
implementation and experiment workflow are complete. Additional roads, learned
priority behavior, and public-road deployment are outside this prototype's scope.

## Independent handoff audit

The independent final audit passed all 49 artifact hashes, every recorded source,
network, route, protocol, model, and training-log hash, and all prescribed episode
identities. It regenerated the summary, report, and figure byte-for-byte from the
raw ledgers. Checkpoint internals and training seed isolation also passed.

The saved-evidence command was separately verified to import neither simulator nor
learning runtimes. The default DQN CLI resolved learner 0 and reproduced its
recorded metrics. Filename aliases with and without `.zip` refer to the same model;
the comparison normalizes that path rather than treating its text as behavior.

No blocking review flags remain. The negative DQN outcome, recorded protocol
revision, limited five-seed/one-network scope, and unrun hosted CI remain explicit.
Only same-vendor independent review was available. Source and results remain local;
no commit, push, deployment, or external message was requested or performed.
