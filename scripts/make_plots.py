"""Plots from the committed CSVs. Nothing is computed here that is not in them.

Produces:
  results/training_curve.png      penalty per episode, one line per scenario
  results/reward_terms.png        each reward term over training
  results/approach_waits.png      per-approach mean wait by controller

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\make_plots.py
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = "results"
TRAINING = os.path.join(RESULTS, "training_m6.csv")
EPISODES = os.path.join(RESULTS, "m6", "episodes.csv")
APPROACHES = ("N2C", "E2C", "S2C", "W2C")


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def training_curve(rows):
    """One line per scenario. Episodes cycle through the scenarios, so a single
    line over all episodes would mostly show which scenario each episode was, not
    whether the policy improved."""
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(float(row["total_penalty"]))

    fig, axes = plt.subplots(1, len(by_scenario), figsize=(4 * len(by_scenario), 3.4),
                             sharex=False)
    if len(by_scenario) == 1:
        axes = [axes]
    for axis, scenario in zip(axes, sorted(by_scenario)):
        values = by_scenario[scenario]
        axis.plot(range(1, len(values) + 1), values, linewidth=1.0, color="#888888")
        if len(values) >= 5:
            window = max(3, len(values) // 8)
            smoothed = [sum(values[max(0, i - window):i + 1]) / len(values[max(0, i - window):i + 1])
                        for i in range(len(values))]
            axis.plot(range(1, len(values) + 1), smoothed, linewidth=2.0, color="#1f77b4")
        axis.set_title(scenario)
        axis.set_xlabel("episode on this scenario")
        axis.set_ylabel("total penalty (lower is better)")
        axis.grid(alpha=0.3)
    fig.suptitle("DQN training, penalty per episode. Each scenario plotted separately.")
    fig.tight_layout()
    out = os.path.join(RESULTS, "training_curve.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def reward_terms(rows):
    fig, axis = plt.subplots(figsize=(7, 3.6))
    for key, label, colour in (("term_d", "d, delay", "#1f77b4"),
                               ("term_f", "f, fairness x0.3", "#d62728"),
                               ("term_p", "p, pedestrian x0.1", "#2ca02c")):
        axis.plot([int(r["episode"]) for r in rows],
                  [float(r[key]) for r in rows], label=label, linewidth=1.2, color=colour)
    axis.set_xlabel("episode")
    axis.set_ylabel("penalty contribution")
    axis.set_title("Reward terms, logged separately. Costs summed per simulated second.")
    axis.legend()
    axis.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS, "reward_terms.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def approach_waits(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for approach in APPROACHES:
            grouped[row["scenario"]][(row["controller"], approach)].append(
                float(row["mean_wait_%s" % approach]))

    scenarios = sorted(grouped)
    controllers = sorted({r["controller"] for r in rows})
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4 * len(scenarios), 3.6), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]
    width = 0.8 / max(len(controllers), 1)
    for axis, scenario in zip(axes, scenarios):
        for index, controller in enumerate(controllers):
            values = []
            for approach in APPROACHES:
                samples = grouped[scenario].get((controller, approach), [])
                values.append(sum(samples) / len(samples) if samples else 0.0)
            positions = [i + index * width for i in range(len(APPROACHES))]
            axis.bar(positions, values, width=width, label=controller)
        axis.set_xticks([i + 0.4 - width / 2 for i in range(len(APPROACHES))])
        axis.set_xticklabels(APPROACHES)
        axis.set_title(scenario)
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("mean wait (s)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Per-approach mean wait. A low average with one tall bar is a starved approach.")
    fig.tight_layout()
    out = os.path.join(RESULTS, "approach_waits.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    written = []
    training = read(TRAINING)
    if training:
        written.append(training_curve(training))
        written.append(reward_terms(training))
    else:
        print("no %s yet, skipping the training plots" % TRAINING)
    episodes = read(EPISODES)
    if episodes:
        written.append(approach_waits(episodes))
    else:
        print("no %s yet, skipping the results plot" % EPISODES)
    if len(written) != 3:
        raise SystemExit("missing input CSVs; train and verify the project first")
    for path in written:
        print("wrote %s" % path)


if __name__ == "__main__":
    main()
