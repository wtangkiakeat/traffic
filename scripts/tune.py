"""Parameter sweep for the baselines, on the TRAINING seeds only.

Tuning on the seeds you later report is the most common way to produce a dishonest
comparison, so this script refuses to touch the held-out seeds. It writes every
combination it tried to results/tuning_log.md, including the ones that lost, so a
reviewer can see the search rather than the winner.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\tune.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import run_experiment  # noqa: E402
from make_routes import SCENARIOS, TRAINING_SEEDS  # noqa: E402

TUNING_SEEDS = TRAINING_SEEDS[:3]          # 1, 2, 3
SCENARIO_LIST = sorted(SCENARIOS)
OUT = os.path.join("results", "tuning_log.md")

SWEEPS = {
    "actuated": ("ACT_MAX_GAP", ["2.0", "3.0", "4.0", "5.0"]),
    "max_pressure": ("MP_MARGIN", ["0", "2", "4"]),
}


def evaluate(controller, env_key, value):
    os.environ[env_key] = value
    losses, worst = [], []
    for scenario in SCENARIO_LIST:
        for seed in TUNING_SEEDS:
            row = run_experiment.run_one(controller, None, scenario, seed, "sumo", False)
            losses.append(row["mean_time_loss"])
            worst.append(row["worst_approach_mean_wait"])
    return sum(losses) / len(losses), sum(worst) / len(worst)


def main():
    if not os.environ.get("SUMO_HOME"):
        raise SystemExit("SUMO_HOME is not set. Dot-source scripts/env.ps1 first.")
    os.makedirs("results", exist_ok=True)

    lines = ["# Tuning log", "",
             "Swept on training seeds %s across %s." % (TUNING_SEEDS, ", ".join(SCENARIO_LIST)),
             "The held-out seeds 101 to 110 were not used here and were not looked at.",
             "Every combination tried is listed, including the losers.",
             ""]

    best = {}
    for controller, (env_key, values) in sorted(SWEEPS.items()):
        print("sweeping %s over %s" % (controller, env_key))
        lines.append("## %s" % controller)
        lines.append("")
        lines.append("| %s | mean time loss (s) | mean worst-approach wait (s) |" % env_key)
        lines.append("| --- | --- | --- |")
        scored = []
        for value in values:
            loss, worst = evaluate(controller, env_key, value)
            scored.append((loss, value, worst))
            lines.append("| %s | %.2f | %.2f |" % (value, loss, worst))
            print("  %s=%-5s  timeLoss %.2f  worstWait %.2f" % (env_key, value, loss, worst))
        scored.sort()
        winner = scored[0]
        best[controller] = (env_key, winner[1])
        lines.append("")
        lines.append("Chosen: `%s=%s`, the lowest mean time loss at %.2f s."
                     % (env_key, winner[1], winner[0]))
        lines.append("")

    lines.append("## Applying these")
    lines.append("")
    lines.append("The runner reads each value from an environment variable, so the")
    lines.append("held-out runs are reproduced with:")
    lines.append("")
    lines.append("```powershell")
    for controller, (env_key, value) in sorted(best.items()):
        lines.append("$env:%s = \"%s\"" % (env_key, value))
    lines.append("```")
    lines.append("")

    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\nwritten to %s" % OUT)
    for controller, (env_key, value) in sorted(best.items()):
        print("  %-14s %s=%s" % (controller, env_key, value))


if __name__ == "__main__":
    main()
