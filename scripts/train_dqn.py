"""Trains the DQN agent. M6.

Trains on the TRAINING seeds only. The held-out seeds are never loaded here.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\train_dqn.py --timesteps 100000
    .\\.venv\\Scripts\\python.exe scripts\\train_dqn.py --timesteps 3000 --tag smoke
"""

import argparse
import csv
import os
import sys
import time

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from stable_baselines3 import DQN  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from env import SumoSignalEnv  # noqa: E402
from make_routes import SCENARIOS, TRAINING_SEEDS  # noqa: E402

RESULTS = "results"
TRAIN_SEEDS = TRAINING_SEEDS[:8]      # 1 to 8
TRAIN_SCENARIOS = sorted(SCENARIOS)


class EpisodeLogger(BaseCallback):
    """Records one row per finished episode, with each reward term separated.

    A term that never moves is a term that never changed a decision, and that is
    worth knowing before anyone presents the reward formula as a design."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.rows = []
        self.started = time.perf_counter()

    def _on_step(self):
        for info in self.locals.get("infos", []):
            terms = info.get("episode_terms")
            if terms is None:
                continue
            self.rows.append({
                "episode": len(self.rows) + 1,
                "scenario": info.get("episode_scenario", ""),
                "seed": info.get("episode_seed", ""),
                "timesteps": self.num_timesteps,
                "wall_clock_s": round(time.perf_counter() - self.started, 1),
                "decisions": info.get("episode_decisions", 0),
                "overrides_at_decision_points": info.get("episode_overrides", 0),
                "forced_between_decisions": info.get("episode_forced", 0),
                "term_d": round(terms["d"], 2),
                "term_f": round(terms["f"], 2),
                "term_p": round(terms["p"], 2),
                "total_penalty": round(terms["d"] + terms["f"] + terms["p"], 2),
            })
        return True

    def _on_training_end(self):
        if not self.rows:
            return
        with open(self.path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--tag", default="dqn")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not os.environ.get("SUMO_HOME"):
        raise SystemExit("SUMO_HOME is not set. Dot-source scripts/env.ps1 first.")
    os.makedirs(RESULTS, exist_ok=True)

    env = SumoSignalEnv(TRAIN_SCENARIOS, TRAIN_SEEDS)
    print("training on scenarios %s, seeds %s" % (", ".join(TRAIN_SCENARIOS), TRAIN_SEEDS))
    print("held-out seeds are not loaded by this script")

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50000,
        learning_starts=2000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [64, 64]},
        seed=args.seed,
        device="cpu",      # SB3 documents MlpPolicy as a CPU workload
        verbose=0,
    )

    logger = EpisodeLogger(os.path.join(RESULTS, "training_%s.csv" % args.tag))
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=logger, progress_bar=False)
    wall = time.perf_counter() - started

    path = os.path.join(RESULTS, "%s_policy" % args.tag)
    model.save(path)
    env.close()

    print()
    print("trained %d timesteps in %.1f s  (%.0f decisions per second)"
          % (args.timesteps, wall, args.timesteps / wall))
    print("episodes completed: %d" % len(logger.rows))
    print("policy saved to %s.zip" % path)
    print("per-episode log: %s" % logger.path)
    if logger.rows:
        first = logger.rows[0]
        last = logger.rows[-1]
        print()
        # Episodes cycle through the scenarios, so comparing episode 1 with the
        # last one compares different scenarios. Group by scenario instead.
        import collections
        by_scenario = collections.defaultdict(list)
        for row in logger.rows:
            by_scenario[row["scenario"]].append(row)
        print("%-12s %7s %14s %14s" % ("scenario", "n", "first penalty", "last penalty"))
        for scenario in sorted(by_scenario):
            group = by_scenario[scenario]
            print("%-12s %7d %14.1f %14.1f" % (
                scenario, len(group), group[0]["total_penalty"], group[-1]["total_penalty"]))
        overrides = sum(r["overrides_at_decision_points"] for r in logger.rows)
        print()
        print("overrides at decision points across training: %d" % overrides)
        print("(non-zero would mean the replay buffer holds actions that were not executed)")


if __name__ == "__main__":
    main()
