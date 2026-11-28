"""Train a fresh DQN on committed training routes and save its provenance."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault('LIBSUMO_AS_TRACI', '1')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'src'))

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import features
from env import (PED_REF_SECONDS, TERM_CLIP, WEIGHT_FAIRNESS, WEIGHT_PEDESTRIAN,
                 SumoSignalEnv)
from make_routes import SCENARIOS, TRAINING_SEEDS

TRAIN_SEEDS = list(TRAINING_SEEDS)
TRAIN_SCENARIOS = sorted(SCENARIOS)
HYPERPARAMETERS = {
    'learning_rate': 1e-3,
    'buffer_size': 50000,
    'learning_starts': 2000,
    'batch_size': 64,
    'gamma': 1.0,
    'train_freq': 4,
    'gradient_steps': 1,
    'target_update_interval': 1000,
    'exploration_fraction': 0.3,
    'exploration_final_eps': 0.05,
    'policy_kwargs': {'net_arch': [64, 64]},
    'replay_buffer_kwargs': {'handle_timeout_termination': False},
}
LOG_FIELDS = [
    'episode', 'scenario', 'seed', 'timesteps', 'wall_clock_s', 'decisions',
    'simulated_seconds', 'initial_forced_seconds', 'terminated', 'truncated',
    'overrides_at_decision_points', 'forced_between_decisions',
    'term_d', 'term_f', 'term_p', 'total_penalty',
]


def file_hashes(paths):
    return {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in sorted(paths, key=str)}


class EpisodeLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.rows = []
        self.started = time.perf_counter()
        self.handle = None
        self.writer = None

    def _on_training_start(self):
        self.handle = self.path.open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.handle, fieldnames=LOG_FIELDS)
        self.writer.writeheader()
        self.handle.flush()

    def _on_step(self):
        for info in self.locals.get('infos', []):
            terms = info.get('episode_terms')
            if terms is None:
                continue
            row = {
                'episode': len(self.rows) + 1,
                'scenario': info['episode_scenario'], 'seed': info['episode_seed'],
                'timesteps': self.num_timesteps,
                'wall_clock_s': round(time.perf_counter() - self.started, 1),
                'decisions': info['episode_decisions'],
                'simulated_seconds': info['episode_simulated_seconds'],
                'initial_forced_seconds': info['initial_forced_seconds'],
                'terminated': info['episode_terminated'], 'truncated': info['episode_truncated'],
                'overrides_at_decision_points': info['episode_overrides'],
                'forced_between_decisions': info['episode_forced'],
                'term_d': round(terms['d'], 6), 'term_f': round(terms['f'], 6),
                'term_p': round(terms['p'], 6),
                'total_penalty': round(terms['d'] + terms['f'] + terms['p'], 6),
            }
            self.writer.writerow(row)
            self.handle.flush()
            self.rows.append(row)
            print('episode %d %s seed %d, %d decisions, %.0f simulated seconds'
                  % (row['episode'], row['scenario'], row['seed'], row['decisions'],
                     row['simulated_seconds']), flush=True)
        return True

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def _on_training_end(self):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--tag', default='m6')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', type=Path, default=Path('results'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.timesteps <= 0 or args.seed < 0:
        parser.error('timesteps must be positive and seed must be nonnegative')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.tag):
        parser.error('tag must contain only letters, digits, underscores and hyphens')
    if not os.environ.get('SUMO_HOME'):
        parser.error('SUMO_HOME is not set; source scripts/env.sh or scripts/env.ps1')
    if Path.cwd().resolve() != ROOT:
        parser.error('run from the project root: %s' % ROOT)

    paths = {
        'policy': args.out_dir / ('%s_policy.zip' % args.tag),
        'metadata': args.out_dir / ('%s_metadata.json' % args.tag),
        'training_log': args.out_dir / ('training_%s.csv' % args.tag),
    }
    if not args.overwrite and any(path.exists() for path in paths.values()):
        parser.error('output already exists; use a fresh --tag or pass --overwrite')
    inputs = [Path('scenarios/net/intersection.net.xml'),
              Path('scenarios/net/intersection.add.xml')]
    inputs += [Path('scenarios/routes/%s.seed%03d.rou.xml' % (scenario, seed))
               for scenario in TRAIN_SCENARIOS for seed in TRAIN_SEEDS]
    sources = list(Path('src').rglob('*.py')) + [Path('scripts/train_dqn.py'),
                                                Path('scripts/make_routes.py')]
    hashes = file_hashes(inputs + sources)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths['metadata'].write_text(json.dumps({
        'schema_version': 1, 'status': 'incomplete',
        'learner_seed': args.seed, 'requested_timesteps': args.timesteps,
    }, indent=2) + '\n', encoding='utf-8')
    torch.set_num_threads(1)
    environment = SumoSignalEnv(TRAIN_SCENARIOS, TRAIN_SEEDS)
    logger = EpisodeLogger(paths['training_log'])
    started = time.perf_counter()
    try:
        model = DQN('MlpPolicy', environment, **HYPERPARAMETERS,
                    seed=args.seed, device='cpu', verbose=0)
        print('training scenarios %s; route seeds %s; learner seed %d'
              % (', '.join(TRAIN_SCENARIOS), TRAIN_SEEDS, args.seed), flush=True)
        model.learn(total_timesteps=args.timesteps, callback=logger, progress_bar=False)
        model.save(paths['policy'])
        pairs = sorted(environment.started_pairs)
        completed = sorted({(row['scenario'], row['seed']) for row in logger.rows})
        metadata = {
            'schema_version': 1, 'status': 'complete',
            'requested_timesteps': args.timesteps, 'actual_timesteps': model.num_timesteps,
            'gradient_updates': model._n_updates, 'learner_seed': args.seed,
            'hyperparameters': HYPERPARAMETERS, 'device': 'cpu', 'torch_threads': 1,
            'configured_scenarios': TRAIN_SCENARIOS, 'configured_route_seeds': TRAIN_SEEDS,
            'started_pairs': [{'scenario': s, 'seed': n} for s, n in pairs],
            'completed_pairs': [{'scenario': s, 'seed': n} for s, n in completed],
            'episodes_completed': len(logger.rows),
            'agent_overrides': sum(row['overrides_at_decision_points'] for row in logger.rows),
            'wall_clock_seconds': round(time.perf_counter() - started, 3),
            'reward': {
                'return': 'undiscounted finite-episode sum of per-second costs',
                'queue_reference': features.QUEUE_REF, 'fairness_weight': WEIGHT_FAIRNESS,
                'pedestrian_weight': WEIGHT_PEDESTRIAN, 'pedestrian_reference': PED_REF_SECONDS,
                'term_clip': TERM_CLIP, 'initial_forced_costs_in_reward': False,
                'time_limit_bootstrapping': False,
            },
            'feature_names': features.FEATURE_NAMES,
            'limitations': ['Training routes contain no pedestrians, buses or ambulances.',
                            'One learner seed does not establish training robustness.'],
            'versions': {package: importlib.metadata.version(package) for package in
                         ('eclipse-sumo', 'libsumo', 'traci', 'stable-baselines3',
                          'gymnasium', 'torch', 'numpy')},
            'python': sys.version,
            'input_sha256': hashes,
            'policy_sha256': hashlib.sha256(paths['policy'].read_bytes()).hexdigest(),
            'training_log_sha256': hashlib.sha256(paths['training_log'].read_bytes()).hexdigest(),
        }
        paths['metadata'].write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    finally:
        logger.close()
        environment.close()
    print('saved %s and %s' % (paths['policy'], paths['metadata']))


if __name__ == '__main__':
    main()
