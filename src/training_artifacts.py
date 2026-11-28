"""Integrity checks for saved training outputs and their recorded inputs."""

import csv
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_training_bundle(policy_path, *, expected_learner_seed=None,
                             expected_timesteps=None, allowed_route_seeds=range(1, 21),
                             check_inputs=True):
    policy = Path(policy_path)
    if not policy.is_file():
        policy = Path(str(policy) + '.zip')
    tag = policy.stem.removesuffix('_policy')
    metadata_path = policy.with_name(tag + '_metadata.json')
    log_path = policy.with_name('training_' + tag + '.csv')
    try:
        metadata = json.loads(metadata_path.read_text())
        if metadata['status'] != 'complete' or metadata['agent_overrides'] != 0:
            raise ValueError('training is incomplete or contains overridden agent actions')
        if metadata['gradient_updates'] <= 0 or metadata['episodes_completed'] <= 0:
            raise ValueError('training performed no learning or completed no episodes')
        if sha256(policy) != metadata['policy_sha256']:
            raise ValueError('checkpoint differs from training metadata')
        if sha256(log_path) != metadata['training_log_sha256']:
            raise ValueError('training CSV differs from training metadata')
        if expected_learner_seed is not None and metadata['learner_seed'] != expected_learner_seed:
            raise ValueError('unexpected learner seed')
        if expected_timesteps is not None and metadata['requested_timesteps'] != expected_timesteps:
            raise ValueError('unexpected training budget')
        if metadata['actual_timesteps'] < metadata['requested_timesteps']:
            raise ValueError('training stopped before its requested budget')
        allowed = set(allowed_route_seeds)
        configured = set(metadata['configured_route_seeds'])
        if not configured or not configured <= allowed:
            raise ValueError('training pool includes a forbidden traffic seed')
        for pair in metadata['started_pairs']:
            if pair['seed'] not in configured or pair['scenario'] not in metadata['configured_scenarios']:
                raise ValueError('training used a route outside its configured pool')
        with log_path.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != metadata['episodes_completed']:
            raise ValueError('training episode count differs from metadata')
        for row in rows:
            if int(row['seed']) not in configured or row['scenario'] not in metadata['configured_scenarios']:
                raise ValueError('training CSV contains a forbidden route')
            if int(row['overrides_at_decision_points']) != 0:
                raise ValueError('training CSV contains an overridden agent action')
            costs = [float(row[key]) for key in ('term_d', 'term_f', 'term_p')]
            total = float(row['total_penalty'])
            if not all(math.isfinite(value) for value in [*costs, total]) or abs(sum(costs) - total) > 1e-4:
                raise ValueError('invalid reward accounting in training CSV')
        if check_inputs:
            for path, expected in metadata['input_sha256'].items():
                if sha256(path) != expected:
                    raise ValueError('training input changed: %s; use a fresh training run' % path)
        return metadata
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('invalid training bundle: %s' % error) from error
