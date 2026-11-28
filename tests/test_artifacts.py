"""Checks for saved training bundle corruption and failed publication."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from training_artifacts import validate_training_bundle


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.policy = self.root / 'demo_policy.zip'
        self.policy.write_bytes(b'policy')
        self.log = self.root / 'training_demo.csv'
        self.log.write_text('scenario,seed,overrides_at_decision_points,term_d,term_f,term_p,total_penalty\nbalanced,1,0,10,2,0,12\n')
        self.metadata_path = self.root / 'demo_metadata.json'
        self.metadata = {
            'status': 'complete', 'agent_overrides': 0, 'gradient_updates': 10,
            'episodes_completed': 1, 'learner_seed': 3, 'requested_timesteps': 100,
            'actual_timesteps': 100, 'configured_route_seeds': [1],
            'configured_scenarios': ['balanced'],
            'started_pairs': [{'scenario': 'balanced', 'seed': 1}],
            'policy_sha256': hashlib.sha256(self.policy.read_bytes()).hexdigest(),
            'training_log_sha256': hashlib.sha256(self.log.read_bytes()).hexdigest(),
            'input_sha256': {},
        }
        self.write_metadata()

    def write_metadata(self):
        self.metadata_path.write_text(json.dumps(self.metadata))

    def test_matching_bundle_is_accepted(self):
        result = validate_training_bundle(self.policy, expected_learner_seed=3, expected_timesteps=100)
        self.assertEqual(result['learner_seed'], 3)

    def test_changed_training_log_is_rejected(self):
        self.log.write_text('truncated by failed overwrite')
        with self.assertRaisesRegex(ValueError, 'CSV'):
            validate_training_bundle(self.policy)

    def test_incomplete_metadata_is_rejected_even_with_matching_model(self):
        self.metadata['status'] = 'incomplete'
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            validate_training_bundle(self.policy)

    def test_wrong_learner_and_budget_are_rejected(self):
        for expected in ({'expected_learner_seed': 4}, {'expected_timesteps': 200}):
            with self.assertRaises(ValueError):
                validate_training_bundle(self.policy, **expected)

    def test_held_out_training_seed_is_rejected(self):
        self.metadata['configured_route_seeds'] = [101]
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            validate_training_bundle(self.policy)


if __name__ == '__main__':
    unittest.main()
