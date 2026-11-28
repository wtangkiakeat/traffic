"""Checks for durable training logs and safe CLI output handling."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest

os.environ.setdefault('LIBSUMO_AS_TRACI', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import train_dqn


class TrainingTests(unittest.TestCase):
    def test_completed_episode_is_readable_before_training_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'training.csv'
            logger = train_dqn.EpisodeLogger(path)
            model = SimpleNamespace(num_timesteps=17, get_env=lambda: None,
                                    logger=SimpleNamespace())
            logger.init_callback(model)
            logger.on_training_start({}, {})
            logger.update_locals({'infos': [{
                'episode_terms': {'d': 12, 'f': 3, 'p': 0},
                'episode_scenario': 'balanced', 'episode_seed': 1,
                'episode_decisions': 10, 'episode_simulated_seconds': 25,
                'initial_forced_seconds': 9, 'episode_terminated': True,
                'episode_truncated': False, 'episode_overrides': 0, 'episode_forced': 2,
            }]})
            try:
                self.assertTrue(logger.on_step())
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 1)
                self.assertEqual(float(rows[0]['total_penalty']), 15)
                self.assertEqual(rows[0]['simulated_seconds'], '25')
                self.assertEqual(rows[0]['overrides_at_decision_points'], '0')
            finally:
                logger.on_training_end()

    def test_invalid_training_arguments_create_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'outputs'
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/train_dqn.py'),
                 '--timesteps', '0', '--out-dir', str(output)],
                cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_existing_checkpoint_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / 'm6_policy.zip'
            checkpoint.write_bytes(b'original checkpoint')
            environment = dict(os.environ, SUMO_HOME='unused')
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/train_dqn.py'), '--out-dir', str(output)],
                cwd=ROOT, env=environment, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(checkpoint.read_bytes(), b'original checkpoint')
            self.assertEqual(list(output.iterdir()), [checkpoint])

    def test_failed_overwrite_invalidates_previous_complete_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / 'm6_policy.zip').write_bytes(b'old checkpoint')
            metadata = output / 'm6_metadata.json'
            metadata.write_text(json.dumps({'status': 'complete'}))
            argv = ['train_dqn.py', '--out-dir', str(output), '--overwrite']
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, SUMO_HOME='unused'):
                with patch.object(train_dqn, 'DQN', side_effect=RuntimeError('failed initialization')):
                    with self.assertRaises(RuntimeError):
                        train_dqn.main()
            self.assertEqual(json.loads(metadata.read_text())['status'], 'incomplete')
            self.assertEqual((output / 'm6_policy.zip').read_bytes(), b'old checkpoint')


if __name__ == '__main__':
    unittest.main()
