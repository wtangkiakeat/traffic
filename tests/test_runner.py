"""Checks for comparison fingerprints and truthful verification status."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_experiment


class RunnerTests(unittest.TestCase):
    def test_network_change_changes_comparison_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            net = Path(directory) / 'network.xml'
            add = Path(directory) / 'signals.xml'
            net.write_text('<net/>')
            add.write_text('<additional/>')
            with patch.object(run_experiment, 'NET', str(net)), patch.object(run_experiment, 'ADD', str(add)):
                original = run_experiment.source_hash()
                net.write_text('<net changed="true"/>')
                self.assertNotEqual(original, run_experiment.source_hash())
                original = run_experiment.source_hash()
                add.write_text('<additional changed="true"/>')
                self.assertNotEqual(original, run_experiment.source_hash())

    def test_failed_verification_cannot_keep_old_success(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / 'verification.json'
            summary.write_text(json.dumps({'verified': True}))
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/verify_project.py'),
                 '--policy', str(Path(directory) / 'absent.zip'), '--out-dir', directory],
                capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(result.returncode, 0)
            self.assertIs(json.loads(summary.read_text())['verified'], False)

    def test_baseline_defaults_match_tuned_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(run_experiment.controller_config('actuated'), {'max_gap': 2.0})
            self.assertEqual(run_experiment.controller_config('max_pressure'), {'margin': 2})
            self.assertEqual(run_experiment.controller_config('dqn'),
                             {'path': 'results/performance/models/seed_0/performance_seed_0_policy'})

    def test_failed_start_closes_simulator_and_step_output(self):
        adapter = MagicMock()
        adapter.start.side_effect = RuntimeError('start failed')
        writer = MagicMock()
        with patch.object(run_experiment, 'SumoAdapter', return_value=adapter):
            with patch.object(run_experiment.metrics, 'StepWriter', return_value=writer):
                with self.assertRaisesRegex(RuntimeError, 'start failed'):
                    run_experiment.run_one('fixed_time', None, 'balanced', 1, 'sumo', True)
        adapter.close.assert_called_once()
        writer.close.assert_called_once()

    def test_m7_and_experiment_fingerprints_agree(self):
        import run_m7
        self.assertEqual(run_m7.source_hash(), run_experiment.source_hash())


if __name__ == '__main__':
    unittest.main()
