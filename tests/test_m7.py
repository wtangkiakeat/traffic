"""Behavioral checks for the M7 matrix, uncertainty, and frozen evidence."""

import copy
import json
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import metrics
import m7_analysis as analysis
import run_m7


def fixture():
    protocol = run_m7.study_protocol(json.loads((ROOT / 'M7_PROTOCOL.json').read_text()), True)
    policies = {n: {'path': f'model_{n}.zip', 'sha256': f'policy{n}'}
                for n in protocol['learner_seeds']}
    routes = {f'{s}:{n}': f'route{s}{n}' for s in protocol['scenarios']
              for values in protocol['traffic_splits'].values() for n in values}
    def row(controller, scenario, seed, learner=None, ablation=False):
        r = {key: 0 for key in metrics.EPISODE_FIELDS}
        config = {'fairness_enabled': not ablation}
        if controller == 'fixed_time':
            config['green_seconds'] = 30.0
        elif controller == 'actuated':
            config['max_gap'] = 2.0
        elif controller == 'max_pressure':
            config['margin'] = 2
        else:
            config['path'] = policies[learner]['path']
        r.update(controller=controller + ('_nofair' if ablation else ''),
                 scenario=scenario, seed=seed, worst_approach='N2C',
                 mean_time_loss=10 + (learner + 1 if learner is not None else 0),
                 demanded=100, loaded=100, inserted=100, arrived_total=100,
                 arrived=90, vehicles_measured=90, sim_end=600, sim_cap=5400,
                 source_sha256='source', sumo_version='SUMO 1.28.0',
                 route_sha256=routes[f'{scenario}:{seed}'],
                 controller_config=json.dumps(config, sort_keys=True),
                 policy_sha256=policies[learner]['sha256'] if learner is not None else '',
                 decisions=100, override_rate=.2)
        return r
    baseline = [row(c, s, n) for s in protocol['scenarios']
                for seeds in protocol['traffic_splits'].values() for n in seeds
                for c in protocol['baselines']]
    learners = {k: [row('dqn', s, n, k) for s in protocol['scenarios']
                    for seeds in protocol['traffic_splits'].values() for n in seeds]
                for k in policies}
    ablation = [row(c, s, n, 0 if c == 'dqn' else None, True)
                for s in protocol['scenarios']
                for n in protocol['traffic_splits']['confirmatory']
                for c in protocol['ablation']['controllers']]
    return protocol, baseline, learners, ablation, policies, routes


class M7Tests(unittest.TestCase):
    def test_smoke_is_explicit_and_has_40_main_eight_ablation_rows(self):
        p, b, l, a, policies, routes = fixture()
        result = analysis.summarize(p, b, l, a, policies, routes, 'source')
        self.assertEqual(result['mode'], 'smoke')
        self.assertEqual(result['main_episodes'], 40)
        self.assertEqual(result['ablation_episodes'], 8)
        self.assertEqual(result['comparisons']['confirmatory']['balanced']['mean_delta_seconds'], 1.5)
        self.assertIn('Smoke', analysis.render_report(result))

    def test_missing_learner_is_rejected(self):
        args = list(fixture())
        del args[2][1]
        with self.assertRaises(ValueError):
            analysis.summarize(*args, 'source')

    def test_missing_traffic_row_is_rejected(self):
        args = list(fixture())
        args[2][0].pop()
        with self.assertRaises(ValueError):
            analysis.summarize(*args, 'source')

    def test_duplicate_identity_is_rejected(self):
        args = list(fixture())
        args[1].append(dict(args[1][0]))
        with self.assertRaises(ValueError):
            analysis.summarize(*args, 'source')

    def test_crossed_bootstrap_uses_common_traffic_for_every_learner(self):
        # Identical learner rows cannot create independent extra traffic evidence.
        one = analysis.crossed_interval([[0., 10.]], resamples=10000, seed=7)
        replicated = analysis.crossed_interval([[0., 10.]] * 5, resamples=10000, seed=7)
        self.assertEqual(one, [0., 10.])
        self.assertEqual(replicated, [0., 10.])

    def test_crossed_interval_constant_and_reproducible(self):
        self.assertEqual(analysis.crossed_interval([[3., 3.], [3., 3.]], seed=2), [3., 3.])
        matrix = [[0., 2., 7.], [2., 4., 9.]]
        self.assertEqual(analysis.crossed_interval(matrix, seed=12),
                         analysis.crossed_interval(matrix, seed=12))

    def test_wrong_source_route_policy_or_counter_is_rejected(self):
        for field, value in [('source_sha256', 'different'), ('route_sha256', 'different'),
                             ('policy_sha256', 'different'), ('unfinished', 1),
                             ('mean_time_loss', float('nan')), ('arrived_total', 99)]:
            with self.subTest(field=field):
                args = list(fixture())
                args[2][0][0][field] = value
                with self.assertRaises(ValueError):
                    analysis.summarize(*args, 'source')

    def test_tuned_config_and_fairness_cannot_silently_change(self):
        args = list(fixture())
        args[1][0]['controller_config'] = json.dumps({'green_seconds': 31, 'fairness_enabled': True})
        with self.assertRaises(ValueError):
            analysis.summarize(*args, 'source')

    def test_failed_verify_only_clears_stale_success_without_starting_training(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / 'verification.json'
            summary.write_text(json.dumps({'verified': True}))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_m7.py'),
                                     '--verify-only', '--smoke', '--out-dir', directory],
                                    capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(result.returncode, 0)
            self.assertIs(json.loads(summary.read_text())['verified'], False)
            self.assertFalse((Path(directory) / 'models').exists())

    def test_smoke_must_not_overwrite_the_full_protocol_contract(self):
        full = json.loads((ROOT / 'M7_PROTOCOL.json').read_text())
        smoke = run_m7.study_protocol(full, True)
        self.assertEqual(full['expected_main_episodes'], 640)
        self.assertEqual(smoke['expected_main_episodes'], 40)
        self.assertEqual(full['training_timesteps'], 100000)
        self.assertEqual(smoke['training_timesteps'], 3000)

    def test_valid_uninserted_demand_is_reported_and_delay_is_flagged(self):
        args = list(fixture())
        args[0]['required_zero_counters'] = ['teleports', 'collisions']
        args[0]['performance_counters'] = ['unfinished', 'uninserted', 'running', 'waiting']
        row = args[2][0][0]
        row.update(uninserted=5, inserted=95, arrived_total=95, mean_time_loss=0)
        result = analysis.summarize(*args, 'source')
        comparison = result['comparisons']['historical']['balanced']
        self.assertFalse(comparison['delay_comparison_valid'])
        self.assertEqual(comparison['lower_delay_pairs'], 0)
        self.assertEqual(comparison['lower_conditional_delay_pairs'], 1)
        self.assertEqual(comparison['eligible_pairs'], 1)
        self.assertEqual(comparison['completion_counters']['dqn']['uninserted'], 5)
        self.assertEqual(result['outcome_counters']['learners']['0']['uninserted'], 5)
        self.assertIn('conditional', analysis.render_report(result))
        self.assertNotIn('All prescribed demand completed.', analysis.render_report(result))

    def test_accounted_unfinished_vehicles_are_outcomes_not_missing_rows(self):
        args = list(fixture())
        args[0]['required_zero_counters'] = ['teleports', 'collisions']
        args[0]['performance_counters'] = ['unfinished', 'uninserted', 'running', 'waiting']
        args[2][0][0].update(unfinished=2, running=2, arrived_total=98)
        result = analysis.summarize(*args, 'source')
        self.assertFalse(result['comparisons']['historical']['balanced']['delay_comparison_valid'])
        self.assertEqual(result['performance_counters']['unfinished'], 2)

    def test_unconserved_or_invalid_counts_still_fail(self):
        for change in ({'inserted': 99}, {'running': 1}, {'uninserted': -1},
                       {'loaded': 101}, {'uninserted': .5}, {'collisions': 1}):
            with self.subTest(change=change):
                args = list(fixture())
                args[0]['required_zero_counters'] = ['teleports', 'collisions']
                args[0]['performance_counters'] = ['unfinished', 'uninserted', 'running', 'waiting']
                args[2][0][0].update(change)
                with self.assertRaises(ValueError):
                    analysis.summarize(*args, 'source')

    def test_censored_ablation_reports_loss_without_claiming_delay_win(self):
        args = list(fixture())
        args[0]['required_zero_counters'] = ['teleports', 'collisions']
        args[0]['performance_counters'] = ['unfinished', 'uninserted', 'running', 'waiting']
        row = next(r for r in args[3] if r['controller'] == 'dqn_nofair' and r['scenario'] == 'side_road')
        row.update(uninserted=5, inserted=95, arrived_total=95, mean_time_loss=0)
        result = analysis.summarize(*args, 'source')
        ablation = result['fairness_off_minus_on']['dqn']['side_road']
        self.assertFalse(ablation['delay_comparison_valid'])
        self.assertEqual(ablation['uninserted_difference'], 5)
        self.assertEqual(ablation['completion_counters']['fairness_off']['uninserted'], 5)
        self.assertIn('censored', analysis.render_report(result))

    def test_corrupted_saved_protocol_invalidates_old_success(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ('status.json', 'verification.json'):
                (out / name).write_text(json.dumps({'verified': True}))
            (out / 'protocol.json').write_text('{broken')
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_m7.py'),
                                     '--verify-only', '--out-dir', str(out)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            for name in ('status.json', 'verification.json'):
                self.assertIs(json.loads((out / name).read_text())['verified'], False)


if __name__ == '__main__':
    unittest.main()
