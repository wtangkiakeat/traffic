"""Behavioral checks for phase-relative inputs and duration-aware DQN returns."""

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from gymnasium import spaces

os.environ.setdefault('LIBSUMO_AS_TRACI', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import env
import features
import performance_features
from observation import Observation
from performance_env import DurationReplayBuffer, PerformanceSignalEnv


class FeatureTests(unittest.TestCase):
    def observation(self):
        return Observation(
            time=1350, phase_group='ns', phase_name='ns_green', elapsed_in_phase=25,
            queues={'N2C': 8, 'S2C': 12, 'E2C': 4, 'W2C': 6},
            presence={'N2C': 13, 'S2C': 15, 'E2C': 6, 'W2C': 9},
            waits={'N2C': 60, 'S2C': 30, 'E2C': 90, 'W2C': 15},
            ped_request=True, ped_wait=30)

    def test_feature_values_and_schema(self):
        vector = performance_features.encode(self.observation())
        self.assertEqual(vector.dtype, np.float32)
        self.assertEqual(vector.shape, (performance_features.N_FEATURES,))
        self.assertEqual(performance_features.METADATA_SCHEMA, 'phase_relative_v1')
        np.testing.assert_allclose(
            vector, [.5, .25, .2, .125, .5, .75, 1, 0, .5, .75, 1, .5, 1])

    def test_rotating_traffic_preserves_relative_inputs(self):
        original = self.observation()
        rotate = {'N2C': 'E2C', 'S2C': 'W2C', 'E2C': 'S2C', 'W2C': 'N2C'}
        rotated = replace(
            original, phase_group='ew', phase_name='ew_green',
            **{name: {rotate[a]: value for a, value in getattr(original, name).items()}
               for name in ('queues', 'presence', 'waits')})
        before = performance_features.encode(original)
        after = performance_features.encode(rotated)
        np.testing.assert_allclose(before[:6], after[:6])
        np.testing.assert_array_equal(after[6:8], [0, 1])
        np.testing.assert_allclose(before[8:], after[8:])

    def test_time_cap_and_missing_presence_are_bounded(self):
        observation = replace(self.observation(), time=6000, presence={})
        vector = performance_features.encode(observation)
        self.assertEqual(float(vector[9]), 0)
        np.testing.assert_array_equal(vector[2:4], [0, 0])
        self.assertTrue(np.isfinite(vector).all())
        for cap in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                performance_features.encode(observation, cap)

    def test_original_encoding_is_unchanged(self):
        np.testing.assert_allclose(
            features.encode(self.observation()),
            [1, 0, .5, .4, .2, .6, .3, .5, .75, .25, .125, 1, 1])


class FakeAdapter:
    lifetime = 1000

    def __init__(self, *args, **kwargs):
        self._time = 0

    @property
    def time(self):
        return float(self._time)

    def start(self):
        pass

    def close(self):
        pass

    def running(self):
        return self._time < self.lifetime

    def observe(self, phase, elapsed):
        group = 'ns' if phase.startswith('ns') else 'ew' if phase.startswith('ew') else None
        return Observation(time=self.time, phase_group=group,
                           phase_name=phase, elapsed_in_phase=elapsed,
                           queues={'N2C': 20}, presence={'N2C': 25},
                           waits={'N2C': 45}, ped_wait=0)

    def instantaneous_delay(self):
        return 2.0 * self.time

    def apply(self, state):
        pass

    def note_green(self, group, now):
        pass

    def step(self):
        self._time += 1


class PerformanceEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.adapter_patch = patch.object(env, 'SumoAdapter', FakeAdapter)
        self.adapter_patch.start()
        self.addCleanup(self.adapter_patch.stop)

    def make_env(self, **kwargs):
        instance = PerformanceSignalEnv(['balanced'], [1], **kwargs)
        self.addCleanup(instance.close)
        return instance

    def test_discounted_switch_pays_each_second_and_returns_relative_inputs(self):
        instance = self.make_env(gamma_per_second=.98)
        observation, _ = instance.reset()
        self.assertEqual(observation.shape, (performance_features.N_FEATURES,))
        _, reward, terminated, truncated, info = instance.step(1)
        self.assertEqual(info['interval'], 16)
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(reward, -sum(.98 ** j for j in range(16)))
        self.assertAlmostEqual(info['term_d'], 16)
        self.assertEqual(info['term_f'], 0)
        self.assertAlmostEqual(info['discount'], .98 ** 16)

    def test_delay_uses_current_state_before_each_simulator_step(self):
        instance = self.make_env(reward_kind='delay', gamma_per_second=.98)
        _, reset_info = instance.reset()
        start = reset_info['initial_forced_seconds']
        _, reward, _, _, info = instance.step(1)
        self.assertEqual(info['interval'], 16)
        expected = sum(.98 ** j * (start + j) / 10 for j in range(16))
        self.assertAlmostEqual(reward, -expected)
        self.assertAlmostEqual(info['term_d'], sum((start + j) / 10 for j in range(16)))

    def test_fifteen_second_terminal_interval_uses_actual_duration(self):
        with patch.object(FakeAdapter, 'lifetime', 24):
            instance = self.make_env(gamma_per_second=.98)
            instance.reset()
            _, reward, terminated, truncated, info = instance.step(1)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['interval'], 15)
        self.assertAlmostEqual(reward, -sum(.98 ** j for j in range(15)))
        self.assertAlmostEqual(info['discount'], .98 ** 15)
        with self.assertRaises(RuntimeError):
            instance.step(0)

    def test_horizon_remains_a_truncation(self):
        instance = self.make_env(sim_cap_seconds=24, gamma_per_second=1)
        instance.reset()
        observation, reward, terminated, truncated, info = instance.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['interval'], 15)
        self.assertEqual(reward, -15)
        self.assertEqual(float(observation[9]), 0)
        self.assertTrue(info['episode_truncated'])

    def test_optional_fairness_cost_uses_explicit_weight(self):
        instance = self.make_env(fairness_weight=.2, gamma_per_second=1)
        instance.reset()
        _, reward, _, _, info = instance.step(0)
        self.assertEqual(info['interval'], 1)
        self.assertAlmostEqual(info['term_f'], .1)
        self.assertAlmostEqual(reward, -1.1)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in ({'reward_kind': 'trip'}, {'fairness_weight': -1},
                       {'fairness_weight': float('nan')}, {'gamma_per_second': 0},
                       {'gamma_per_second': 1.01}, {'gamma_per_second': float('nan')}):
            with self.assertRaises(ValueError):
                self.make_env(**kwargs)


class DurationReplayTests(unittest.TestCase):
    def make_buffer(self, **kwargs):
        return DurationReplayBuffer(
            8, spaces.Box(0, 100, shape=(1,), dtype=np.float32), spaces.Discrete(2),
            device='cpu', gamma_per_second=.98, **kwargs)

    def add(self, buffer, intervals, *, done=False, timeout=False):
        count = len(intervals)
        buffer.add(np.asarray(intervals, dtype=np.float32).reshape(count, 1),
                   np.asarray(intervals, dtype=np.float32).reshape(count, 1) + 1,
                   np.zeros(count, dtype=np.int64), np.full(count, -1.),
                   np.full(count, done),
                   [{'interval': interval, 'TimeLimit.truncated': timeout}
                    for interval in intervals])

    def test_samples_use_sixteen_second_discount(self):
        buffer = self.make_buffer()
        self.add(buffer, [16])
        batch = buffer.sample(1)
        self.assertAlmostEqual(batch.discounts.item(), .98 ** 16, places=6)
        self.assertEqual(batch.rewards.item(), -1)

    def test_vector_environment_discounts_match_the_sampled_observation(self):
        buffer = self.make_buffer(n_envs=2)
        self.add(buffer, [1, 16])
        batch = buffer.sample(128)
        durations = batch.observations.cpu().numpy()
        np.testing.assert_allclose(batch.discounts.cpu().numpy(), .98 ** durations,
                                   rtol=1e-6)
        self.assertEqual(set(durations[:, 0]), {1, 16})

    def test_terminal_and_timeout_masks_retain_replay_configuration(self):
        for handle_timeouts, expected in ((False, 1), (True, 0)):
            buffer = self.make_buffer(handle_timeout_termination=handle_timeouts)
            self.add(buffer, [15], done=True, timeout=True)
            batch = buffer.sample(1)
            self.assertEqual(batch.dones.item(), expected)
        buffer = self.make_buffer()
        self.add(buffer, [15], done=True)
        self.assertEqual(buffer.sample(1).dones.item(), 1)

    def test_missing_or_invalid_interval_is_rejected_before_adding(self):
        for info in ({}, {'interval': 0}, {'interval': -1}, {'interval': float('nan')}):
            buffer = self.make_buffer()
            with self.assertRaises(ValueError):
                buffer.add(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1),
                           np.zeros(1), np.zeros(1), [info])
            self.assertEqual(buffer.size(), 0)


if __name__ == '__main__':
    unittest.main()
