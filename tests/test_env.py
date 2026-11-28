"""Behavioral checks for decision-time rewards and episode boundaries."""

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('LIBSUMO_AS_TRACI', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import env
from observation import Observation


class FakeAdapter:
    lifetime = 1000

    def __init__(self, binary, net, add, routes, **kwargs):
        self._time = 0
        self.closed = False

    @property
    def time(self):
        return float(self._time)

    def start(self):
        pass

    def close(self):
        self.closed = True

    def running(self):
        return self._time < self.lifetime

    def observe(self, phase, elapsed):
        group = 'ns' if phase.startswith('ns') else 'ew' if phase.startswith('ew') else None
        return Observation(time=float(self._time), phase_group=group,
                           phase_name=phase, elapsed_in_phase=elapsed,
                           queues={'N2C': 20}, waits={'N2C': 45},
                           ped_wait=30, ped_request=False)

    def apply(self, state):
        pass

    def note_green(self, group, now):
        pass

    def step(self):
        self._time += 1


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.adapter_patch = patch.object(env, 'SumoAdapter', FakeAdapter)
        self.adapter_patch.start()
        self.addCleanup(self.adapter_patch.stop)

    def make_env(self, **kwargs):
        instance = env.SumoSignalEnv(['balanced', 'heavy'], [1, 2], **kwargs)
        self.addCleanup(instance.close)
        return instance

    def test_switch_pays_for_every_forced_second(self):
        instance = self.make_env()
        instance.reset(seed=0)
        _, reward, _, _, info = instance.step(1)
        self.assertGreater(info['interval'], 1)
        self.assertAlmostEqual(info['term_d'], info['interval'])
        self.assertAlmostEqual(info['term_f'], 0.15 * info['interval'])
        self.assertAlmostEqual(info['term_p'], 0.05 * info['interval'])
        self.assertAlmostEqual(reward, -1.2 * info['interval'])

    def test_repeated_seed_restarts_the_same_scenario(self):
        instance = self.make_env()
        first, first_info = instance.reset(seed=42)
        instance.reset()
        again, again_info = instance.reset(seed=42)
        self.assertEqual(first_info['scenario'], again_info['scenario'])
        self.assertEqual(first_info['seed'], again_info['seed'])
        self.assertTrue((first == again).all())

    def test_unseeded_resets_cycle_training_pairs(self):
        instance = self.make_env()
        pairs = []
        for _ in range(4):
            _, info = instance.reset()
            pairs.append((info['scenario'], info['seed']))
        self.assertEqual(pairs, [('balanced', 1), ('heavy', 1), ('balanced', 2), ('heavy', 2)])

    def test_horizon_is_truncation(self):
        instance = self.make_env(sim_cap_seconds=12)
        instance.reset()
        _, _, terminated, truncated, info = instance.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['episode_simulated_seconds'], 12)

    def test_demand_completion_is_termination(self):
        with patch.object(FakeAdapter, 'lifetime', 12):
            instance = self.make_env()
            instance.reset()
            _, _, terminated, truncated, info = instance.step(1)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info['episode_overrides'], 0)

    def test_sensor_fallback_is_not_an_agent_decision(self):
        observe = FakeAdapter.observe

        def recovering(adapter, phase, elapsed):
            return replace(observe(adapter, phase, elapsed),
                           sensors_healthy=adapter.time >= 30)

        with patch.object(FakeAdapter, 'observe', recovering):
            instance = self.make_env()
            observation, info = instance.reset()
            self.assertGreaterEqual(info['initial_forced_seconds'], 30)
            self.assertEqual(float(observation[-1]), 1.0)

    def test_invalid_action_is_rejected(self):
        instance = self.make_env()
        instance.reset()
        for action in (-1, 2, 0.5):
            with self.assertRaises(ValueError):
                instance.step(action)

    def test_empty_schedule_is_rejected(self):
        with self.assertRaises(ValueError):
            env.SumoSignalEnv([], [1])
        with self.assertRaises(ValueError):
            env.SumoSignalEnv(['balanced'], [])


if __name__ == '__main__':
    unittest.main()
