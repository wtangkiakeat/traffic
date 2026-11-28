"""Decision-only Gymnasium environment for one signalized intersection.

Each reward sums per-second queue, fairness and pedestrian costs over the entire
interval until the next controllable decision. Training uses an undiscounted finite
episode return, so a long clearance interval cannot dilute its own cost. The fixed
initial interval before the first decision is logged separately from agent costs.
"""

import math
import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features
from adapter import SumoAdapter
from config import (FAIRNESS_THRESHOLD_SECONDS, MAX_DEPART_DELAY,
                    SIM_CAP_SECONDS, WAIT_REFRESH_STEPS)
from observation import ActionRequest
from supervisor import GREEN_PHASES, SafetySupervisor

NET = os.path.join('scenarios', 'net', 'intersection.net.xml')
ADD = os.path.join('scenarios', 'net', 'intersection.add.xml')
ROUTE_DIR = os.path.join('scenarios', 'routes')
WEIGHT_FAIRNESS = 0.3
WEIGHT_PEDESTRIAN = 0.1
PED_REF_SECONDS = 60.0
TERM_CLIP = 3.0
ACTIONS = (ActionRequest.HOLD, ActionRequest.REQUEST_SWITCH)


class SumoSignalEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, scenarios, seeds, binary='sumo', fairness_enabled=True,
                 sim_cap_seconds=SIM_CAP_SECONDS):
        super().__init__()
        self.scenarios = list(scenarios)
        self.seeds = list(seeds)
        if not self.scenarios or not self.seeds:
            raise ValueError('scenarios and seeds must both be nonempty')
        if not math.isfinite(sim_cap_seconds) or sim_cap_seconds <= 0:
            raise ValueError('sim_cap_seconds must be finite and positive')
        if any(not isinstance(seed, int) or seed < 0 for seed in self.seeds):
            raise ValueError('route seeds must be nonnegative integers')
        self.sim_cap_seconds = float(sim_cap_seconds)
        self.binary = binary
        self.fairness_enabled = fairness_enabled
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.5, shape=(features.N_FEATURES,), dtype=np.float32)
        self._episode = 0
        self.adapter = None
        self.supervisor = None
        self._last_obs = None
        self.started_pairs = set()
        self.episode_terms = {'d': 0.0, 'f': 0.0, 'p': 0.0, 'steps': 0}
        self.episode_forced = 0
        self.episode_overrides = 0
        self.episode_decisions = 0
        self.initial_forced_seconds = 0.0
        self._scenario = None
        self._seed = None

    def _route_file(self, scenario, seed):
        return os.path.join(ROUTE_DIR, '%s.seed%03d.rou.xml' % (scenario, seed))

    def _cost(self, obs):
        worst = max(obs.waits.values(), default=0.0)
        return {
            'd': sum(obs.queues.values()) / features.QUEUE_REF,
            'f': WEIGHT_FAIRNESS * min(worst / FAIRNESS_THRESHOLD_SECONDS, TERM_CLIP),
            'p': WEIGHT_PEDESTRIAN * min(obs.ped_wait / PED_REF_SECONDS, TERM_CLIP),
            'seconds': 1.0,
        }

    def encode_observation(self, obs):
        return features.encode(obs)

    def _execute(self, obs, request, *, agent=False):
        executed = self.supervisor.step(obs, request)
        if agent:
            self.episode_decisions += 1
            if executed.overridden:
                self.episode_overrides += 1
                raise RuntimeError('supervisor overrode an agent action at a decision point')
        elif executed.overridden:
            self.episode_forced += 1
        self.adapter.apply(executed.state)
        if executed.phase_name in GREEN_PHASES:
            self.adapter.note_green(
                'ns' if executed.phase_name.startswith('ns') else 'ew', obs.time)
        cost = self._cost(obs)
        self.adapter.step()
        return cost

    def _advance_to_decision(self):
        costs = {'d': 0.0, 'f': 0.0, 'p': 0.0, 'seconds': 0.0}
        while True:
            obs = self.adapter.observe(self.supervisor.phase, self.supervisor.decision_elapsed)
            terminated = not self.adapter.running()
            truncated = not terminated and self.adapter.time >= self.sim_cap_seconds
            if terminated or truncated or self.supervisor.will_honour_controller(obs):
                return obs, costs, terminated, truncated
            step_cost = self._execute(obs, ActionRequest.HOLD)
            for key in costs:
                costs[key] += step_cost[key]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        if seed is not None:
            self._episode = 0
        scenario = self.scenarios[self._episode % len(self.scenarios)]
        run_seed = self.seeds[(self._episode // len(self.scenarios)) % len(self.seeds)]
        self._episode += 1
        routes = self._route_file(scenario, run_seed)
        if not os.path.isfile(routes):
            raise ValueError('missing route file: %s' % routes)
        self.adapter = SumoAdapter(
            self.binary, NET, ADD, routes,
            extra_args=['--max-depart-delay', str(MAX_DEPART_DELAY),
                        '--end', str(self.sim_cap_seconds), '--seed', str(run_seed)],
            wait_refresh_steps=WAIT_REFRESH_STEPS)
        self.supervisor = SafetySupervisor(fairness_enabled=self.fairness_enabled)
        self.episode_terms = {'d': 0.0, 'f': 0.0, 'p': 0.0, 'steps': 0}
        self.episode_forced = 0
        self.episode_overrides = 0
        self.episode_decisions = 0
        self._scenario, self._seed = scenario, run_seed
        try:
            self.adapter.start()
            self.started_pairs.add((scenario, run_seed))
            obs, costs, terminated, truncated = self._advance_to_decision()
            if terminated or truncated:
                raise ValueError('episode ended before its first controllable decision')
        except BaseException:
            self.close()
            raise
        self.initial_forced_seconds = costs['seconds']
        self._last_obs = obs
        return self.encode_observation(obs), {'scenario': scenario, 'seed': run_seed,
                                      'initial_forced_seconds': costs['seconds']}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('action must be HOLD (0) or REQUEST_SWITCH (1)')
        if self._last_obs is None:
            raise RuntimeError('reset the environment before stepping')
        costs = self._execute(self._last_obs, ACTIONS[int(action)], agent=True)
        next_obs, extra, terminated, truncated = self._advance_to_decision()
        for key in costs:
            costs[key] += extra[key]
        reward = -sum(costs[key] for key in ('d', 'f', 'p'))
        for key in ('d', 'f', 'p'):
            self.episode_terms[key] += costs[key]
        self.episode_terms['steps'] += 1
        info = {'term_d': costs['d'], 'term_f': costs['f'], 'term_p': costs['p'],
                'interval': costs['seconds']}
        if terminated or truncated:
            info.update({
                'episode_terms': dict(self.episode_terms),
                'episode_overrides': self.episode_overrides,
                'episode_forced': self.episode_forced,
                'episode_decisions': self.episode_decisions,
                'episode_scenario': self._scenario, 'episode_seed': self._seed,
                'episode_simulated_seconds': self.adapter.time,
                'initial_forced_seconds': self.initial_forced_seconds,
                'episode_terminated': terminated, 'episode_truncated': truncated,
            })
            self._last_obs = None
        else:
            self._last_obs = next_obs
        return self.encode_observation(next_obs), reward, terminated, truncated, info

    def close(self):
        self._last_obs = None
        if self.adapter is not None:
            adapter, self.adapter = self.adapter, None
            adapter.close()
