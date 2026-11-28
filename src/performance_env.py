"""Performance-training environment and per-second Bellman discounts."""

import math

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

import features
import performance_features
from config import FAIRNESS_THRESHOLD_SECONDS
from env import PED_REF_SECONDS, TERM_CLIP, WEIGHT_PEDESTRIAN, SumoSignalEnv


class PerformanceSignalEnv(SumoSignalEnv):
    def __init__(self, *args, reward_kind='queue', fairness_weight=0.0,
                 gamma_per_second=0.99, **kwargs):
        if reward_kind not in ('queue', 'delay'):
            raise ValueError('reward_kind must be queue or delay')
        if not math.isfinite(fairness_weight) or fairness_weight < 0:
            raise ValueError('fairness_weight must be finite and nonnegative')
        if not math.isfinite(gamma_per_second) or not 0 < gamma_per_second <= 1:
            raise ValueError('gamma_per_second must be in (0, 1]')
        super().__init__(*args, **kwargs)
        self.reward_kind = reward_kind
        self.fairness_weight = float(fairness_weight)
        self.gamma_per_second = float(gamma_per_second)
        self._interval_costs = None
        self.observation_space = spaces.Box(
            low=0.0, high=1.5, shape=(performance_features.N_FEATURES,), dtype=np.float32)

    def encode_observation(self, obs):
        return performance_features.encode(obs, self.sim_cap_seconds)

    def _cost(self, obs):
        delay = (sum(obs.queues.values()) if self.reward_kind == 'queue'
                 else self.adapter.instantaneous_delay())
        worst = max(obs.waits.values(), default=0.0)
        return {
            'd': delay / features.QUEUE_REF,
            'f': self.fairness_weight * min(worst / FAIRNESS_THRESHOLD_SECONDS, TERM_CLIP),
            'p': WEIGHT_PEDESTRIAN * min(obs.ped_wait / PED_REF_SECONDS, TERM_CLIP),
            'seconds': 1.0,
        }

    def _execute(self, obs, request, *, agent=False):
        cost = super()._execute(obs, request, agent=agent)
        if self._interval_costs is not None:
            self._interval_costs.append(sum(cost[key] for key in ('d', 'f', 'p')))
        return cost

    def step(self, action):
        costs = self._interval_costs = []
        try:
            observation, _, terminated, truncated, info = super().step(action)
        finally:
            self._interval_costs = None
        reward = -sum(self.gamma_per_second ** second * cost
                      for second, cost in enumerate(costs))
        info['discount'] = self.gamma_per_second ** info['interval']
        return observation, reward, terminated, truncated, info


class DurationReplayBuffer(ReplayBuffer):
    """Keep one bootstrap coefficient for each executed decision interval.

    The environment must discount costs within each interval using the same
    gamma_per_second. Finite episodes should disable timeout bootstrapping with
    handle_timeout_termination=False.
    """

    def __init__(self, *args, gamma_per_second=0.99, **kwargs):
        if not math.isfinite(gamma_per_second) or not 0 < gamma_per_second <= 1:
            raise ValueError('gamma_per_second must be in (0, 1]')
        super().__init__(*args, **kwargs)
        self.gamma_per_second = float(gamma_per_second)
        self.transition_discounts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        if len(infos) != self.n_envs:
            raise ValueError('one interval info is required per environment')
        intervals = np.asarray([info.get('interval', np.nan) for info in infos], dtype=float)
        if not np.isfinite(intervals).all() or (intervals <= 0).any():
            raise ValueError('each interval must be finite and positive')
        position = self.pos
        super().add(obs, next_obs, action, reward, done, infos)
        self.transition_discounts[position] = self.gamma_per_second ** intervals

    def _get_samples(self, batch_inds, env=None):
        env_indices = np.random.randint(0, high=self.n_envs, size=len(batch_inds))
        next_observations = (self.observations[(batch_inds + 1) % self.buffer_size, env_indices]
                             if self.optimize_memory_usage
                             else self.next_observations[batch_inds, env_indices])
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices], env),
            self.actions[batch_inds, env_indices],
            self._normalize_obs(next_observations, env),
            (self.dones[batch_inds, env_indices]
             * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self.transition_discounts[batch_inds, env_indices].reshape(-1, 1),
        )
        return ReplayBufferSamples(*tuple(map(self.to_torch, data)))
