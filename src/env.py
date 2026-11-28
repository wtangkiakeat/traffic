"""The Gymnasium environment. One simulated intersection, two actions.

THE DESIGN DECISION THAT MATTERS
================================
The agent is queried only at moments where its action will actually be carried out.

A supervisor sits between the policy and the signal, and several of its rules
outrank the controller: minimum green, maximum green, emergency preemption, the
fairness floor, and transit priority. If the agent were asked for an action at a
moment when one of those rules decides, the replay buffer would store the agent's
action next to the consequences of a different action, and the agent would learn
from decisions it never made. That is the single easiest way to get a plausible
looking training curve from a policy that learned nothing.

So `step` applies the action and then advances the simulation, driving the
supervisor itself, until it reaches the next moment where `priority_decision`
returns None. At those moments, and only those, the executed action equals the
requested action by construction.

THE REWARD
==========
    r = -( d + 0.3 * f + 0.1 * p )

    d   vehicle-seconds of halting accrued across all approaches during the
        interval, divided by QUEUE_REF times the interval length. It is a
        difference over the interval, not a cumulative total, because a cumulative
        total depends on history the observation does not contain.
    f   the worst approach wait divided by the fairness threshold, clipped at 3.
        It is deliberately NOT capped at the threshold. A penalty that stops growing
        where starvation begins removes the incentive exactly when it is needed.
    p   pedestrian wait over its own reference, clipped at 3, and zero when no
        pedestrian is waiting.

The weights are round numbers and they are not validated. Wei et al. report that
small changes in weighting can change results substantially and that there is no
principled way to choose them, so they are written as a starting point and every
term is logged separately in `info` so you can see whether it ever moves a decision.
"""

import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features
import phases
from adapter import SumoAdapter
from config import FAIRNESS_THRESHOLD_SECONDS
from observation import ActionRequest
from supervisor import SafetySupervisor, group_of_phase

NET = os.path.join("scenarios", "net", "intersection.net.xml")
ADD = os.path.join("scenarios", "net", "intersection.add.xml")
ROUTE_DIR = os.path.join("scenarios", "routes")

SIM_CAP_SECONDS = 5400
MAX_DEPART_DELAY = 900

WEIGHT_FAIRNESS = 0.3
WEIGHT_PEDESTRIAN = 0.1
PED_REF_SECONDS = 60.0
TERM_CLIP = 3.0

ACTIONS = (ActionRequest.HOLD, ActionRequest.REQUEST_SWITCH)


class SumoSignalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenarios, seeds, binary="sumo", fairness_enabled=True):
        super().__init__()
        self.scenarios = list(scenarios)
        self.seeds = list(seeds)
        self.binary = binary
        self.fairness_enabled = fairness_enabled

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.5, shape=(features.N_FEATURES,), dtype=np.float32)

        self._episode = 0
        self.adapter = None
        self.supervisor = None
        self._last_obs = None
        self.episode_terms = {"d": 0.0, "f": 0.0, "p": 0.0, "steps": 0}
        # Overrides while the supervisor drives itself between decision points.
        # These are expected and healthy: max green and the fairness floor firing.
        self.episode_forced = 0
        # Overrides of the AGENT's own action. This must stay 0. Anything else means
        # the replay buffer holds an action that was not the one executed.
        self.episode_overrides = 0
        self.episode_decisions = 0
        self._scenario = None
        self._seed = None

    # -- plumbing --------------------------------------------------------------

    def _route_file(self, scenario, seed):
        return os.path.join(ROUTE_DIR, "%s.seed%03d.rou.xml" % (scenario, seed))

    def _close_adapter(self):
        if self.adapter is not None:
            try:
                self.adapter.close()
            except Exception:
                pass
            self.adapter = None

    def _is_decision_point(self, obs):
        """True when the supervisor will honour whatever the controller asks."""
        return self.supervisor.will_honour_controller(obs)

    def _advance_to_decision(self, max_steps=SIM_CAP_SECONDS):
        """Runs the supervisor on HOLD until the agent is in control again.

        Returns (observation, halting_vehicle_seconds, elapsed_seconds, finished).
        """
        halting_seconds = 0.0
        elapsed = 0.0
        for _ in range(max_steps):
            if not self.adapter.running():
                return None, halting_seconds, elapsed, True
            obs = self.adapter.observe(self.supervisor.phase, self.supervisor.decision_elapsed)
            if self._is_decision_point(obs):
                return obs, halting_seconds, elapsed, False
            action = self.supervisor.step(obs, ActionRequest.HOLD)
            if action.overridden:
                self.episode_forced += 1
            self.adapter.apply(action.state)
            self._note_green(action, obs)
            self.adapter.step()
            halting_seconds += sum(obs.queues.values())
            elapsed += 1.0
        return None, halting_seconds, elapsed, True

    def _note_green(self, action, obs):
        if action.phase_name in ("ns_green", "ew_green", "ew_green_walk",
                                 "ew_green_ped_clear"):
            self.adapter.note_green(
                "ns" if action.phase_name.startswith("ns") else "ew", obs.time)

    # -- gymnasium api ---------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._close_adapter()

        scenario = self.scenarios[self._episode % len(self.scenarios)]
        run_seed = self.seeds[(self._episode // len(self.scenarios)) % len(self.seeds)]
        self._episode += 1

        self.adapter = SumoAdapter(
            self.binary, NET, ADD, self._route_file(scenario, run_seed),
            extra_args=["--max-depart-delay", str(MAX_DEPART_DELAY),
                        "--end", str(SIM_CAP_SECONDS),
                        "--seed", str(run_seed)],
            wait_refresh_steps=5)
        self.supervisor = SafetySupervisor(fairness_enabled=self.fairness_enabled)
        self.adapter.start()

        self.episode_terms = {"d": 0.0, "f": 0.0, "p": 0.0, "steps": 0}
        self.episode_forced = 0
        self.episode_overrides = 0
        self.episode_decisions = 0
        self._scenario, self._seed = scenario, run_seed

        obs, _, _, finished = self._advance_to_decision()
        if finished or obs is None:
            # Degenerate episode. Return zeros and let the caller terminate.
            self._last_obs = None
            return np.zeros(features.N_FEATURES, dtype=np.float32), {
                "scenario": scenario, "seed": run_seed}
        self._last_obs = obs
        return features.encode(obs), {"scenario": scenario, "seed": run_seed}

    def step(self, action):
        request = ACTIONS[int(action)]
        obs = self._last_obs
        if obs is None:
            return (np.zeros(features.N_FEATURES, dtype=np.float32), 0.0, True, False, {})

        executed = self.supervisor.step(obs, request)
        self.episode_decisions += 1
        if executed.overridden:
            # Should not happen at a decision point. Counted so that a design error
            # shows up as a number rather than as a silently wrong replay buffer.
            self.episode_overrides += 1
        self.adapter.apply(executed.state)
        self._note_green(executed, obs)
        self.adapter.step()

        halting_seconds = sum(obs.queues.values())
        elapsed = 1.0

        next_obs, extra_halting, extra_elapsed, finished = self._advance_to_decision()
        halting_seconds += extra_halting
        elapsed += extra_elapsed

        reference = next_obs if next_obs is not None else obs
        d = halting_seconds / (features.QUEUE_REF * max(elapsed, 1.0))
        worst = max(reference.waits.values()) if reference.waits else 0.0
        f = min(worst / FAIRNESS_THRESHOLD_SECONDS, TERM_CLIP)
        p = min(reference.ped_wait / PED_REF_SECONDS, TERM_CLIP) if reference.ped_wait else 0.0
        reward = -(d + WEIGHT_FAIRNESS * f + WEIGHT_PEDESTRIAN * p)

        self.episode_terms["d"] += d
        self.episode_terms["f"] += WEIGHT_FAIRNESS * f
        self.episode_terms["p"] += WEIGHT_PEDESTRIAN * p
        self.episode_terms["steps"] += 1

        info = {"term_d": d, "term_f": WEIGHT_FAIRNESS * f, "term_p": WEIGHT_PEDESTRIAN * p,
                "interval": elapsed}
        if finished or next_obs is None:
            info["episode_terms"] = dict(self.episode_terms)
            info["episode_overrides"] = self.episode_overrides
            info["episode_forced"] = self.episode_forced
            info["episode_decisions"] = self.episode_decisions
            info["episode_scenario"] = self._scenario
            info["episode_seed"] = self._seed
            self._last_obs = None
            return features.encode(reference), reward, True, False, info

        self._last_obs = next_obs
        return features.encode(next_obs), reward, False, False, info

    def close(self):
        self._close_adapter()
