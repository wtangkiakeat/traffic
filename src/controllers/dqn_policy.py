"""Runs a trained DQN policy as an ordinary controller.

It implements the same `decide(obs)` interface as fixed-time, actuated and
max-pressure, so it goes through the same experiment runner and is measured the
same way. That is the point of the interface: the learned policy gets no special
treatment in the harness.

The feature encoding comes from src/features.py, the same module the training
environment uses, so the policy cannot be evaluated on different inputs from the
ones it trained on.

The harness calls `decide` on every simulated second, while training only queried
the policy at moments the supervisor would honour. That difference is harmless: at
every other moment the supervisor ignores the request anyway, and the policy sees
the same features either way.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import features
from observation import ActionRequest

ACTIONS = (ActionRequest.HOLD, ActionRequest.REQUEST_SWITCH)


class DqnPolicyController:
    name = "dqn"

    def __init__(self, path=None, deterministic=True):
        from stable_baselines3 import DQN

        path = path or os.path.join("results", "dqn_policy")
        if not os.path.exists(path + ".zip") and not os.path.exists(path):
            raise SystemExit(
                "no trained policy at %s.zip. Run scripts/train_dqn.py first." % path)
        self.model = DQN.load(path, device="cpu")
        self.deterministic = deterministic

    def decide(self, obs):
        vector = features.encode(obs)
        action, _ = self.model.predict(vector, deterministic=self.deterministic)
        return ACTIONS[int(action)]
