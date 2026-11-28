"""The saved schema controls inference even when both encoders have 13 inputs."""
import os
os.environ['LIBSUMO_AS_TRACI']='1'
from pathlib import Path
import sys
import tempfile
import unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parents[1]/'src/controllers')]
import torch
from stable_baselines3 import DQN
from performance_env import PerformanceSignalEnv
from observation import Observation,ActionRequest
from dqn_policy import DqnPolicyController

class PolicyTests(unittest.TestCase):
    def test_schema_survives_save_load_and_uses_opposing_queue(self):
        torch.set_num_threads(1)
        env=PerformanceSignalEnv(['balanced'],[1])
        model=DQN('MlpPolicy',env,policy_kwargs={'net_arch':[]},seed=0,device='cpu')
        model.feature_schema='phase_relative_v1'
        with torch.no_grad():
            layer=model.q_net.q_net[0]
            layer.weight.zero_();layer.bias.zero_()
            layer.weight[1,1]=1;layer.bias[1]=-.25
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/'probe')
            model.save(path)
            controller=DqnPolicyController(path)
            observation=Observation(time=10,phase_group='ns',phase_name='ns_green',elapsed_in_phase=11,
                                    queues={'N2C':0,'S2C':0,'E2C':20,'W2C':0})
            self.assertIs(controller.decide(observation),ActionRequest.REQUEST_SWITCH)
        env.close()

if __name__=='__main__':
    unittest.main()
