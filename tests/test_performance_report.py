"""The performance goal requires a real paired gain and complete demand."""
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts'),str(Path(__file__).resolve().parents[1]/'src')]
from performance_report import build,validate_selection
import metrics


def fixture():
    p=json.loads(Path('PERFORMANCE_PROTOCOL.json').read_text())
    s={'final_seeds':p['sealed_final_seeds'],'source_sha256':'fixed',
       'policies':{str(k):{'path':str(k)+'.zip','sha256':'model'+str(k)} for k in p['final_learner_seeds']},'target':p['target'],'training_steps':10000}
    def row(scene,seed,k=None):
        r={name:0 for name in metrics.EPISODE_FIELDS}
        r.update(scenario=scene,seed=seed,controller='max_pressure' if k is None else 'dqn',
                 source_sha256='fixed',route_sha256=scene+str(seed),sumo_version='fixed',
                 demanded=100,loaded=100,inserted=100,arrived_total=100,arrived=90,vehicles_measured=90,sim_end=600,sim_cap=5400,mean_time_loss=20 if k is None else 18,
                 policy_sha256='' if k is None else 'model'+k,
                 controller_config=json.dumps({'margin':2,'fairness_enabled':True} if k is None else {'path':k+'.zip','fairness_enabled':True}))
        return r
    base=[row(scene,n) for scene in p['scenarios'] for n in s['final_seeds']]
    learners={k:[row(scene,n,k) for scene in p['scenarios'] for n in s['final_seeds']] for k in s['policies']}
    return s,base,learners

class ReportTests(unittest.TestCase):
    def test_paired_ten_percent_gain_passes(self):
        result=build(*fixture())
        self.assertTrue(result['performance_goal_met'])
        self.assertAlmostEqual(result['relative_improvement'],.1)
        self.assertEqual(result['episodes'],320)

    def test_small_gain_does_not_close_goal(self):
        s,b,l=fixture()
        for rows in l.values():
            for r in rows:r['mean_time_loss']=19.5
        self.assertFalse(build(s,b,l)['performance_goal_met'])

    def test_large_aggregate_gain_cannot_hide_scenario_regression(self):
        s,b,l=fixture()
        for rows in l.values():
            for r in rows:r['mean_time_loss']=20.6 if r['scenario']=='heavy' else 15
        self.assertFalse(build(s,b,l)['performance_goal_met'])

    def test_missing_learner_or_trip_is_rejected(self):
        s,b,l=fixture();del l['1']
        with self.assertRaises(ValueError):build(s,b,l)
        s,b,l=fixture();l['0'][0]['uninserted']=1
        with self.assertRaises(ValueError):build(s,b,l)

    def test_changed_model_route_and_baseline_are_rejected(self):
        for field,value in [('policy_sha256','other'),('route_sha256','other')]:
            s,b,l=fixture();l['0'][0][field]=value
            with self.assertRaises(ValueError):build(s,b,l)
        s,b,l=fixture();b[0]['controller_config']=json.dumps({'margin':0,'fairness_enabled':True})
        with self.assertRaises(ValueError):build(s,b,l)

    def test_selection_cannot_reduce_cohort_or_relax_target(self):
        p=json.loads(Path('PERFORMANCE_PROTOCOL.json').read_text())
        for field,value in [('final_seeds',[301]),('policies',{'0':{}}),('target',{}),('training_steps',1)]:
            s,_,_=fixture();s[field]=value
            with self.assertRaises(ValueError):validate_selection(s,p)

    def test_nonfinite_secondary_metrics_are_rejected(self):
        s,b,l=fixture();l['0'][0]['worst_approach_mean_wait']=float('nan')
        with self.assertRaises(ValueError):build(s,b,l)

if __name__=='__main__':unittest.main()
