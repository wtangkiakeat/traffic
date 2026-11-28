"""Audit the frozen learned-policy target against untouched paired traffic."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from training_artifacts import validate_training_bundle
from m7_analysis import crossed_interval, TEXT_FIELDS, COUNT_FIELDS
import metrics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with Path(path).open() as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=metrics.EPISODE_FIELDS:
            raise ValueError('episode schema differs')
        return list(reader)


def index(rows,controller,seeds,source):
    result={}
    for r in rows:
        key=(r['scenario'],int(r['seed']))
        if key in result or r['controller']!=controller or r['source_sha256']!=source:
            raise ValueError('duplicate, wrong controller or executable source')
        for k in metrics.EPISODE_FIELDS:
            if k not in TEXT_FIELDS and not np.isfinite(float(r[k])):
                raise ValueError('nonfinite metric: '+k)
        for k in COUNT_FIELDS:
            value=float(r[k])
            if value<0 or not value.is_integer():raise ValueError('invalid counter: '+k)
        if (int(r['demanded'])<=0 or int(r['loaded'])!=int(r['demanded'])
                or int(r['vehicles_measured'])!=int(r['arrived']) or int(r['arrived'])<=0
                or int(r['undeparted_records'])!=0
                or not 300<float(r['sim_end'])<=float(r['sim_cap'])
                or float(r['worst_approach_mean_wait'])<0):
            raise ValueError('invalid completed measurement cohort')
        for k in ['collisions','teleports','unfinished','uninserted','running','waiting']:
            if int(r[k])!=0:
                raise ValueError('unserved or unsafe final case: '+str(key)+' '+k)
        if int(r['demanded'])!=int(r['arrived_total']) or int(r['inserted'])!=int(r['demanded']):
            raise ValueError('demand was not conserved')
        if not 0<=float(r['override_rate'])<=1 or not np.isfinite(float(r['mean_time_loss'])):
            raise ValueError('invalid metric')
        result[key]=r
    expected={(s,n) for s in ['balanced','heavy','side_road','uneven'] for n in seeds}
    if set(result)!=expected:
        raise ValueError('final matrix is incomplete')
    return result


def build(selection,baseline,learners):
    seeds=selection['final_seeds'];source=selection['source_sha256']
    base=index(baseline,'max_pressure',seeds,source)
    if set(learners)!=set(selection['policies']):
        raise ValueError('final learner set differs from selection')
    groups={k:index(rows,'dqn',seeds,source) for k,rows in learners.items()}
    for k,group in groups.items():
        for key,r in group.items():
            b=base[key]
            if r['policy_sha256']!=selection['policies'][k]['sha256']:
                raise ValueError('checkpoint changed after selection')
            if r['route_sha256']!=b['route_sha256'] or r['sumo_version']!=b['sumo_version']:
                raise ValueError('unpaired routes or simulator')
            if json.loads(b['controller_config'])!={'margin':2,'fairness_enabled':True}:
                raise ValueError('baseline settings changed')
            if json.loads(r['controller_config'])!={'path':selection['policies'][k]['path'],'fairness_enabled':True}:
                raise ValueError('policy settings changed')
    scenarios=['balanced','heavy','side_road','uneven']
    matrix=np.array([[[float(groups[k][(s,n)]['mean_time_loss'])-float(base[(s,n)]['mean_time_loss'])
                       for s in scenarios] for n in seeds] for k in groups])
    bmean=np.mean([float(r['mean_time_loss']) for r in base.values()])
    delta=float(matrix.mean());gain=-delta/bmean
    interval=crossed_interval(matrix.mean(axis=2),10000,4701)
    per={}
    for j,s in enumerate(scenarios):
        mean=np.mean([float(base[(s,n)]['mean_time_loss']) for n in seeds])
        fairness=np.mean([float(groups[k][(s,n)]['worst_approach_mean_wait'])-float(base[(s,n)]['worst_approach_mean_wait']) for k in groups for n in seeds])
        per[s]={'delta_seconds':float(matrix[:,:,j].mean()),'relative_regression':float(matrix[:,:,j].mean()/mean),
                'worst_wait_delta_seconds':float(fairness)}
    target=selection['target']
    passed=(gain>=target['mean_time_loss_relative_improvement_min']
            and all(v['relative_regression']<=target['max_per_scenario_relative_delay_regression'] for v in per.values())
            and interval[1]<0)
    return {'performance_goal_met':bool(passed),'baseline_mean_time_loss':float(bmean),
            'learned_mean_time_loss':float(bmean+delta),'relative_improvement':float(gain),
            'paired_delta_seconds':delta,'crossed_descriptive_95_interval_seconds':interval,
            'per_scenario':per,'learner_seeds':list(groups),'traffic_seeds':seeds,
            'episodes':len(base)+sum(map(len,groups.values())),
            'method':'Each learner uses identical traffic; bootstrap independently samples learners and common traffic indices, averaging the four scenarios within each draw.',
            'attribution':'Presence-aware teacher initialization followed by genuine duration-aware DQN updates. Not a from-scratch or Pareto-superiority claim.',
            'limitations':['Three learner seeds.','One isolated junction.','Fairness is a separately reported trade-off.']}


def validate_selection(selection,protocol):
    if (selection['final_seeds']!=protocol['sealed_final_seeds']
            or set(selection['policies'])!={str(k) for k in protocol['final_learner_seeds']}
            or selection['target']!=protocol['target']
            or selection['training_steps']!=protocol['selected_algorithm']['training_steps']):
        raise ValueError('selection altered the prescribed target, cohort or training budget')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',default='PERFORMANCE_SELECTION.json')
    p.add_argument('--out-dir',type=Path,default=Path('results/performance/final'))
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();selection=json.loads(Path(a.selection).read_text())
    protocol=json.loads(Path('PERFORMANCE_PROTOCOL.json').read_text())
    validate_selection(selection,protocol)
    if sha('PERFORMANCE_PROTOCOL.json')!=selection['protocol_sha256']:
        raise ValueError('protocol changed')
    import run_m7
    if run_m7.source_hash()!=selection['source_sha256']:
        raise ValueError('source changed after selection freeze')
    for k,policy in selection['policies'].items():
        meta=validate_training_bundle(policy['path'],expected_learner_seed=int(k),expected_timesteps=selection['training_steps'],allowed_route_seeds=range(1,16))
        expected=protocol['selected_algorithm']
        for field in ['gamma_per_second','reward','warmstart','learning_rate','gap_scale','gradient_updates','feature_schema']:
            if meta[field]!=expected[field]:raise ValueError('training algorithm differs: '+field)
        for field,value in expected['teacher'].items():
            if meta['dataset_config'][field]!=value:raise ValueError('teacher differs: '+field)
        if sha(policy['path'])!=policy['sha256']:
            raise ValueError('selected policy hash changed')
    for path,h in selection['selection_artifacts_sha256'].items():
        if sha(path)!=h: raise ValueError('selection evidence changed')
    rows=load(a.out_dir/'baseline.csv')
    from make_routes import generate
    for row in rows:
        route=Path('scenarios/routes/%s.seed%03d.rou.xml'%(row['scenario'],int(row['seed'])))
        if route.read_text()!=generate(row['scenario'],int(row['seed'])) or sha(route)!=row['route_sha256']:
            raise ValueError('final route differs from prescribed generator')
    learned={k:load(a.out_dir/('learner_'+k+'.csv')) for k in selection['policies']}
    result=build(selection,rows,learned)
    text=json.dumps(result,indent=2,sort_keys=True)+'\n'
    out=a.out_dir/'summary.json'
    if a.verify_only:
        if out.read_text()!=text: raise ValueError('summary differs from raw data')
    else:
        out.write_text(text)
        (a.out_dir/'report.md').write_text('# Learned-controller performance\n\n'+
             'Performance goal met: **'+str(result['performance_goal_met'])+'**.\n\n'+
             'Mean delay %.3f s versus %.3f s, improvement %.2f%%.\n\n'%(result['learned_mean_time_loss'],result['baseline_mean_time_loss'],100*result['relative_improvement'])+
             'Paired delta %.3f s, descriptive crossed-bootstrap interval [%.3f, %.3f] s.\n\n'%
             (result['paired_delta_seconds'],*result['crossed_descriptive_95_interval_seconds'])+
             result['attribution']+'\n\nPer-scenario delay and worst-approach wait are in `summary.json`.\n')
    print(text)
    if not result['performance_goal_met']:
        raise SystemExit('Performance goal remains unmet. Final results must not be used to retune this selection.')

if __name__=='__main__':main()
