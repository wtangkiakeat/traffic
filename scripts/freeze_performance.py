"""Freeze validated checkpoints before generating any new final traffic."""
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_m7
from training_artifacts import validate_training_bundle
from performance_report import build,load,sha,validate_selection


def main():
    protocol=json.loads(Path('PERFORMANCE_PROTOCOL.json').read_text())
    if any(Path('scenarios/routes').glob('*.seed3??.rou.xml')):
        raise ValueError('final traffic already exists; cannot select after opening it')
    policies={}
    for k in protocol['final_learner_seeds']:
        p=Path('results/performance/models/seed_%d/performance_seed_%d_policy.zip'%(k,k))
        meta=validate_training_bundle(p,expected_learner_seed=k,expected_timesteps=10000,allowed_route_seeds=range(1,16))
        expected=protocol['selected_algorithm']
        for field in ['gamma_per_second','reward','warmstart','learning_rate','gap_scale','gradient_updates','feature_schema']:
            if meta[field]!=expected[field]:raise ValueError('algorithm changed: '+field)
        for field,value in expected['teacher'].items():
            if meta['dataset_config'][field]!=value:raise ValueError('teacher changed: '+field)
        policies[str(k)]={'path':str(p),'sha256':sha(p)}
    selection={'protocol_sha256':sha('PERFORMANCE_PROTOCOL.json'),
               'source_sha256':run_m7.source_hash(),'final_seeds':protocol['sealed_final_seeds'],
               'training_steps':10000,'policies':policies,'target':protocol['target']}
    validate_selection(selection,protocol)
    validation=Path('results/performance/validation')
    base=load(validation/'baseline.csv')
    learners={k:load(validation/('learner_'+k+'.csv')) for k in policies}
    check=copy.deepcopy(selection);check['final_seeds']=protocol['validation_seeds']
    result=build(check,base,learners)
    validation.mkdir(parents=True,exist_ok=True)
    (validation/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    if not result['performance_goal_met']:
        raise SystemExit('validation target failed; sealed final traffic remains unopened')
    evidence=[*validation.glob('*.csv'),validation/'summary.json',Path('results/performance/dataset.npz'),Path('results/performance/dataset.json')]
    selection['selection_artifacts_sha256']={str(p):sha(p) for p in evidence}
    path=Path('PERFORMANCE_SELECTION.json')
    if path.exists():raise ValueError('selection already frozen')
    path.write_text(json.dumps(selection,indent=2,sort_keys=True)+'\n')
    print('Frozen all three policies; validation improvement %.2f%%'%(100*result['relative_improvement']))

if __name__=='__main__':main()
