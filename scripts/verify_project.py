"""Verify the project with a saved policy, committed demand, and the real simulator."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ['LIBSUMO_AS_TRACI'] = '1'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))


def run_check(command, log):
    with log.open('w') as stream:
        result = subprocess.run([sys.executable, *command], stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Check failed. Read {log}\n{log.read_text()[-4000:]}")
    print(f"PASS {' '.join(command)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='results/performance/models/seed_0/performance_seed_0_policy')
    parser.add_argument('--out-dir', default='scratch/policy_verification')
    parser.add_argument('--smoke', action='store_true', help='one seed per scenario')
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'verification.json').write_text(json.dumps({
        'verified': False, 'status': 'incomplete',
        'policy': args.policy, 'mode': 'smoke' if args.smoke else 'held_out',
    }, indent=2) + '\n')
    policy = Path(args.policy)
    if not policy.is_file():
        policy = Path(str(policy) + '.zip')
    if not policy.is_file():
        parser.error('run scripts/run_m7.py first or pass a trained --policy path')
    if not os.environ.get('SUMO_HOME'):
        parser.error('source scripts/env.sh or scripts/env.ps1 first')
    os.environ.setdefault('MPLCONFIGDIR', str((ROOT / 'scratch/matplotlib').resolve()))

    from make_routes import SCENARIOS, EVAL_SEEDS, TRAINING_SEEDS, generate
    import run_experiment as runner
    import metrics

    metadata_path = policy.with_name(policy.stem.removesuffix('_policy') + '_metadata.json')
    from training_artifacts import validate_training_bundle
    metadata = validate_training_bundle(policy)
    print('PASS checkpoint hash, learning updates, training inputs, and seed isolation', flush=True)

    for scenario in SCENARIOS:
        for seed in [*TRAINING_SEEDS, *EVAL_SEEDS]:
            actual = Path(runner.route_path(scenario, seed)).read_text(encoding='utf-8')
            if actual != generate(scenario, seed):
                raise ValueError(f'route differs from generator: {scenario}, {seed}')
    print('PASS all 120 route files match the generator', flush=True)
    for test in sorted(Path('tests').glob('test_*.py')):
        run_check([str(test)], out / f'{test.stem}.log')

    Path('scratch').mkdir(exist_ok=True)
    shutil.copyfile(runner.route_path('balanced', 1), 'scratch/m1.rou.xml')
    run_check(['scripts/verify_m1.py'], out / 'network.log')
    run_check(['scripts/demo_features.py'], out / 'features.log')
    with Path('results/feature_events.csv').open() as stream:
        events = list(csv.DictReader(stream))
    preempted = {vehicle for vehicle in ('ambulance_1', 'ambulance_2', 'ambulance_3')
                 if any('emergency preemption' in e['reason'] and vehicle in e['reason']
                        for e in events)}
    if len(preempted) != 3:
        raise ValueError('feature demonstration did not preempt for every ambulance')
    if not any('bus priority' in e['reason'] and 'bus_late' in e['reason'] for e in events):
        raise ValueError('late bus did not receive priority')
    if any('bus priority' in e['reason'] and 'bus_on_time' in e['reason'] for e in events):
        raise ValueError('on-time bus incorrectly received priority')
    if not any(e['mode'] == 'fallback_fixed' for e in events):
        raise ValueError('detector failure did not activate fallback')
    if not any(float(e['time']) >= 780 and e['mode'] == 'normal' for e in events):
        raise ValueError('detectors did not recover after the failure window')
    pedestrians = metrics.parse_pedestrians('scratch/demo.personinfo.xml')
    if not pedestrians or pedestrians['pedestrians'] != 20:
        raise ValueError('feature demonstration did not complete all 20 pedestrian trips')

    seeds = EVAL_SEEDS[:1] if args.smoke else EVAL_SEEDS
    rows = []
    episode_path = out / 'episodes.csv'
    for scenario in sorted(SCENARIOS):
        for seed in seeds:
            for controller in runner.CONTROLLERS:
                row = runner.run_one(controller, None, scenario, seed, 'sumo', False,
                                     policy_path=str(policy))
                for field in ('unfinished', 'uninserted', 'running', 'waiting',
                              'teleports', 'collisions'):
                    if row[field] != 0:
                        raise ValueError(f'{controller}/{scenario}/{seed}: {field}={row[field]}')
                if row['arrived_total'] != row['demanded']:
                    raise ValueError('not every demanded vehicle completed its trip')
                if not 0 <= row['override_rate'] <= 1:
                    raise ValueError('invalid override rate')
                if not 300 < row['sim_end'] <= row['sim_cap']:
                    raise ValueError('invalid measurement window')
                rows.append(row)
                metrics.write_episodes([row], str(episode_path))
            print(f'PASS {scenario} seed {seed}, all controllers', flush=True)

    for controller, scenario in [('fixed_time', 'heavy'), ('max_pressure', 'balanced'),
                                 ('dqn', 'balanced')]:
        original = next(r for r in rows if r['controller'] == controller
                        and r['scenario'] == scenario and r['seed'] == seeds[0])
        repeated = runner.run_one(controller, None, scenario, seeds[0], 'sumo', False,
                                  policy_path=str(policy))
        for field in metrics.EPISODE_FIELDS:
            if field != 'wall_clock_s' and original.get(field) != repeated.get(field):
                raise ValueError(f'deterministic repeat differs for {controller}: {field}')
        metrics.write_episodes([repeated], str(episode_path))
    with episode_path.open() as stream:
        persisted = list(csv.DictReader(stream))
    if len(persisted) != len(rows):
        raise ValueError('episode CSV contains stale or duplicate experiment rows')

    table_command = ['scripts/make_table.py', '--episodes', str(episode_path),
                     '--out', str(out / 'results_table.md')]
    if args.smoke:
        table_command.append('--allow-partial')
    run_check(table_command, out / 'table.log')
    comparisons = {}
    for scenario in sorted(SCENARIOS):
        pairs = []
        for seed in seeds:
            pair = {r['controller']: r for r in rows
                    if r['scenario'] == scenario and r['seed'] == seed}
            pairs.append(pair['dqn']['mean_time_loss'] - pair['max_pressure']['mean_time_loss'])
        comparisons[scenario] = {
            'seeds': seeds, 'mean_delta_seconds': sum(pairs) / len(pairs),
            'min_delta_seconds': min(pairs), 'max_delta_seconds': max(pairs),
            'dqn_lower_delay_seeds': sum(delta < 0 for delta in pairs),
        }
    summary = {
        'verified': True, 'status': 'complete', 'mode': 'smoke' if args.smoke else 'held_out',
        'runs': len(rows), 'deterministic_repeats': 3, 'route_files_checked': 120,
        'source_sha256': runner.source_hash(),
        'policy_sha256': hashlib.sha256(policy.read_bytes()).hexdigest(),
        'training_metadata_sha256': runner.file_hash(metadata_path),
        'sumo_version': rows[0]['sumo_version'],
        'dqn_minus_max_pressure': comparisons,
        'limits': ['one training seed', 'one isolated intersection',
                   'no pedestrians or priority vehicles in training demand',
                   'held-out results must not be used for retuning'],
    }
    (out / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"VERIFIED {len(rows)} runs and 3 deterministic repeats. Evidence in {out}", flush=True)


if __name__ == '__main__':
    main()
