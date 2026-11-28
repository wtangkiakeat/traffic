"""Train, evaluate, and audit the frozen multi-seed M7 protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import metrics
import m7_analysis as analysis


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hash():
    digest = hashlib.sha256()
    paths = [*Path('src').rglob('*.py'), *Path('scripts').glob('*.py'),
             *Path('tests').glob('test_*.py'),
             Path('scenarios/net/intersection.net.xml'),
             Path('scenarios/net/intersection.add.xml')]
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def study_protocol(full, smoke=False):
    protocol = copy.deepcopy(full)
    protocol['mode'] = 'smoke' if smoke else 'full'
    if smoke:
        protocol['learner_seeds'] = full['learner_seeds'][:2]
        protocol['training_timesteps'] = 3000
        protocol['traffic_splits'] = {name: seeds[:1] for name, seeds in full['traffic_splits'].items()}
    ntraffic = sum(map(len, protocol['traffic_splits'].values()))
    protocol['expected_main_episodes'] = len(protocol['scenarios']) * ntraffic * (
        len(protocol['baselines']) + len(protocol['learner_seeds']))
    protocol['expected_ablation_episodes'] = (len(protocol['scenarios'])
        * len(protocol['traffic_splits'][protocol['ablation']['split']])
        * len(protocol['ablation']['controllers']))
    traffic = [seed for values in protocol['traffic_splits'].values() for seed in values]
    if len(set(traffic)) != len(traffic) or set(traffic) & set(protocol['training_route_seeds']):
        raise ValueError('training and evaluation traffic seeds must be disjoint and unique')
    if len(set(protocol['learner_seeds'])) != len(protocol['learner_seeds']):
        raise ValueError('learner seeds must be unique')
    return protocol


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != metrics.EPISODE_FIELDS:
            raise ValueError('incompatible episode schema: ' + str(path))
        return list(reader)


def model_paths(out, seed):
    directory = out / 'models' / ('seed_%d' % seed)
    tag = 'm7_seed_%d' % seed
    return directory, directory / (tag + '_policy.zip')


def prepare_routes(protocol, verify_only=False):
    from make_routes import generate
    routes = {}
    seeds = sorted(set(protocol['training_route_seeds']) |
                   {n for values in protocol['traffic_splits'].values() for n in values})
    for scenario in protocol['scenarios']:
        for seed in seeds:
            path = Path('scenarios/routes/%s.seed%03d.rou.xml' % (scenario, seed))
            expected = generate(scenario, seed)
            if not path.exists() and not verify_only:
                path.write_text(expected, encoding='utf-8', newline='\n')
            if not path.is_file() or path.read_text(encoding='utf-8') != expected:
                raise ValueError('route missing or differs from deterministic generator: ' + str(path))
            routes['%s:%d' % (scenario, seed)] = file_hash(path)
    return routes


def validate_model(out, seed, protocol):
    from training_artifacts import validate_training_bundle
    _, policy = model_paths(out, seed)
    metadata = validate_training_bundle(
        policy, expected_learner_seed=seed,
        expected_timesteps=protocol['training_timesteps'],
        allowed_route_seeds=protocol['training_route_seeds'])
    if (set(metadata['configured_route_seeds']) != set(protocol['training_route_seeds'])
            or set(metadata['configured_scenarios']) != set(protocol['scenarios'])):
        raise ValueError('model training pool differs from frozen protocol')
    return {'path': str(policy), 'sha256': file_hash(policy)}, metadata


def train_one(out, seed, protocol):
    directory, policy = model_paths(out, seed)
    metadata_path = policy.with_name(policy.stem.removesuffix('_policy') + '_metadata.json')
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous.get('status') == 'complete':
            validate_model(out, seed, protocol)
            print('REUSE validated learner %d' % seed, flush=True)
            return
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, 'scripts/train_dqn.py', '--timesteps', str(protocol['training_timesteps']),
               '--seed', str(seed), '--tag', 'm7_seed_%d' % seed, '--out-dir', str(directory)]
    if any(directory.glob('*_policy.zip')) or metadata_path.exists() or any(directory.glob('training_*.csv')):
        command.append('--overwrite')
    with (out / ('training_seed_%d.log' % seed)).open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
    if result.returncode:
        raise RuntimeError('training failed for learner %d; read its training log' % seed)
    validate_model(out, seed, protocol)
    print('PASS trained learner %d' % seed, flush=True)


def load_data(out, protocol):
    baseline = read_rows(out / 'baselines.csv')
    learners = {seed: read_rows(out / ('learner_%d.csv' % seed)) for seed in protocol['learner_seeds']}
    ablation = read_rows(out / 'ablation.csv')
    policies, metadata = {}, {}
    for seed in protocol['learner_seeds']:
        policies[seed], metadata[seed] = validate_model(out, seed, protocol)
    if len({json.dumps(m['hyperparameters'], sort_keys=True) for m in metadata.values()}) != 1:
        raise ValueError('models do not share frozen hyperparameters')
    if len({json.dumps(m['versions'], sort_keys=True) for m in metadata.values()}) != 1:
        raise ValueError('models were trained with mixed package versions')
    return baseline, learners, ablation, policies


def evaluate(out, protocol, source):
    import run_experiment as runner
    if runner.source_hash() != source:
        raise ValueError('source changed before evaluation')
    policies = {seed: validate_model(out, seed, protocol)[0] for seed in protocol['learner_seeds']}
    traffic = [n for values in protocol['traffic_splits'].values() for n in values]
    jobs = [(out / 'baselines.csv', c, s, n, None, False)
            for s in protocol['scenarios'] for n in traffic for c in protocol['baselines']]
    jobs += [(out / ('learner_%d.csv' % k), 'dqn', s, n, policies[k]['path'], False)
             for k in protocol['learner_seeds'] for s in protocol['scenarios'] for n in traffic]
    jobs += [(out / 'ablation.csv', c, s, n,
              policies[protocol['ablation']['learner_seed']]['path'] if c == 'dqn' else None, True)
             for s in protocol['scenarios']
             for n in protocol['traffic_splits'][protocol['ablation']['split']]
             for c in protocol['ablation']['controllers']]
    existing = {path: {_row_key(r): r for r in read_rows(path)} for path in {j[0] for j in jobs}}
    for count, (path, controller, scenario, seed, policy, no_fairness) in enumerate(jobs, 1):
        key = (controller + ('_nofair' if no_fairness else ''), scenario, seed)
        if key in existing[path]:
            row = existing[path][key]
            if row['source_sha256'] != source:
                raise ValueError('stale source in resumed episode ledger')
        else:
            if source_hash() != source:
                raise ValueError('executable source changed during evaluation')
            row = runner.run_one(controller, None, scenario, seed, 'sumo', False,
                                 no_fairness=no_fairness, policy_path=policy)
            metrics.write_episodes([row], str(path))
            existing[path][key] = row
        print('PASS episode %d/%d %s %s seed %d' % (count, len(jobs), key[0], scenario, seed), flush=True)
    repeats = [('max_pressure', None)] + [('dqn', seed) for seed in protocol['learner_seeds']]
    checked = []
    traffic_seed = protocol['traffic_splits']['confirmatory'][0]
    for controller, learner in repeats:
        path = out / ('baselines.csv' if learner is None else 'learner_%d.csv' % learner)
        original = existing[path][(controller, 'balanced', traffic_seed)]
        policy = policies[learner]['path'] if learner is not None else None
        repeated = runner.run_one(controller, None, 'balanced', traffic_seed, 'sumo', False, policy_path=policy)
        for name in metrics.EPISODE_FIELDS:
            if name == 'wall_clock_s':
                continue
            a, b = original[name], repeated[name]
            same = str(a) == str(b) if name in analysis.TEXT_FIELDS else float(a) == float(b)
            if not same:
                raise ValueError('deterministic repeat differs for %s learner %s: %s' % (controller, learner, name))
        checked.append({'controller': controller, 'learner_seed': learner, 'scenario': 'balanced', 'traffic_seed': traffic_seed})
    (out / 'repeats.json').write_text(json_text(checked))


def _row_key(row):
    return row['controller'], row['scenario'], int(row['seed'])


def artifacts(out):
    return {str(path.relative_to(out)): file_hash(path)
            for path in sorted(out.rglob('*')) if path.is_file()
            and path not in (out / 'status.json', out / 'verification.json')}


def verify_outputs(out, protocol, manifest, *, write=False):
    data = load_data(out, protocol)
    summary = analysis.summarize(protocol, *data[:3], data[3], manifest['routes_sha256'], manifest['source_sha256'])
    report = analysis.render_report(summary)
    if write:
        (out / 'summary.json').write_text(json_text(summary))
        (out / 'report.md').write_text(report)
        analysis.plot_comparisons(summary, out / 'comparison.png')
    elif (out / 'summary.json').read_text() != json_text(summary) or (out / 'report.md').read_text() != report:
        raise ValueError('saved summary/report differs from validated episode ledgers')
    repeats = json.loads((out / 'repeats.json').read_text())
    expected_repeats = {('max_pressure', None)} | {('dqn', k) for k in protocol['learner_seeds']}
    if {(r['controller'], r['learner_seed']) for r in repeats} != expected_repeats or len(repeats) != len(expected_repeats):
        raise ValueError('missing deterministic repeat evidence')
    preflight = json.loads((out / 'preflight/verification.json').read_text())
    if not preflight['verified'] or preflight['source_sha256'] != manifest['source_sha256']:
        raise ValueError('preflight checks are absent, failed, or stale')
    expected_policy = data[3][protocol['learner_seeds'][0]]['sha256']
    if preflight['policy_sha256'] != expected_policy:
        raise ValueError('preflight checked a different policy')
    return summary


def execute(args, out):
    os.environ.setdefault('MPLCONFIGDIR', str((ROOT / 'scratch/matplotlib').resolve()))
    protocol = study_protocol(json.loads(Path('M7_PROTOCOL.json').read_text()), args.smoke)
    if not args.verify_only and not os.environ.get('SUMO_HOME'):
        raise ValueError('source scripts/env.sh or scripts/env.ps1 first')
    source = source_hash()
    routes = prepare_routes(protocol, args.verify_only)
    manifest = {'schema_version': 1, 'protocol_file_sha256': file_hash('M7_PROTOCOL.json'), 'protocol_sha256': hashlib.sha256(json_text(protocol).encode()).hexdigest(),
                'source_sha256': source, 'routes_sha256': routes}
    manifest_path = out / 'manifest.json'
    protocol_path = out / 'protocol.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest or protocol_path.read_text() != json_text(protocol):
            raise ValueError('study source, routes, mode or protocol changed; use a fresh output directory')
    elif args.verify_only:
        raise ValueError('no saved M7 manifest')
    else:
        manifest_path.write_text(json_text(manifest))
        protocol_path.write_text(json_text(protocol))
    if args.verify_only:
        verification = json.loads((out / 'verification.json').read_text())
        if not verification['verified'] or verification['artifacts_sha256'] != artifacts(out):
            raise ValueError('persisted study artifacts are missing or changed')
        summary = verify_outputs(out, protocol, manifest)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(lambda seed: train_one(out, seed, protocol), protocol['learner_seeds']))
        if source_hash() != source:
            raise ValueError('executable source changed during training; use a fresh study directory')
        first_policy = model_paths(out, protocol['learner_seeds'][0])[1]
        with (out / 'preflight.log').open('w') as stream:
            result = subprocess.run([sys.executable, 'scripts/verify_project.py', '--smoke',
                                     '--policy', str(first_policy), '--out-dir', str(out / 'preflight')],
                                    stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        if result.returncode:
            raise RuntimeError('preflight failed; read ' + str(out / 'preflight.log'))
        evaluate(out, protocol, source)
        summary = verify_outputs(out, protocol, manifest, write=True)
        (out / 'verification.json').write_text(json_text({
            'verified': True, 'status': 'complete', 'mode': protocol['mode'],
            'source_sha256': source, 'protocol_sha256': manifest['protocol_sha256'],
            'main_episodes': summary['main_episodes'], 'ablation_episodes': summary['ablation_episodes'],
            'deterministic_repeats': 1 + len(protocol['learner_seeds']),
            'artifacts_sha256': artifacts(out),
        }))
    (out / 'status.json').write_text(json_text({'verified': True, 'status': 'complete', 'mode': protocol['mode']}))
    print('VERIFIED M7 %s: %d main episodes, %d ablations. Evidence in %s'
          % (protocol['mode'], summary['main_episodes'], summary['ablation_episodes'], out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--jobs', type=int, choices=(1, 2), default=2)
    parser.add_argument('--verify-only', action='store_true', help='audit saved evidence without training or simulating')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = args.out_dir or Path('scratch/m7_smoke' if args.smoke else 'results/m7')
    out.mkdir(parents=True, exist_ok=True)
    status = out / 'status.json'
    status.write_text(json_text({'verified': False, 'status': 'incomplete'}))
    try:
        if args.verify_only and (out / 'protocol.json').is_file():
            saved_mode = json.loads((out / 'protocol.json').read_text())['mode']
            if args.smoke and saved_mode != 'smoke':
                parser.error('--smoke does not match the saved full study')
            args.smoke = saved_mode == 'smoke'
        execute(args, out)
    except BaseException as error:
        failed = {'verified': False, 'status': 'failed', 'error': str(error)}
        status.write_text(json_text(failed))
        (out / 'verification.json').write_text(json_text(failed))
        raise


if __name__ == '__main__':
    main()
