"""Validate and summarize a crossed learner-by-traffic M7 experiment."""

import json
import math

import numpy as np

import metrics

COUNT_FIELDS = ('demanded', 'loaded', 'inserted', 'arrived_total', 'running', 'waiting',
                'unfinished', 'uninserted', 'undeparted_records', 'teleports', 'collisions',
                'emergency_stops', 'emergency_braking', 'vehicles_measured', 'arrived',
                'fallback_activations', 'decisions')

TEXT_FIELDS = {'controller', 'scenario', 'worst_approach', 'controller_config',
               'policy_sha256', 'route_sha256', 'source_sha256', 'sumo_version'}


def crossed_interval(matrix, resamples=10000, seed=4701):
    """Resample learners and one shared traffic sample independently."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError('bootstrap requires a finite nonempty learner-by-traffic matrix')
    rng = np.random.default_rng(seed)
    learners = rng.integers(values.shape[0], size=(resamples, values.shape[0]))
    traffic = rng.integers(values.shape[1], size=(resamples, values.shape[1]))
    samples = values[learners[:, :, None], traffic[:, None, :]].mean(axis=(1, 2))
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def _key(row):
    return str(row['controller']), str(row['scenario']), int(row['seed'])


def _index(rows, expected, protocol, policies, routes, source, learner=None, ablation=False):
    indexed = {}
    for row in rows:
        if set(metrics.EPISODE_FIELDS) - row.keys():
            raise ValueError('episode is missing required fields')
        key = _key(row)
        if key in indexed:
            raise ValueError('duplicate episode identity: %r' % (key,))
        indexed[key] = row
        for name in metrics.EPISODE_FIELDS:
            if name not in TEXT_FIELDS and not math.isfinite(float(row[name])):
                raise ValueError('nonfinite metric: ' + name)
        counts = {}
        for name in COUNT_FIELDS:
            value = float(row[name])
            if value < 0 or not value.is_integer():
                raise ValueError('count must be a nonnegative integer: ' + name)
            counts[name] = int(value)
        for name in protocol['required_zero_counters']:
            if counts[name] != 0:
                raise ValueError('nonzero safety counter: ' + name)
        if not 0 <= float(row['override_rate']) <= 1:
            raise ValueError('override rate outside [0, 1]')
        if counts['demanded'] != counts['inserted'] + counts['uninserted']:
            raise ValueError('demand accounting does not balance')
        if counts['arrived_total'] + counts['running'] != counts['inserted']:
            raise ValueError('inserted vehicle accounting does not balance')
        if counts['unfinished'] != counts['running']:
            raise ValueError('unfinished trips do not match running vehicles')
        if counts['waiting'] > counts['uninserted']:
            raise ValueError('waiting vehicles exceed uninserted demand')
        if not counts['inserted'] <= counts['loaded'] <= counts['demanded'] or counts['demanded'] <= 0:
            raise ValueError('loaded vehicle accounting does not balance')
        if counts['undeparted_records'] > counts['uninserted'] or counts['arrived'] > counts['arrived_total']:
            raise ValueError('trip records exceed accounted vehicles')
        if not 300 < float(row['sim_end']) <= float(row['sim_cap']):
            raise ValueError('invalid observation window')
        if row['source_sha256'] != source:
            raise ValueError('mixed executable/network source')
        if row['route_sha256'] != routes.get('%s:%d' % (key[1], key[2])):
            raise ValueError('route hash differs from frozen route')
        controller = key[0].removesuffix('_nofair')
        params = protocol['baseline_parameters']
        expected_config = {'fairness_enabled': not ablation}
        if controller == 'fixed_time':
            expected_config['green_seconds'] = params['green_seconds']
        elif controller == 'actuated':
            expected_config['max_gap'] = params['max_gap']
        elif controller == 'max_pressure':
            expected_config['margin'] = params['margin']
        elif controller == 'dqn' and learner in policies:
            expected_config['path'] = policies[learner]['path']
        else:
            raise ValueError('unknown controller or learner')
        if json.loads(row['controller_config']) != expected_config:
            raise ValueError('effective controller configuration differs from protocol')
        expected_policy = policies[learner]['sha256'] if controller == 'dqn' else ''
        if row['policy_sha256'] != expected_policy:
            raise ValueError('policy hash does not identify the prescribed learner')
    if set(indexed) != expected:
        raise ValueError('episode matrix is incomplete or contains unexpected identities')
    return indexed


def _range(values):
    return [float(min(values)), float(max(values))]


def _completion_counts(rows, protocol):
    return {field: sum(int(row[field]) for row in rows)
            for field in protocol['performance_counters']}


def _delay_comparison_valid(rows, protocol):
    return not any(_completion_counts(rows, protocol).values())


def summarize(protocol, baseline_rows, learner_rows, ablation_rows, policies, routes, source):
    """Validate all prescribed identities before computing paired comparisons."""
    scenarios = protocol['scenarios']
    traffic = [n for values in protocol['traffic_splits'].values() for n in values]
    learners = protocol['learner_seeds']
    if set(learner_rows) != set(learners) or set(policies) != set(learners):
        raise ValueError('missing or unexpected learner seed')
    baseline = _index(baseline_rows, {(c, s, n) for c in protocol['baselines']
                      for s in scenarios for n in traffic}, protocol, policies, routes, source)
    policies_indexed = {
        k: _index(learner_rows[k], {('dqn', s, n) for s in scenarios for n in traffic},
                  protocol, policies, routes, source, learner=k) for k in learners}
    ablation = protocol['ablation']
    ablated = _index(ablation_rows,
                     {(c + '_nofair', s, n) for c in ablation['controllers']
                      for s in scenarios for n in protocol['traffic_splits'][ablation['split']]},
                     protocol, policies, routes, source,
                     learner=ablation['learner_seed'], ablation=True)
    all_rows = [*baseline_rows, *ablation_rows,
                *(row for group in learner_rows.values() for row in group)]
    if len({row['sumo_version'] for row in all_rows}) != 1:
        raise ValueError('mixed simulator versions')
    comparisons = {}
    for split, seeds in protocol['traffic_splits'].items():
        comparisons[split] = {}
        for scenario in scenarios:
            matrix = np.array([[float(policies_indexed[k][('dqn', scenario, n)]['mean_time_loss'])
                                - float(baseline[('max_pressure', scenario, n)]['mean_time_loss'])
                                for n in seeds] for k in learners])
            eligible = np.array([[_delay_comparison_valid(
                [policies_indexed[k][('dqn', scenario, n)], baseline[('max_pressure', scenario, n)]], protocol)
                for n in seeds] for k in learners])
            dqn_rows = [policies_indexed[k][('dqn', scenario, n)] for k in learners for n in seeds]
            pressure_rows = [baseline[('max_pressure', scenario, n)] for n in seeds]
            result = {
                'delay_comparison_valid': _delay_comparison_valid(dqn_rows + pressure_rows, protocol),
                'completion_counters': {
                    'dqn': _completion_counts(dqn_rows, protocol),
                    'max_pressure': _completion_counts(pressure_rows, protocol)},
                'mean_delta_seconds': float(matrix.mean()),
                'descriptive_95_interval_seconds': crossed_interval(
                    matrix, protocol['uncertainty']['resamples'], protocol['uncertainty']['seed']),
                'learner_mean_delta_range_seconds': _range(matrix.mean(axis=1)),
                'traffic_mean_delta_range_seconds': _range(matrix.mean(axis=0)),
                'paired_delta_range_seconds': _range(matrix.ravel()),
                'lower_delay_pairs': int(((matrix < 0) & eligible).sum()),
                'lower_conditional_delay_pairs': int((matrix < 0).sum()),
                'eligible_pairs': int(eligible.sum()),
                'paired_cells': int(matrix.size),
                'per_learner_mean_delta_seconds': {
                    str(k): float(matrix[i].mean()) for i, k in enumerate(learners)},
            }
            result['secondary_mean_deltas'] = {
                field: float(np.mean([
                    float(policies_indexed[k][('dqn', scenario, n)][field])
                    - float(baseline[('max_pressure', scenario, n)][field])
                    for k in learners for n in seeds]))
                for field in protocol['secondary_metrics']}
            result['controller_mean_time_loss_seconds'] = {
                c: float(np.mean([float(baseline[(c, scenario, n)]['mean_time_loss']) for n in seeds]))
                for c in protocol['baselines']}
            result['controller_mean_time_loss_seconds']['dqn'] = float(np.mean([
                float(policies_indexed[k][('dqn', scenario, n)]['mean_time_loss'])
                for k in learners for n in seeds]))
            comparisons[split][scenario] = result
    ablation_results = {}
    for c in ablation['controllers']:
        ablation_results[c] = {}
        for scenario in scenarios:
            control = policies_indexed[ablation['learner_seed']] if c == 'dqn' else baseline
            pairs = [(ablated[(c + '_nofair', scenario, n)], control[(c, scenario, n)])
                     for n in protocol['traffic_splits'][ablation['split']]]
            ablation_results[c][scenario] = {
                field: float(np.mean([float(off[field]) - float(on[field]) for off, on in pairs]))
                for field in ['mean_time_loss', *protocol['secondary_metrics']]}
            off_rows, on_rows = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
            off_counts = _completion_counts(off_rows, protocol)
            on_counts = _completion_counts(on_rows, protocol)
            ablation_results[c][scenario].update({
                'delay_comparison_valid': _delay_comparison_valid(off_rows + on_rows, protocol),
                'completion_counters': {'fairness_off': off_counts, 'fairness_on': on_counts},
                'uninserted_difference': off_counts['uninserted'] - on_counts['uninserted'],
                'unfinished_difference': off_counts['unfinished'] - on_counts['unfinished'],
            })
    main_count = len(baseline_rows) + sum(map(len, learner_rows.values()))
    if main_count != protocol['expected_main_episodes'] or len(ablation_rows) != protocol['expected_ablation_episodes']:
        raise ValueError('episode count differs from frozen protocol')
    return {
        'mode': protocol['mode'], 'main_episodes': main_count,
        'ablation_episodes': len(ablation_rows), 'learner_seeds': learners,
        'traffic_splits': protocol['traffic_splits'], 'source_sha256': source,
        'sumo_version': all_rows[0]['sumo_version'], 'comparisons': comparisons,
        'fairness_off_minus_on': ablation_results,
        'performance_counters': _completion_counts(all_rows, protocol),
        'outcome_counters': {
            'baselines': {c: _completion_counts([r for r in baseline_rows if r['controller'] == c], protocol)
                          for c in protocol['baselines']},
            'learners': {str(k): _completion_counts(learner_rows[k], protocol) for k in learners},
            'ablations': {c + '_nofair': _completion_counts(
                [r for r in ablation_rows if r['controller'] == c + '_nofair'], protocol)
                for c in ablation['controllers']}},
        'zero_counters': {field: sum(int(row[field]) for row in all_rows)
                          for field in protocol['required_zero_counters']},
        'interpretation': 'Intervals are descriptive crossed-bootstrap intervals, not multiplicity-adjusted superiority tests.',
        'limitations': ['One isolated road network.',
                        'Historical traffic results had already been inspected.',
                        'Confirmatory traffic has no model-selection role.',
                        'The small learner-seed count limits training-variation precision.',
                        'Pedestrians, priority vehicles and sensor faults are supervisor features, not learned behavior.',
                        'These simulations do not certify road safety.'],
    }


def render_report(summary):
    title = 'Smoke evaluation' if summary['mode'] == 'smoke' else 'M7 evaluation'
    totals = summary['performance_counters']
    completion = ('All prescribed demand completed.' if not any(totals.values()) else
                  'Some policies left demand uninserted or unfinished. These outcomes remain in the study.')
    lines = ['# ' + title, '',
             'The experiment completed %d main episodes and %d fairness ablations.'
             % (summary['main_episodes'], summary['ablation_episodes']), '',
             'Learner seeds: `%s`.' % summary['learner_seeds'], completion,
             'Unfinished=%d, uninserted=%d, running=%d, waiting=%d across all episode rows.'
             % tuple(totals[name] for name in ('unfinished', 'uninserted', 'running', 'waiting')),
             'Collision and teleport counters are zero.', '',
             'Delay is conditional on completed trips. A censored comparison cannot establish a delay win.',
             'DQN minus tuned max-pressure is paired by scenario and traffic seed. Negative means lower conditional DQN delay.',
             'All prescribed seeds remain in each matrix, including policies with incomplete demand.',
             'The 95% descriptive interval independently resamples learners and a shared traffic sample.',
             'It is not a formal or multiplicity-adjusted superiority test.',
             'Method reference: [Owen, 2007](https://arxiv.org/abs/0712.1111), separate row and column resampling.', '']
    for split, scenarios in summary['comparisons'].items():
        lines += ['## ' + split.capitalize() + ' traffic', '',
                  '| scenario | DQN delay (s) | max-pressure delay (s) | paired difference (s) | descriptive 95% interval (s) | lower conditional-delay pairs | delay comparison | DQN uninserted / unfinished | max-pressure uninserted / unfinished |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for scenario, r in scenarios.items():
            means = r['controller_mean_time_loss_seconds']
            low, high = r['descriptive_95_interval_seconds']
            dqn, pressure = r['completion_counters']['dqn'], r['completion_counters']['max_pressure']
            validity = 'complete demand' if r['delay_comparison_valid'] else 'censored'
            lines.append('| %s | %.2f | %.2f | %+.2f | [%+.2f, %+.2f] | %d/%d | %s | %d / %d | %d / %d |' % (
                scenario, means['dqn'], means['max_pressure'], r['mean_delta_seconds'], low, high,
                r['lower_conditional_delay_pairs'], r['paired_cells'], validity,
                dqn['uninserted'], dqn['unfinished'], pressure['uninserted'], pressure['unfinished']))
        lines += ['', 'Completion counts total actual episode rows: DQN has one row per learner and traffic seed; max-pressure has one per traffic seed.',
                  'Learner ranges, traffic ranges, per-learner completion counters, and secondary metrics are in `summary.json`.', '']
    lines += ['## Fairness ablation', '',
              'The fairness rule is disabled only for max-pressure and learner seed 0 on confirmatory traffic.',
              'Safety timing and clearance rules remain enabled. Values below are fairness-off minus fairness-on.',
              'Count differences are totals across traffic seeds; delay differences are seed means.', '',
              '| controller | scenario | conditional delay difference (s) | worst-approach wait difference (s) | uninserted difference | unfinished difference | delay comparison |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for controller, scenarios in summary['fairness_off_minus_on'].items():
        for scenario, row in scenarios.items():
            validity = 'complete demand' if row['delay_comparison_valid'] else 'censored'
            lines.append('| %s | %s | %+.2f | %+.2f | %+d | %+d | %s |' % (
                controller, scenario, row['mean_time_loss'], row['worst_approach_mean_wait'],
                row['uninserted_difference'], row['unfinished_difference'], validity))
    lines += ['', '## Limits', ''] + ['- ' + item for item in summary['limitations']]
    lines += ['', 'The performance target and experiment completion are separate. A complete study may retain a negative DQN result.', '']
    return '\n'.join(lines)


def plot_comparisons(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(summary['comparisons']), figsize=(11, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, (split, scenarios) in zip(axes, summary['comparisons'].items()):
        for i, (scenario, row) in enumerate(scenarios.items()):
            low, high = row['descriptive_95_interval_seconds']
            mean = row['mean_delta_seconds']
            axis.errorbar(i, mean, yerr=[[max(0, mean - low)], [max(0, high - mean)]],
                          fmt='o' if row['delay_comparison_valid'] else 'x', capsize=5,
                          color='#315a89' if row['delay_comparison_valid'] else '#a33a32')
        axis.axhline(0, color='#777777', linewidth=1)
        axis.set_xticks(range(len(scenarios)), list(scenarios), rotation=15)
        axis.set_title(split.capitalize() + ' traffic')
        axis.grid(alpha=.2)
    axes[0].set_ylabel('DQN minus max-pressure mean time loss (s)')
    fig.suptitle('Crossed learner/traffic bootstrap: descriptive 95% intervals; red x = censored delay')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
