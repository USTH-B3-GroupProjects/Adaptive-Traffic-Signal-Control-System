"""Evaluate the seed200 best policy against archived seed100 and baseline runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DRL.artifacts import ROOT, artifact_seed, output_path
from DRL.metrics import SCENARIOS, METRICS, aggregate_episodes, episode_summary

SEEDS = (57, 367, 1024)
METHODS = ('fixed_time', 'rule_based', 'drl_ppo_seed100', 'drl_ppo_seed200')
LABELS = {
    'fixed_time': 'Fixed-Time',
    'rule_based': 'Rule-Based',
    'drl_ppo_seed100': 'PPO seed 100',
    'drl_ppo_seed200': 'PPO seed 200 best',
}
COLORS = {
    'fixed_time': '#737b85',
    'rule_based': '#e58d2c',
    'drl_ppo_seed100': '#9562a6',
    'drl_ppo_seed200': '#157f99',
}
METRIC_LABELS = {
    'queue_length': 'Queue (vehicles)',
    'waiting_time': 'Waiting (s)',
    'average_speed': 'Speed (m/s)',
    'arrived_count': 'Arrivals',
    'vehicles_in_network': 'Network vehicles',
}
SOURCE_EVALUATION = ROOT/'evaluation/seed100_eval_57_367_1024'
SOURCE_RESULTS = ROOT/'results/seed100_eval_57_367_1024'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Refusing to write an empty CSV: {path}')
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_episode(rows, method, scenario, seed):
    if len(rows) != 720:
        raise ValueError(f'Expected 720 samples: {method}/{scenario}/{seed}')
    typed = []
    for index, row in enumerate(rows):
        if (row['method'] != method or row['scenario'] != scenario
                or int(row['seed']) != seed
                or abs(float(row['simulation_time']) - 5*(index+1)) > 1e-8):
            raise ValueError(f'Metric identity/time mismatch: {method}/{scenario}/{seed}/{index}')
        typed.append({**row, 'seed': seed, **{key: float(row[key]) for key in METRICS}})
    episode = episode_summary(typed)
    if float(episode['end_time']) != 3600 or episode['samples'] != 720:
        raise ValueError(f'Incomplete episode: {method}/{scenario}/{seed}')
    return episode


def validate_method_data(method, expected_method):
    folder = SOURCE_EVALUATION/method
    metrics_path, episodes_path = folder/'metrics.csv', folder/'episodes.csv'
    if not metrics_path.is_file() or not episodes_path.is_file():
        return None
    rows = read_csv(metrics_path)
    groups = {}
    for row in rows:
        groups.setdefault((row['scenario'], int(row['seed'])), []).append(row)
    expected = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
    if set(groups) != expected:
        return None
    episodes = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            episode = checked_episode(groups[scenario, seed], expected_method, scenario, seed)
            episodes.append(episode)
    supplied = {(row['scenario'], int(row['seed'])): row for row in read_csv(episodes_path)}
    if set(supplied) != expected:
        return None
    for episode in episodes:
        source = supplied[episode['scenario'], int(episode['seed'])]
        for metric in METRICS:
            if not math.isclose(float(source[metric]), float(episode[metric]),
                                rel_tol=1e-10, abs_tol=1e-8):
                return None
    return rows, episodes


def source_settings_match():
    metadata_path = SOURCE_RESULTS/'run_metadata.json'
    if not metadata_path.is_file():
        return False
    try:
        settings = json.loads(metadata_path.read_text(encoding='utf-8')).get('settings', {})
    except (OSError, TypeError, ValueError):
        return False
    return settings.get('min_green') == 15 and settings.get('all_red_time') == 3


def write_method_data(output_root, output_method, rows, episodes, source_label):
    directory = output_root/output_method
    directory.mkdir(parents=True, exist_ok=False)
    changed_rows = [{**row, 'method': output_method} for row in rows]
    changed_episodes = [{**row, 'method': output_method} for row in episodes]
    write_csv(directory/'metrics.csv', changed_rows)
    write_csv(directory/'episodes.csv', changed_episodes)
    for scenario in SCENARIOS:
        for seed in SEEDS:
            stem = f'{scenario}_seed{seed}'
            sample = [row for row in changed_rows
                      if row['scenario'] == scenario and int(row['seed']) == seed]
            episode = [row for row in changed_episodes
                       if row['scenario'] == scenario and int(row['seed']) == seed]
            write_csv(directory/f'metrics_{stem}.csv', sample)
            write_csv(directory/f'episode_{stem}.csv', episode)
    return [dict(method=output_method, scenario=row['scenario'], seed=row['seed'],
                 wall_seconds=row.get('wall_seconds', 0), source=source_label)
            for row in episodes]


def add_raw_episodes(raw, method, rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['scenario'], int(row['seed'])), []).append(row)
    for (scenario, seed), episode_rows in groups.items():
        raw[method, scenario, seed] = episode_rows


def load_existing_runtime(method):
    path = SOURCE_RESULTS/f'runtime_{method}.csv'
    if not path.is_file():
        return {}
    return {(row['scenario'], int(row['seed'])): row.get('wall_seconds', 0)
            for row in read_csv(path)}


def plot_results(output_root, episode_map, raw):
    plots = output_root/'plots'
    plots.mkdir(parents=True, exist_ok=True)
    created = []

    def save(fig, filename):
        path = output_path(plots/filename)
        fig.savefig(path, dpi=300, facecolor='white')
        plt.close(fig)
        with Image.open(path) as image:
            image.verify()
        if path.stat().st_size <= 1024:
            raise AssertionError(f'Plot is empty or too small: {path}')
        created.append(dict(file=filename, bytes=path.stat().st_size))

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(len(METRICS), len(SCENARIOS),
                             figsize=(23, 18), layout='constrained')
    for column, scenario in enumerate(SCENARIOS):
        for row_index, metric in enumerate(METRICS):
            axis = axes[row_index, column]
            for method in METHODS:
                values = [float(episode_map[method, scenario, seed][metric]) for seed in SEEDS]
                axis.bar(METHODS.index(method), statistics.fmean(values),
                         yerr=statistics.stdev(values), capsize=3,
                         color=COLORS[method], width=.72)
            axis.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS], rotation=20, ha='right')
            axis.grid(axis='y', alpha=.2)
            if row_index == 0:
                axis.set_title(scenario.title())
            if column == 0:
                axis.set_ylabel(METRIC_LABELS[metric])
    fig.suptitle('Held-out comparison: PPO seed 200 vs PPO seed 100 and matched baselines\n'
                 'Mean ± sample standard deviation over seeds 57, 367, 1024')
    save(fig, '01_summary_comparison.png')

    fig, axes = plt.subplots(len(METRICS), len(SCENARIOS),
                             figsize=(23, 18), layout='constrained')
    x = np.arange(len(SEEDS))
    for column, scenario in enumerate(SCENARIOS):
        for row_index, metric in enumerate(METRICS):
            axis = axes[row_index, column]
            width = .19
            for method_index, method in enumerate(METHODS):
                axis.bar(x+(method_index-1.5)*width,
                         [float(episode_map[method, scenario, seed][metric]) for seed in SEEDS],
                         width, color=COLORS[method], label=LABELS[method])
            axis.set_xticks(x, [str(seed) for seed in SEEDS])
            axis.grid(axis='y', alpha=.2)
            if row_index == 0:
                axis.set_title(scenario.title())
            if column == 0:
                axis.set_ylabel(METRIC_LABELS[metric])
            if row_index == 0 and column == 0:
                axis.legend(fontsize=8)
    fig.suptitle('Per-seed episode metrics: 57, 367, 1024')
    save(fig, '02_per_seed_breakdown.png')

    fig, axes = plt.subplots(len(METRICS), len(SCENARIOS),
                             figsize=(24, 19), layout='constrained')
    times = np.arange(5, 3601, 5)
    for column, scenario in enumerate(SCENARIOS):
        for row_index, metric in enumerate(METRICS):
            axis = axes[row_index, column]
            for method in METHODS:
                seed_series = []
                for seed in SEEDS:
                    rows = raw[method, scenario, seed]
                    values = np.asarray([float(row[metric]) for row in rows])
                    if metric == 'arrived_count':
                        values = np.cumsum(values)
                    seed_series.append(values)
                axis.plot(times, np.mean(seed_series, axis=0),
                          color=COLORS[method], label=LABELS[method], lw=1.2)
            axis.set_xlim(0, 3600)
            axis.set_xticks([0, 900, 1800, 2700, 3600])
            axis.grid(alpha=.18)
            if row_index == 0:
                axis.set_title(scenario.title())
            if column == 0:
                axis.set_ylabel(METRIC_LABELS[metric])
            if row_index == len(METRICS)-1:
                axis.set_xlabel('Simulation time (s)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4)
    fig.suptitle('Aligned traffic time series: mean across held-out seeds')
    save(fig, '03_timeseries_all_scenarios.png')
    return created


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=200)
    args = parser.parse_args()
    evaluation_root = ROOT/f'evaluation/seed{args.seed}_eval_57_367_1024'
    results_root = ROOT/f'results/seed{args.seed}_eval_57_367_1024'
    for root, category in ((evaluation_root, 'evaluation'), (results_root, 'results')):
        if artifact_seed(root, category) != args.seed:
            parser.error('Comparison outputs must use the requested run seed')
        output_path(root)
        if root.exists():
            raise FileExistsError(f'Refusing to reuse comparison output: {root}')
    expected_settings = dict(min_green=15, all_red_time=3)
    from DRL.core.scenario_loader import load_settings
    settings = load_settings()
    if any(settings[key] != value for key, value in expected_settings.items()):
        raise ValueError(f'Current SUMO settings are not synchronized: {settings}')

    settings_compatible = source_settings_match()
    existing = {}
    for source_method, expected_method in (
            ('fixed_time', 'fixed_time'), ('rule_based', 'rule_based'),
            ('drl_ppo', 'drl_ppo')):
        try:
            data = validate_method_data(source_method, expected_method)
        except (KeyError, OSError, TypeError, ValueError):
            data = None
        existing[source_method] = data
    if existing['drl_ppo'] is None:
        raise FileNotFoundError(
            'The archived PPO seed100 comparison set is incomplete; refusing to read or rerun seed100 weights')

    evaluation_root.mkdir(parents=True)
    results_root.mkdir(parents=True)
    (results_root/'plots').mkdir()
    runtime = []
    raw = {}
    episode_map = {}
    reused_baselines = []
    runtime_by_method = {
        method: load_existing_runtime(method)
        for method in ('fixed_time', 'rule_based', 'drl_ppo')
    }

    for source_method, output_method in (
            ('fixed_time', 'fixed_time'), ('rule_based', 'rule_based')):
        if not settings_compatible or existing[source_method] is None:
            from DRL.baselines import fixed_episode, rule_episode
            rows, episodes = [], []
            episode_times = {}
            for seed in SEEDS:
                for scenario in SCENARIOS:
                    started = time.perf_counter()
                    result_rows = ((fixed_episode if source_method == 'fixed_time' else rule_episode)
                                   (scenario, seed))
                    episode_times[scenario, seed] = time.perf_counter()-started
                    rows.extend(result_rows)
                    episodes.append(checked_episode(result_rows, source_method, scenario, seed))
            label = 'rerun under synchronized V2 settings'
        else:
            rows, episodes = existing[source_method]
            episode_times = runtime_by_method[source_method]
            label = 'reused from seed100_eval_57_367_1024'
            reused_baselines.append(source_method)
        runtime.extend(write_method_data(evaluation_root, output_method,
                                         rows, episodes, label))
        add_raw_episodes(raw, output_method, rows)
        for row in episodes:
            episode_map[output_method, row['scenario'], int(row['seed'])] = row
        for entry in runtime[-len(episodes):]:
            entry['wall_seconds'] = episode_times.get(
                (entry['scenario'], int(entry['seed'])), entry['wall_seconds'])

    for row in runtime:
        row['source'] = row['source'] or 'reused'

    source_ppo = existing['drl_ppo'][0]
    ppo100_rows = [{**row, 'method': 'drl_ppo_seed100'} for row in source_ppo]
    ppo100_episodes = [{**row, 'method': 'drl_ppo_seed100'} for row in existing['drl_ppo'][1]]
    add_raw_episodes(raw, 'drl_ppo_seed100', ppo100_rows)
    for row in ppo100_episodes:
        episode_map['drl_ppo_seed100', row['scenario'], int(row['seed'])] = row
    runtime.extend(write_method_data(
        evaluation_root, 'drl_ppo_seed100', source_ppo, existing['drl_ppo'][1],
        'reused from seed100_eval_57_367_1024'))
    source_ppo_times = runtime_by_method['drl_ppo']
    for entry in runtime[-len(existing['drl_ppo'][1]):]:
        entry['wall_seconds'] = source_ppo_times.get(
            (entry['scenario'], int(entry['seed'])), entry['wall_seconds'])

    from stable_baselines3 import PPO
    from DRL.evaluate import evaluate_scenario
    model_path = ROOT/f'models/seed{args.seed}/best_model/best_model.zip'
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model = PPO.load(model_path, device='cuda')
    if model.observation_space.shape != (12,):
        raise ValueError('Seed200 best model is incompatible with the V2 observation space')
    ppo200_rows, ppo200_episodes = [], []
    for seed in SEEDS:
        for scenario in SCENARIOS:
            started = time.perf_counter()
            result = evaluate_scenario(model, scenario, seed, method='drl_ppo_seed200')
            elapsed = time.perf_counter()-started
            rows = result['rows']
            checked = checked_episode(rows, 'drl_ppo_seed200', scenario, seed)
            ppo200_rows.extend(rows)
            ppo200_episodes.append(checked)
            runtime.append(dict(method='drl_ppo_seed200', scenario=scenario, seed=seed,
                                wall_seconds=elapsed, source='new seed200 evaluation'))
    write_method_data(evaluation_root, 'drl_ppo_seed200', ppo200_rows,
                      ppo200_episodes, 'new seed200 evaluation')
    add_raw_episodes(raw, 'drl_ppo_seed200', ppo200_rows)
    for row in ppo200_episodes:
        episode_map['drl_ppo_seed200', row['scenario'], int(row['seed'])] = row

    all_episodes = [episode_map[method, scenario, seed]
                    for method in METHODS for scenario in SCENARIOS for seed in SEEDS]
    all_rows = [row for method in METHODS for scenario in SCENARIOS for seed in SEEDS
                for row in raw[method, scenario, seed]]
    write_csv(evaluation_root/'episodes.csv', all_episodes)
    write_csv(evaluation_root/'metrics.csv', all_rows)
    typed_episodes = [{**row, 'seed': int(row['seed']),
                       **{metric: float(row[metric]) for metric in METRICS}}
                      for row in all_episodes]
    summary = aggregate_episodes(typed_episodes)
    summary_map = {(row['method'], row['scenario']): row for row in summary}
    write_csv(results_root/'summary_final.csv', summary)
    improvement = []
    for scenario in SCENARIOS:
        for metric in METRICS:
            target = float(summary_map['drl_ppo_seed200', scenario][metric+'_mean'])
            for baseline_method in ('fixed_time', 'rule_based', 'drl_ppo_seed100'):
                baseline = float(summary_map[baseline_method, scenario][metric+'_mean'])
                better_positive = metric in ('average_speed', 'arrived_count')
                percent = (100*(target-baseline)/baseline if better_positive
                           else 100*(baseline-target)/baseline)
                improvement.append(dict(scenario=scenario, metric=metric,
                                        comparison=f'drl_ppo_seed200_vs_{baseline_method}',
                                        improvement_percent=percent))
    write_csv(results_root/'improvement.csv', improvement)
    write_csv(results_root/'runtime.csv', runtime)
    (results_root/'run_metadata.json').write_text(json.dumps({
        'training_seed': args.seed, 'evaluation_seeds': SEEDS,
        'settings': settings, 'reused_baselines': reused_baselines,
        'baseline_source': str(SOURCE_EVALUATION.relative_to(ROOT)),
        'comparison_methods': METHODS,
        'summary_episode_count': len(all_episodes),
        'model': str(model_path.relative_to(ROOT)),
    }, indent=2)+'\n', encoding='utf-8')
    plots = plot_results(results_root, episode_map, raw)
    for plot in plots:
        if plot['bytes'] <= 1024:
            raise AssertionError(f'Comparison plot is empty: {plot}')
    print(f'Comparison complete: {len(all_episodes)} episodes, {len(plots)} plots', flush=True)
if __name__ == '__main__':
    main()
