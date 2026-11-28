"""Generate seven CSV-backed analysis figures without writing Markdown reports."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from DRL.artifacts import ROOT, output_path
from DRL.metrics import SCENARIOS, METRICS

FIGURE_PREFIXES = (
    '01_learning_curves_reward_and_val.png',
    '02_tensorboard_losses_and_diagnostics.png',
    '03_action_decision_and_override_matrix.png',
    '04_timeseries_3600s_all_scenarios.png',
    '06_ppo_best_vs_final_stability.png',
    '07_v1_to_v2_progression_comparison.png',
)
METHODS = ('fixed_time', 'rule_based', 'drl_ppo', 'drl_ppo_final')
LABELS = {
    'fixed_time': 'Fixed-Time',
    'rule_based': 'Rule-Based',
    'drl_ppo': 'PPO best',
    'drl_ppo_final': 'PPO final',
}
COLORS = {
    'fixed_time': '#737b85',
    'rule_based': '#e58d2c',
    'drl_ppo': '#157f99',
    'drl_ppo_final': '#9562a6',
}
METRIC_LABELS = {
    'queue_length': 'Queue (vehicles)',
    'waiting_time': 'Waiting (s)',
    'average_speed': 'Speed (m/s)',
    'arrived_count': 'Cumulative arrivals',
    'vehicles_in_network': 'Network vehicles',
}
OUTCOMES = ('KEEP', 'SWITCH', 'blocked_min_green', 'forced_max_green', 'transition_noop')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def episode_values(rows, scenario, seed):
    if len(rows) != 720:
        raise ValueError(f'Expected 720 post-step samples: {scenario}/seed{seed}')
    for index, row in enumerate(rows):
        if (row['scenario'] != scenario or int(row['seed']) != seed
                or abs(float(row['simulation_time'])-5*(index+1)) > 1e-8):
            raise ValueError(f'Invalid episode identity/timestamp: {scenario}/seed{seed}/{index}')
    return {
        metric: (sum(float(row[metric]) for row in rows) if metric == 'arrived_count'
                 else statistics.fmean(float(row[metric]) for row in rows))
        for metric in METRICS
    }


def load_evaluations(evaluation_root, seeds):
    raw, episodes = {}, {}
    for method in ('fixed_time', 'rule_based'):
        for seed in seeds:
            for scenario in SCENARIOS:
                path = (evaluation_root/'baselines'/method/f'seed{seed}'
                        /f'metrics_{scenario}_seed{seed}.csv')
                rows = read_csv(path)
                raw[method, scenario, seed] = rows
                episodes[method, scenario, seed] = episode_values(rows, scenario, seed)
    for folder, method in (('best', 'drl_ppo'), ('final', 'drl_ppo_final')):
        grouped = {}
        for row in read_csv(evaluation_root/folder/'metrics.csv'):
            grouped.setdefault((row['scenario'], int(row['seed'])), []).append(row)
        expected = {(scenario, seed) for scenario in SCENARIOS for seed in seeds}
        if set(grouped) != expected:
            raise ValueError(f'Unexpected {folder} evaluation coverage')
        for scenario, seed in expected:
            rows = grouped[scenario, seed]
            raw[method, scenario, seed] = rows
            episodes[method, scenario, seed] = episode_values(rows, scenario, seed)
    return raw, episodes


def load_scalars(run_root):
    event_files = list(run_root.rglob('events.out.tfevents.*'))
    if len(event_files) != 1:
        raise ValueError(f'Expected one TensorBoard event file under {run_root}, found {len(event_files)}')
    accumulator = EventAccumulator(str(event_files[0]), size_guidance={'scalars': 0})
    accumulator.Reload()
    tags = ('rollout/ep_rew_mean', 'train/explained_variance', 'train/value_loss',
            'train/policy_gradient_loss', 'train/loss', 'train/entropy_loss',
            'train/approx_kl', 'train/clip_fraction', 'train/learning_rate', 'time/fps')
    scalars = {tag: accumulator.Scalars(tag) for tag in tags}
    if any(not values for values in scalars.values()):
        raise ValueError('TensorBoard is missing one or more required PPO scalar series')
    if any(not math.isfinite(event.value) for values in scalars.values() for event in values):
        raise ValueError('TensorBoard contains non-finite scalar observations')
    return scalars


def save_figure(fig, output_dir, filename, records):
    path = output_path(output_dir/filename)
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)
    with Image.open(path) as image:
        if image.format != 'PNG' or image.width == 0 or image.height == 0:
            raise AssertionError(f'Invalid PNG output: {path}')
        image.verify()
    size = path.stat().st_size
    if size <= 1024:
        raise AssertionError(f'PNG is empty or smaller than 1 KB: {path}')
    records.append(dict(file=filename, bytes=size))


def plot_learning(scalars, validation_path, metadata, output_dir, records):
    with np.load(validation_path) as data:
        steps = data['timesteps'].copy()
        rewards = data['results'].copy()
        lengths = data['ep_lengths'].copy()
    if rewards.ndim != 2 or rewards.shape[1] != len(SCENARIOS) or not np.all(lengths == 720):
        raise ValueError('Validation NPZ must contain complete four-scenario episodes')
    means = rewards.mean(axis=1)
    best_index = int(np.argmax(means))
    best_step = int(steps[best_index])
    max_steps = int(metadata['actual_timesteps'])

    def format_axis(axis):
        axis.set_xlim(0, max_steps)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/1000:g}k'))
        axis.set_xlabel('Training decision steps')
        axis.grid(alpha=.2)

    train = scalars['rollout/ep_rew_mean']
    train_x = [event.step for event in train]
    train_y = [event.value for event in train]
    smoothed = [train_y[0]]
    for value in train_y[1:]:
        smoothed.append(.1*value+.9*smoothed[-1])
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), layout='constrained')
    axes[0].plot(train_x, train_y, alpha=.28, color=COLORS['drl_ppo'],
                 label='Raw rollout episode reward mean')
    axes[0].plot(train_x, smoothed, color=COLORS['drl_ppo'], lw=2,
                 label='Display EMA (alpha=0.10)')
    axes[0].set_title('A. PPO training return')
    axes[0].set_ylabel('Episode reward')
    axes[0].legend()
    axes[1].plot(steps, means, 'o-', color=COLORS['drl_ppo'],
                 label='Four-scenario validation, seed 999')
    axes[1].scatter([best_step], [means[best_index]], marker='*', s=200,
                    color='#d64d45', zorder=5)
    axes[1].annotate(f'Best: {best_step:,} steps\nMean reward: {means[best_index]:.4f}',
                     (best_step, means[best_index]), xytext=(18, -55),
                     textcoords='offset points', arrowprops={'arrowstyle': '->'})
    axes[1].set_title('B. Independent validation selection')
    axes[1].set_ylabel('Mean episode reward')
    axes[1].legend()
    for axis in axes:
        format_axis(axis)
    fig.suptitle(f'V2 seed {metadata["seed"]}: training and validation')
    save_figure(fig, output_dir, FIGURE_PREFIXES[0], records)


def plot_diagnostics(scalars, metadata, output_dir, records):
    tags = ('train/explained_variance', 'train/value_loss', 'train/policy_gradient_loss',
            'train/loss', 'train/entropy_loss', 'train/approx_kl',
            'train/clip_fraction', 'train/learning_rate', 'time/fps')
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), layout='constrained')
    for axis, tag in zip(axes.flat, tags):
        values = scalars[tag]
        axis.plot([event.step for event in values], [event.value for event in values],
                  color=COLORS['drl_ppo'], lw=1)
        axis.set_xlim(0, int(metadata['actual_timesteps']))
        axis.set_title(tag)
        axis.set_xlabel('Training decision steps')
        axis.grid(alpha=.2)
        if tag in ('train/value_loss', 'train/loss'):
            if any(event.value <= 0 for event in values):
                raise ValueError(f'Cannot log-scale nonpositive loss values: {tag}')
            axis.set_yscale('log')
        if tag == 'train/approx_kl':
            axis.axhline(.02, color='#d64d45', linestyle='--', label='target_kl = 0.02')
            axis.legend()
    fig.suptitle(f'PPO seed {metadata["seed"]}: TensorBoard diagnostics')
    save_figure(fig, output_dir, FIGURE_PREFIXES[1], records)


def load_audit(audit_root, seeds):
    proof = json.loads((audit_root/'reproducibility_check.json').read_text(encoding='utf-8'))
    expected_episodes = len(seeds)*len(SCENARIOS)
    if proof.get('status') != 'passed' or proof.get('completed_episodes') != expected_episodes:
        raise ValueError('Action audit proof is missing or incomplete')
    rows = read_csv(audit_root/'action_steps.csv')
    green_rows = read_csv(audit_root/'action_switches.csv')
    if len(rows) != expected_episodes*720:
        raise ValueError('Action audit must contain all 720 decisions per episode')
    if {int(row['seed']) for row in rows} != set(seeds):
        raise ValueError('Action audit held-out seed set differs from requested seeds')
    return rows, green_rows


def plot_action_matrix(rows, green_rows, output_dir, records):
    matrix = np.zeros((2, len(OUTCOMES)), dtype=np.int64)
    for row in rows:
        action = int(row['requested_action'])
        outcome = row['outcome']
        if action not in (0, 1) or outcome not in OUTCOMES:
            raise ValueError('Unexpected action audit category')
        matrix[action, OUTCOMES.index(outcome)] += 1
    row_totals = matrix.sum(axis=1, keepdims=True)
    if not np.all(row_totals > 0) or not green_rows:
        raise ValueError('Action audit does not provide both actions and completed greens')
    percentages = 100*matrix/row_totals
    fig, axes = plt.subplots(1, 3, figsize=(24, 7), layout='constrained',
                             gridspec_kw={'width_ratios': [1.5, 1, 1]})
    image = axes[0].imshow(percentages, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    axes[0].set_xticks(range(len(OUTCOMES)),
                       ['KEEP', 'SWITCH', 'Blocked min\n15 s', 'Forced max\n75 s', 'Transition\nNOOP'])
    axes[0].set_yticks([0, 1], [f'KEEP = 0\nn={row_totals[0, 0]:,}',
                                f'SWITCH = 1\nn={row_totals[1, 0]:,}'])
    axes[0].set_title('A. Requested action and interval outcome')
    for row in range(2):
        for column in range(len(OUTCOMES)):
            axes[0].text(column, row,
                         f'{matrix[row, column]:,}\n{percentages[row, column]:.1f}%',
                         ha='center', va='center',
                         color='white' if percentages[row, column] > 55 else '#18212b')
    fig.colorbar(image, ax=axes[0], fraction=.04, label='Within-requested-action row (%)')

    scenario_counts = []
    for scenario in SCENARIOS:
        cohort = [row for row in rows if row['scenario'] == scenario]
        counts = {action: sum(row['executed_action'] == action for row in cohort)
                  for action in ('KEEP', 'SWITCH', 'NOOP')}
        denominator = counts['KEEP']+counts['SWITCH']
        if denominator == 0:
            raise ValueError(f'No executed KEEP/SWITCH actions for {scenario}')
        scenario_counts.append((counts, denominator))
    x = np.arange(len(SCENARIOS))
    keep_pct = [100*c['KEEP']/denom for c, denom in scenario_counts]
    switch_pct = [100*c['SWITCH']/denom for c, denom in scenario_counts]
    axes[1].bar(x, keep_pct, color=COLORS['drl_ppo'], label='Executed KEEP')
    axes[1].bar(x, switch_pct, bottom=keep_pct, color='#d66d52', label='Executed SWITCH')
    axes[1].set_xticks(x, [f'{s.title()}\nNOOP={c["NOOP"]}' for s, (c, _) in zip(SCENARIOS, scenario_counts)])
    axes[1].set_ylim(0, 110)
    axes[1].set_title('B. Realized actions (NOOP excluded)')
    axes[1].legend(fontsize=8)
    samples = [[float(row['green_elapsed']) for row in green_rows
                if row['scenario'] == scenario] for scenario in SCENARIOS]
    axes[2].boxplot(samples, tick_labels=[s.title() for s in SCENARIOS], patch_artist=True)
    axes[2].axhline(15, color='#d66d52', linestyle='--', label='min_green = 15 s')
    axes[2].axhline(75, color='#5f7182', linestyle='--', label='max_green = 75 s')
    axes[2].set_ylim(8, 90)
    axes[2].set_title('C. Completed green durations')
    axes[2].set_ylabel('Green duration at departure (s)')
    axes[2].legend(fontsize=8)
    fig.suptitle('Measured action audit: deterministic best-policy replay')
    save_figure(fig, output_dir, FIGURE_PREFIXES[2], records)


def plot_timeseries(raw, seeds, output_dir, records):
    fig, axes = plt.subplots(len(METRICS), len(SCENARIOS),
                             figsize=(24, 19), layout='constrained')
    times = np.arange(5, 3601, 5)
    for column, scenario in enumerate(SCENARIOS):
        for row_index, metric in enumerate(METRICS):
            axis = axes[row_index, column]
            for method in METHODS:
                by_seed = []
                for seed in seeds:
                    values = np.asarray([float(row[metric])
                                         for row in raw[method, scenario, seed]])
                    if metric == 'arrived_count':
                        values = np.cumsum(values)
                    by_seed.append(values)
                axis.plot(times, np.mean(by_seed, axis=0), color=COLORS[method],
                          label=LABELS[method], lw=1.2)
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
    fig.suptitle(f'Post-step trajectories: mean across seeds {", ".join(map(str, seeds))}')
    save_figure(fig, output_dir, FIGURE_PREFIXES[3], records)


def plot_per_seed(episodes, seeds, output_dir, records):
    fig, axes = plt.subplots(len(METRICS), len(SCENARIOS),
                             figsize=(24, 19), layout='constrained')
    x = np.arange(len(seeds))
    width = .19
    for column, scenario in enumerate(SCENARIOS):
        for row_index, metric in enumerate(METRICS):
            axis = axes[row_index, column]
            for method_index, method in enumerate(METHODS):
                axis.bar(x+(method_index-1.5)*width,
                         [episodes[method, scenario, seed][metric] for seed in seeds],
                         width, color=COLORS[method], label=LABELS[method])
            axis.set_xticks(x, [str(seed) for seed in seeds])
            axis.grid(axis='y', alpha=.18)
            if row_index == 0:
                axis.set_title(scenario.title())
            if column == 0:
                axis.set_ylabel(METRIC_LABELS[metric])
            if row_index == 0 and column == 0:
                axis.legend(fontsize=8)
    fig.suptitle(f'Per-seed episode breakdown: {", ".join(map(str, seeds))}')
    filename = f'05_per_seed_breakdown_{"_".join(map(str, seeds))}.png'
    save_figure(fig, output_dir, filename, records)


def plot_stability(episodes, output_dir, records):
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(17, 19), layout='constrained')
    x = np.arange(len(SCENARIOS))
    for row_index, metric in enumerate(METRICS):
        means, deviations, cvs = {}, {}, {}
        for method in ('drl_ppo', 'drl_ppo_final'):
            means[method], deviations[method], cvs[method] = [], [], []
            for scenario in SCENARIOS:
                values = [episodes[method, scenario, seed][metric]
                          for seed in sorted({seed for _, sc, seed in episodes if sc == scenario})]
                mean = statistics.fmean(values)
                deviation = statistics.stdev(values)
                means[method].append(mean)
                deviations[method].append(deviation)
                cvs[method].append(100*deviation/abs(mean) if mean else 0)
        width = .34
        for method_index, method in enumerate(('drl_ppo', 'drl_ppo_final')):
            offset = (method_index-.5)*width
            axes[row_index, 0].bar(x+offset, means[method], width,
                                   yerr=deviations[method], capsize=3,
                                   color=COLORS[method], label=LABELS[method])
            axes[row_index, 1].bar(x+offset, cvs[method], width,
                                   color=COLORS[method], label=LABELS[method])
        axes[row_index, 0].set_ylabel(METRIC_LABELS[metric])
        axes[row_index, 1].set_ylabel('CV (%)')
        for axis in axes[row_index]:
            axis.set_xticks(x, [scenario.title() for scenario in SCENARIOS])
            axis.grid(axis='y', alpha=.18)
    axes[0, 0].set_title('Best vs final: mean ± sample Std (ddof=1)')
    axes[0, 1].set_title('Across-seed coefficient of variation')
    axes[0, 0].legend()
    fig.suptitle('PPO best/final stability on held-out seeds')
    save_figure(fig, output_dir, FIGURE_PREFIXES[4], records)


def summary_waiting(seed, seed200_summary=None):
    path = (Path(seed200_summary) if seed == 200 and seed200_summary else
            ROOT/f'results/seed{seed}/summary_final.csv')
    if not path.is_file():
        raise FileNotFoundError(f'Missing historical summary: {path}')
    rows = read_csv(path)
    result = {}
    for row in rows:
        if row.get('method') != 'drl_ppo':
            continue
        key = 'waiting_time_mean' if 'waiting_time_mean' in row else 'waiting_time'
        result[row['scenario']] = float(row[key])
    if set(result) != set(SCENARIOS):
        raise ValueError(f'Incomplete waiting-time summary for seed{seed}')
    return result


def plot_progression(output_dir, records, seed200_summary=None):
    values = {
        107: summary_waiting(107),
        710: summary_waiting(710),
        100: summary_waiting(100),
        200: summary_waiting(200, seed200_summary),
    }
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), layout='constrained')
    labels = ('V1 seed107', 'V1 seed710', 'V2 seed100', 'V2 seed200')
    colors = ('#b3b8bd', '#9562a6', '#e58d2c', '#157f99')
    for axis, scenario in zip(axes.flat, SCENARIOS):
        heights = [values[seed][scenario] for seed in (107, 710, 100, 200)]
        axis.bar(range(4), heights, color=colors, width=.62)
        axis.set_xticks(range(4), labels, rotation=15, ha='right')
        axis.set_ylabel('Mean waiting (s)')
        axis.set_title(scenario.title())
        axis.grid(axis='y', alpha=.18)
        for index, height in enumerate(heights):
            axis.text(index, height, f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    fig.suptitle('Historical PPO progression: V1 → seed100 → seed200')
    save_figure(fig, output_dir, FIGURE_PREFIXES[5], records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[201, 202, 203])
    parser.add_argument('--evaluation-root', type=Path)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--model-root', type=Path)
    parser.add_argument('--result-root', type=Path)
    parser.add_argument('--audit-root', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--progression-seed200-summary', type=Path,
                        help='Read-only override for smoke-testing historical progression plots')
    args = parser.parse_args()
    if (args.seed < 0 or not args.eval_seeds
            or len(set(args.eval_seeds)) != len(args.eval_seeds)):
        parser.error('Seed must be nonnegative and evaluation seeds must be unique')
    evaluation_root = args.evaluation_root or ROOT/f'evaluation/seed{args.seed}'
    run_root = args.run_root or ROOT/f'runs/ppo_seed{args.seed}'
    model_root = args.model_root or ROOT/f'models/seed{args.seed}'
    result_root = args.result_root or ROOT/f'results/seed{args.seed}'
    audit_root = args.audit_root or evaluation_root/'action_audit'
    output_dir = args.output_dir or result_root/'plots/detailed_analysis'
    output_path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite detailed figures: {output_dir}')
    raw, episodes = load_evaluations(evaluation_root, args.eval_seeds)
    scalars = load_scalars(run_root)
    audit_rows, green_rows = load_audit(audit_root, args.eval_seeds)
    metadata_path = model_root/'training_metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('seed') != args.seed:
        raise ValueError('Training metadata seed does not match the selected run')
    output_dir.mkdir(parents=True)
    records = []
    plot_learning(scalars, evaluation_root/'validation/evaluations.npz',
                  metadata, output_dir, records)
    plot_diagnostics(scalars, metadata, output_dir, records)
    plot_action_matrix(audit_rows, green_rows, output_dir, records)
    plot_timeseries(raw, args.eval_seeds, output_dir, records)
    plot_per_seed(episodes, args.eval_seeds, output_dir, records)
    plot_stability(episodes, output_dir, records)
    plot_progression(output_dir, records, args.progression_seed200_summary)
    expected_figures = set(FIGURE_PREFIXES)
    expected_figures.add(
        f'05_per_seed_breakdown_{"_".join(map(str, args.eval_seeds))}.png')
    if {record['file'] for record in records} != expected_figures or len(records) != 7:
        raise AssertionError('The detailed analysis figure set is incomplete')
    descriptions = {
        FIGURE_PREFIXES[0]: 'Training reward (raw and display EMA alpha=0.10) and four-scenario seed999 validation reward; marks the best validation step.',
        FIGURE_PREFIXES[1]: 'Nine TensorBoard scalar series; value loss and total loss use logarithmic Y axes.',
        FIGURE_PREFIXES[2]: 'Measured action audit: requested actions versus outcomes, executed KEEP/SWITCH percentages excluding NOOP, and completed green durations.',
        FIGURE_PREFIXES[3]: 'Aligned 5-second trajectories averaged across evaluation seeds for all four methods and scenarios; arrivals are cumulative.',
        f'05_per_seed_breakdown_{"_".join(map(str, args.eval_seeds))}.png': 'Individual evaluation-seed episode metrics for all four methods and scenarios.',
        FIGURE_PREFIXES[4]: 'Best versus final PPO: mean, sample standard deviation (ddof=1), and coefficient of variation across evaluation seeds.',
        FIGURE_PREFIXES[5]: 'Historical mean waiting for PPO seed107, seed710, seed100, and seed200; descriptive only because historical protocols differ.',
    }
    readme = [
        f'# Seed {args.seed} detailed analysis figures', '',
        f'Evaluation seeds: {", ".join(map(str, args.eval_seeds))}. Validation seed: 999.', '',
        'All seven PNGs are saved at 300 DPI. Sizes below are measured after PNG verification.', '',
        '| Figure | Description | Size (bytes) |',
        '| --- | --- | ---: |',
    ]
    for record in records:
        name = record['file']
        readme.append(f'| [{name}]({name}) | {descriptions[name]} | {record["bytes"]} |')
    readme += ['', 'See quality_checks.json for PNG checks and the action_audit directory under the evaluation root for replay evidence.']
    with output_path(output_dir/'README.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(readme)+'\n')
    quality = dict(status='passed', training_seed=args.seed, eval_seeds=args.eval_seeds,
                   files=records, count=7, min_bytes=min(row['bytes'] for row in records))
    (output_dir/'quality_checks.json').write_text(
        json.dumps(quality, indent=2)+'\n', encoding='utf-8')
    print(f'Created and verified seven detailed plots in {output_dir}', flush=True)


if __name__ == '__main__':
    main()
