"""Isolated, parameterized V2 pipeline for the seed200 experiment."""
import argparse
import csv
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from DRL.artifacts import ROOT, output_path, output_roots
from DRL.metrics import SCENARIOS


def historical_manifest(excluded_roots):
    files = [path for folder in ('models', 'evaluation', 'results', 'runs')
             for path in (ROOT/folder).rglob('*') if path.is_file()
             and not any(path == root or root in path.parents for root in excluded_roots)]
    return {
        path.relative_to(ROOT).as_posix():
        (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(files)
    }


def sumo_pids():
    if os.name != 'nt':
        return set()
    result = subprocess.run(
        ['tasklist', '/FI', 'IMAGENAME eq sumo.exe', '/FO', 'CSV', '/NH'],
        capture_output=True, text=True, check=True)
    return {int(row[1]) for row in csv.reader(result.stdout.splitlines())
            if row and row[0].lower() == 'sumo.exe'}


def run(command, log_path, timings, name):
    started = time.perf_counter()
    logging.info('START %s: %s', name, subprocess.list2cmdline(command))
    process = None
    try:
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write('\nSTAGE ' + name + '\n')
            stream.flush()
            process = subprocess.Popen(
                command, cwd=ROOT,
                env=dict(os.environ, PYTHONUNBUFFERED='1',
                         PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg'),
                stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    logging.info('RUNNING %s (%.0fs); details: %s',
                                 name, time.perf_counter()-started, log_path)
        if code:
            raise RuntimeError(f'{name} failed with exit {code}; see {log_path}')
    finally:
        if process is not None and process.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               capture_output=True)
            else:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        timings[name] = time.perf_counter()-started
    logging.info('DONE %s in %.2fs', name, timings[name])


def verify_dry_run(model_root, evaluation_root, result_root, run_root,
                   seed, evaluation_seeds):
    import numpy as np

    metadata = json.loads((model_root/'training_metadata.json').read_text())
    if metadata['seed'] != seed or metadata['actual_timesteps'] != 5760:
        raise AssertionError('Dry-run training seed or 5760-step budget is incorrect')
    episodes = [json.loads(line) for line in
                (run_root/'training_episodes.jsonl').read_text().splitlines()]
    for start in (0, 4):
        if {row['scenario'] for row in episodes[start:start+4]} != set(SCENARIOS):
            raise AssertionError('Training shuffled-cycle coverage failed')
    if not all(1000 <= row['sumo_seed'] <= 999999 for row in episodes):
        raise AssertionError('Training traffic seeds are outside the training-only range')
    validation = np.load(evaluation_root/'validation/evaluations.npz')
    if validation['timesteps'].tolist() != [5760] or validation['results'].shape != (1, 4):
        raise AssertionError('EvalCallback did not run over all four scenarios')
    if not np.all(validation['ep_lengths'] == 720):
        raise AssertionError('Validation episodes do not have full 720 decisions')
    with (evaluation_root/'validation/episodes.monitor.csv').open(encoding='utf-8') as stream:
        next(stream)
        validation_rows = list(csv.DictReader(stream))
    if len(validation_rows) != 4 or any(row['sumo_seed'] != '999' for row in validation_rows):
        raise AssertionError('Validation did not use only seed999')
    if [row['scenario'] for row in validation_rows] != list(SCENARIOS):
        raise AssertionError('Validation scenario order failed')
    for path in (model_root/'best_model/best_model.zip',
                 model_root/'final_model.zip',
                 result_root/'summary_final.csv',
                 result_root/'plots'/f'seed{seed}_baseline_comparison.png'):
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f'Missing dry-run artifact: {path}')
    with (result_root/'summary_final.csv').open(encoding='utf-8') as stream:
        summary = list(csv.DictReader(stream))
    if len(summary) != 16 or any(row['n_seeds'] != '1' for row in summary):
        raise AssertionError('Dry-run baseline/evaluation aggregation is incomplete')
    return dict(training_seed=seed, actual_timesteps=5760, rollouts=2,
                completed_training_episodes=8, validation_seed=999,
                validation_evaluations=1, validation_episodes=4,
                held_out_seeds=evaluation_seeds, evaluation_scenarios=4,
                summary_rows=len(summary), checkpoint_callback=True,
                eval_callback=True, report_and_plot=True)


def verify_full_run(model_root, evaluation_root, result_root, run_root,
                    secondary_evaluation_root, secondary_result_root, seed,
                    evaluation_seeds):
    required = (
        model_root/'best_model/best_model.zip',
        model_root/'final_model.zip',
        model_root/'training_metadata.json',
        result_root/'summary_final.csv',
        result_root/'plots'/f'seed{seed}_baseline_comparison.png',
        evaluation_root/'best/episodes.csv',
        evaluation_root/'best/metrics.csv',
        evaluation_root/'final/episodes.csv',
        evaluation_root/'final/metrics.csv',
        run_root/'training_episodes.jsonl',
        secondary_evaluation_root/'metrics.csv',
        secondary_evaluation_root/'episodes.csv',
        secondary_result_root/'summary_final.csv',
        secondary_result_root/'improvement.csv',
        secondary_result_root/'plots/01_summary_comparison.png',
        secondary_result_root/'plots/02_per_seed_breakdown.png',
        secondary_result_root/'plots/03_timeseries_all_scenarios.png',
        evaluation_root/'action_audit/action_steps.csv',
        evaluation_root/'action_audit/action_episodes.csv',
        evaluation_root/'action_audit/action_switches.csv',
    )
    missing = [path for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise AssertionError(f'Missing final experiment artifacts: {missing}')
    checkpoints = list((model_root/'checkpoints').glob('*.zip'))
    if not checkpoints:
        raise AssertionError('No PPO training checkpoints were saved')
    if len(list(run_root.rglob('events.out.tfevents.*'))) != 1:
        raise AssertionError('Expected exactly one TensorBoard event file for the PPO run')
    metadata = json.loads((model_root/'training_metadata.json').read_text(encoding='utf-8'))
    requested_timesteps, rollout_steps = 600000, 2880
    expected_timesteps = ((requested_timesteps + rollout_steps - 1) // rollout_steps) * rollout_steps
    if (metadata.get('actual_timesteps') != expected_timesteps
            or metadata.get('validation_seed') != 999):
        raise AssertionError(
            f'Training did not meet the {expected_timesteps:,}-step rollout/seed999 requirement')
    expected_baselines = [
        evaluation_root/'baselines'/method/f'seed{test_seed}'
        /f'metrics_{scenario}_seed{test_seed}.csv'
        for method in ('fixed_time', 'rule_based')
        for test_seed in evaluation_seeds
        for scenario in SCENARIOS
    ]
    for path in expected_baselines:
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f'Missing baseline evaluation: {path}')
    for folder in ('best', 'final'):
        with (evaluation_root/folder/'metrics.csv').open(encoding='utf-8', newline='') as stream:
            if sum(1 for _ in csv.DictReader(stream)) != 4*len(evaluation_seeds)*720:
                raise AssertionError(f'{folder} PPO evaluation is incomplete')
        with (evaluation_root/folder/'episodes.csv').open(encoding='utf-8', newline='') as stream:
            if sum(1 for _ in csv.DictReader(stream)) != 4*len(evaluation_seeds):
                raise AssertionError(f'{folder} PPO episode summary is incomplete')
    with (result_root/'summary_final.csv').open(encoding='utf-8', newline='') as stream:
        if sum(1 for _ in csv.DictReader(stream)) != 16:
            raise AssertionError('Primary summary must contain 16 method/scenario rows')
    detailed = result_root/'plots/detailed_analysis'
    detailed_images = sorted(detailed.glob('*.png'))
    expected_names = {
        '01_learning_curves_reward_and_val.png',
        '02_tensorboard_losses_and_diagnostics.png',
        '03_action_decision_and_override_matrix.png',
        '04_timeseries_3600s_all_scenarios.png',
        f'05_per_seed_breakdown_{"_".join(map(str, evaluation_seeds))}.png',
        '06_ppo_best_vs_final_stability.png',
        '07_v1_to_v2_progression_comparison.png',
    }
    if {path.name for path in detailed_images} != expected_names:
        raise AssertionError('The detailed-analysis directory does not contain exactly seven requested PNGs')
    primary_images = [result_root/'plots'/f'seed{seed}_baseline_comparison.png']+detailed_images
    comparison_images = sorted((secondary_result_root/'plots').glob('*.png'))
    for path in primary_images+comparison_images:
        if not path.is_file() or path.stat().st_size <= 1024:
            raise AssertionError(f'Missing or empty experiment plot: {path}')
    if len(primary_images) != 8 or len(comparison_images) != 3:
        raise AssertionError('Expected eight primary and exactly three secondary comparison plots')
    if (result_root/f'drl_seed{seed}_v2_report.md').exists():
        raise AssertionError('Long-form Markdown report should have been skipped')
    audit = json.loads((evaluation_root/'action_audit/reproducibility_check.json').read_text())
    expected_audit_episodes = len(evaluation_seeds)*len(SCENARIOS)
    if (audit.get('status') != 'passed'
            or audit.get('completed_episodes') != expected_audit_episodes):
        raise AssertionError('Action audit did not verify all held-out episodes')
    audit_seeds = {int(row['seed']) for row in audit.get('comparisons', [])}
    if audit_seeds != set(evaluation_seeds):
        raise AssertionError('Action audit held-out seed set differs from requested seeds')
    secondary = json.loads((secondary_result_root/'run_metadata.json').read_text())
    if (secondary.get('evaluation_seeds') != [57, 367, 1024]
            or secondary.get('settings', {}).get('min_green') != 15
            or secondary.get('settings', {}).get('all_red_time') != 3):
        raise AssertionError('Secondary comparison did not cover all requested seeds')
    with (secondary_evaluation_root/'episodes.csv').open(encoding='utf-8', newline='') as stream:
        if sum(1 for _ in csv.DictReader(stream)) != 4*4*3:
            raise AssertionError('Secondary comparison must contain 48 method/scenario/seed episodes')
    with (secondary_evaluation_root/'metrics.csv').open(encoding='utf-8', newline='') as stream:
        if sum(1 for _ in csv.DictReader(stream)) != 4*4*3*720:
            raise AssertionError('Secondary comparison per-step CSV is incomplete')
    with (secondary_result_root/'summary_final.csv').open(encoding='utf-8', newline='') as stream:
        if sum(1 for _ in csv.DictReader(stream)) != 4*4:
            raise AssertionError('Secondary summary must contain 16 method/scenario rows')
    return dict(primary_pngs=8, secondary_pngs=len(comparison_images),
                action_audit_episodes=audit['completed_episodes'],
                secondary_evaluation_seeds=secondary['evaluation_seeds'])


def main():
    parser = argparse.ArgumentParser(
        description='Run isolated V2 baselines, CUDA PPO training, and held-out evaluation.')
    parser.add_argument('--seed', type=int, default=200, help='PPO training seed')
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[201, 202, 203],
                        help='Held-out SUMO test seeds')
    parser.add_argument('--dry-run', action='store_true',
                        help='Run one held-out seed and 5760 PPO steps in temporary outputs')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if (not args.eval_seeds or len(set(args.eval_seeds)) != len(args.eval_seeds)
            or any(seed < 0 or seed == args.seed for seed in args.eval_seeds)):
        parser.error('--eval-seeds must be nonnegative, unique, and differ from --seed')

    from DRL.train_multiscenario import require_cuda
    gpu = require_cuda()
    seeds = args.eval_seeds[:1] if args.dry_run else args.eval_seeds
    roots = output_roots(args.seed)
    model_root, evaluation_root, results_base, run_root = roots
    secondary_tag = f'seed{args.seed}_eval_57_367_1024'
    secondary_evaluation_root = ROOT/'evaluation'/secondary_tag
    secondary_result_root = ROOT/'results'/secondary_tag
    managed_roots = roots+(secondary_evaluation_root, secondary_result_root)
    for directory in (model_root, evaluation_root, run_root):
        output_path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'Refusing to reuse existing seed{args.seed} run: {directory}')
    if not args.dry_run:
        for directory in (secondary_evaluation_root, secondary_result_root):
            output_path(directory)
            if directory.exists():
                raise FileExistsError(f'Refusing to reuse existing comparison output: {directory}')

    preflight_path = results_base/'preflight_check.json'
    if results_base.exists():
        existing = set(results_base.iterdir())
        if args.dry_run and existing:
            raise FileExistsError(f'Refusing to overwrite existing seed{args.seed} preflight/results')
        if not args.dry_run and existing - {preflight_path}:
            raise FileExistsError(f'Refusing to reuse existing seed{args.seed} results: {results_base}')
    else:
        results_base.mkdir(parents=True)

    old_state = historical_manifest(managed_roots)
    before_pids = sumo_pids()
    temporary = None
    if args.dry_run:
        temporary = Path(tempfile.mkdtemp(prefix='_dry_run_', dir=results_base)).resolve()
        model_root, evaluation_root, result_root, run_root = (
            temporary/path for path in ('models', 'evaluation', 'results', 'runs'))
        report_path = result_root/f'drl_seed{args.seed}_v2_report.md'
        timesteps, callback_freq = 5760, 2880
    else:
        result_root = results_base
        report_path = result_root/f'drl_seed{args.seed}_v2_report.md'
        timesteps, callback_freq = 600000, 28800

    for directory in (model_root, evaluation_root, run_root):
        output_path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f'Refusing to reuse existing seed{args.seed} run: {directory}')
    result_root.mkdir(parents=True, exist_ok=True)
    if report_path.exists() or (result_root/'pipeline.log').exists():
        raise FileExistsError('Existing report/log: refusing to overwrite artifacts')

    handler = logging.FileHandler(result_root/'pipeline.log', mode='x', encoding='utf-8')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[handler, logging.StreamHandler(sys.stdout)], force=True)
    sublog = result_root/'subprocess.log'
    with sublog.open('x', encoding='utf-8'):
        pass
    versions = {package: importlib.metadata.version(package) for package in
                ('torch', 'stable-baselines3', 'gymnasium', 'numpy',
                 'PyYAML', 'tensorboard', 'matplotlib')}
    from DRL.core.scenario_loader import load_settings
    run_config = dict(version='V2', seed=args.seed, timesteps=timesteps,
                      requested_eval_seeds=args.eval_seeds, evaluation_seeds=seeds,
                      validation_seed=999, settings=load_settings(),
                      versions=versions, gpu=gpu)
    (result_root/'run_config.json').write_text(
        json.dumps(run_config, indent=2), encoding='utf-8')
    started, timings, success = time.perf_counter(), {}, False
    executable = [sys.executable, '-u', '-B']
    try:
        for method, script in (('fixed_time', 'FixedTime/run_fixed_time.py'),
                               ('rule_based', 'RuleBased/run_rule_based.py')):
            for test_seed in seeds:
                for scenario in SCENARIOS:
                    run(executable+[str(ROOT/script), '--scenario', scenario,
                        '--seed', str(test_seed), '--output-dir',
                        str(evaluation_root/'baselines'/method/f'seed{test_seed}')],
                        sublog, timings, f'{method}_{scenario}_seed{test_seed}')

        run(executable+['-m', 'DRL.train_multiscenario',
            '--seed', str(args.seed), '--eval-seeds', *map(str, seeds),
            '--timesteps', str(timesteps), '--device', 'cuda',
            '--model-root', str(model_root), '--log-dir', str(run_root),
            '--validation-dir', str(evaluation_root/'validation'),
            '--eval-freq', str(timesteps if args.dry_run else callback_freq),
            '--checkpoint-freq', str(callback_freq)],
            sublog, timings, 'drl_training')

        for folder, method, model in (
                ('best', 'drl_ppo', model_root/'best_model/best_model.zip'),
                ('final', 'drl_ppo_final', model_root/'final_model.zip')):
            run(executable+['-m', 'DRL.evaluate', '--model', str(model),
                '--output-dir', str(evaluation_root/folder), '--method', method,
                '--seeds', *map(str, seeds)], sublog, timings, f'drl_evaluation_{folder}')

        timings['pipeline_through_evaluation'] = time.perf_counter()-started
        (result_root/'pipeline_timings.json').write_text(
            json.dumps(timings, indent=2), encoding='utf-8')
        command = executable+[str(ROOT/'generate_final_report.py'),
            '--evaluation-root', str(evaluation_root), '--result-dir', str(result_root),
            '--model-root', str(model_root), '--output', str(report_path),
            '--seeds', *map(str, seeds), '--skip-report']
        run(command+(['--dry-run'] if args.dry_run else []),
            sublog, timings, 'report_generation')
        if args.dry_run:
            checks = verify_dry_run(model_root, evaluation_root, result_root,
                                    run_root, args.seed, seeds)
        else:
            run(executable+[str(ROOT/'scripts/seed200_eval57_comparison.py'),
                '--seed', str(args.seed)], sublog, timings, 'secondary_seed_comparison')
            run(executable+[str(ROOT/'scripts/audit_seed100_actions.py'),
                '--seed', str(args.seed), '--eval-seeds', *map(str, seeds),
                '--skip-summary'], sublog, timings, 'action_audit')
            run(executable+[str(ROOT/'scripts/seed200_analysis.py'),
                '--seed', str(args.seed), '--eval-seeds', *map(str, seeds)],
                sublog, timings, 'detailed_analysis_plots')
            checks = verify_full_run(model_root, evaluation_root, result_root, run_root,
                                     secondary_evaluation_root, secondary_result_root,
                                     args.seed, seeds)
        if historical_manifest(managed_roots) != old_state:
            raise AssertionError('Existing artifacts outside seed-specific outputs changed')
        if sumo_pids() - before_pids:
            raise RuntimeError('Unexpected SUMO process remains; inspect owned processes')
        timings['total_pipeline'] = time.perf_counter()-started
        (result_root/'pipeline_timings.json').write_text(
            json.dumps(timings, indent=2), encoding='utf-8')
        if args.dry_run:
            checks.update(gpu=gpu, versions=versions, timings=timings,
                          preserved_existing_files=len(old_state),
                          owned_sumo_processes_remaining=0, status='passed')
            with preflight_path.open('x', encoding='utf-8') as stream:
                json.dump(checks, stream, indent=2)
        success = True
        logging.info('PIPELINE COMPLETED: %s (%.2fs)',
                     'DRY-RUN' if args.dry_run else f'seed{args.seed}',
                     timings['total_pipeline'])
    except BaseException:
        logging.exception('Pipeline failed; completed artifacts retained for diagnosis')
        raise
    finally:
        logging.shutdown()
        if success and temporary:
            target = temporary.resolve()
            if target.parent != results_base.resolve() or not target.name.startswith('_dry_run_'):
                raise RuntimeError(f'Unsafe dry-run cleanup target: {target}')
            shutil.rmtree(target)
            print(f'Preflight passed; temporary dry-run artifacts removed: {target}', flush=True)


if __name__ == '__main__':
    main()
