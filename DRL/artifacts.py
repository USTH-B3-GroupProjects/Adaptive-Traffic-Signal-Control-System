"""V2 output boundaries: historical artifacts must never be overwritten."""
from pathlib import Path
import csv
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'results/comparison_result/drl_seed100_v2_report.md'


def output_roots(seed):
    return tuple(ROOT / p for p in (
        f'models/seed{seed}', f'evaluation/seed{seed}',
        f'results/seed{seed}', f'runs/ppo_seed{seed}'))


def artifact_seed(path, category):
    path = Path(path).resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return None
    parts = relative.parts
    if category in ('models', 'evaluation', 'results') and len(parts) >= 2 and parts[0] == category:
        match = re.fullmatch(r'seed(\d+)(?:_eval_[0-9]+(?:_[0-9]+)*)?', parts[1])
        return int(match.group(1)) if match else None
    if category == 'runs' and len(parts) >= 2 and parts[0] == 'runs':
        match = re.fullmatch(r'ppo_seed(\d+)', parts[1])
        return int(match.group(1)) if match else None
    if len(parts) >= 4 and parts[0] == 'results':
        match = re.fullmatch(r'seed(\d+)', parts[1])
        if match and parts[2].startswith('_') and parts[3] == category:
            return int(match.group(1))
    return None


def output_path(path):
    path = Path(path).resolve()
    if path == REPORT:
        return path
    for category in ('models', 'evaluation', 'results', 'runs'):
        seed = artifact_seed(path, category)
        if seed is None or seed in (107, 710):
            continue
        relative = path.relative_to(ROOT)
        root_name = relative.parts[1]
        normal_root_name = f'ppo_seed{seed}' if category == 'runs' else f'seed{seed}'
        if root_name != normal_root_name and seed in (100, 107, 710):
            continue
        root = ROOT / category / root_name
        if path == root or root in path.parents:
            return path
    raise ValueError(f'V2 output must stay in a per-seed artifact directory: {path}')


def empty_directory(path):
    path = output_path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Refusing to reuse non-empty run directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path, rows):
    path = output_path(path)
    rows = list(rows)
    if not rows:
        raise ValueError('Cannot write an empty metric table')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
