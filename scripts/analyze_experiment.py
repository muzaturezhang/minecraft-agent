#!/usr/bin/env python3
"""Aggregate training runs and valid150 evaluations into report-ready tables.

Resumed runs can recompute updates that an earlier attempt already wrote. The
lineage loader treats a non-increasing update as a rollback: every accepted row
at or after that update is superseded and only the recomputed rows are kept.
Superseded rows are reported as extra compute instead of being silently mixed
into the published statistics.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _checkpoint_update(path):
    """Read the parent update from a checkpoint without trusting its directory name."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    manifest = path / 'checkpoint_manifest.json'
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('update'), int):
                return data['update']
        except (OSError, ValueError):
            pass
    state = path / 'training_state.pt'
    if state.is_file():
        try:
            import torch
            data = torch.load(state, map_location='cpu', weights_only=False)
            if isinstance(data, dict) and isinstance(data.get('update'), int):
                return data['update']
        except Exception:  # noqa: BLE001 - fall back to the directory convention
            pass
    match = re.fullmatch(r'checkpoint(?:_pause)?_(\d+)', path.name)
    return int(match.group(1)) if match else None


def _resume_update(directory):
    context_path = directory / 'run_context.json'
    if not context_path.is_file():
        return None, None
    try:
        context = json.loads(context_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, None
    if not isinstance(context, dict):
        return None, None
    resume_from = context.get('resume_from')
    if resume_from is None:
        return None, None
    return resume_from, _checkpoint_update(resume_from)


def load_metrics(run_dirs):
    """Return accepted rows, superseded rows and per-directory attempt info.

    A resumed attempt rewinds the lineage to its verified parent checkpoint,
    even when the attempt wrote no metric rows before it stopped again.
    """
    rows, superseded, attempts = [], [], []
    for directory in run_dirs:
        directory = Path(directory)
        file_rows = read_jsonl(directory / 'metrics.jsonl')
        resume_from, resume_update = _resume_update(directory)
        attempt = {'run_dir': str(directory), 'rows': len(file_rows),
                   'first_update': file_rows[0].get('update') if file_rows else None,
                   'last_update': file_rows[-1].get('update') if file_rows else None,
                   'resume_from': resume_from, 'resume_update': resume_update,
                   'rolled_back_rows': 0, 'rolled_back_seconds': 0.0,
                   'status': 'empty' if not file_rows else 'ok'}
        attempts.append(attempt)
        if resume_from is not None and resume_update is None:
            attempt['status'] = 'resume_checkpoint_unresolved'
            raise ValueError(f'{directory} resumes from an unreadable checkpoint: {resume_from}')
        if resume_update is not None:
            rolled = [r for r in rows if r.get('update', -1) > resume_update]
            if rolled:
                superseded.extend(rolled)
                rows = [r for r in rows if r.get('update', -1) <= resume_update]
                attempt['rolled_back_rows'] = len(rolled)
                attempt['rolled_back_seconds'] = sum(r.get('seconds', 0) or 0 for r in rolled)
        for row in file_rows:
            update = row.get('update')
            if type(update) is not int:
                raise ValueError(f'{directory}/metrics.jsonl row without integer update')
            if rows and update <= rows[-1]['update']:
                kept = [r for r in rows if r['update'] < update]
                superseded.extend(r for r in rows if r['update'] >= update)
                rows = kept
            rows.append(row)
    return rows, superseded, attempts


def training_summary(run_dirs):
    rows, superseded, attempts = load_metrics(run_dirs)
    if not rows:
        return {'status': 'empty', 'run_dirs': [str(d) for d in run_dirs],
                'attempts': attempts, 'superseded_rows': len(superseded)}
    n = len(rows)
    signal = sum(1 for r in rows if r.get('signal_group'))
    k = max(1, n // 10)

    def mean(key, subset=None):
        subset = rows if subset is None else subset
        values = [r[key] for r in subset if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    token_values = [r.get('generated_tokens') for r in rows]
    token_present = [v for v in token_values if isinstance(v, (int, float))]
    token_missing = sum(v is None for v in token_values)
    return {
        'status': 'ok',
        'updates': n,
        'first_update': rows[0]['update'],
        'last_update': rows[-1]['update'],
        'optimizer_steps': signal,
        'mean_success_rate': mean('success_rate'),
        'mean_reward': mean('mean_reward'),
        'final10_success_rate': mean('success_rate', rows[-k:]),
        'first10_success_rate': mean('success_rate', rows[:k]),
        'final10_reward': mean('mean_reward', rows[-k:]),
        'first10_reward': mean('mean_reward', rows[:k]),
        'mean_loss': mean('loss', [r for r in rows if r.get('signal_group')]),
        'mean_grad_norm': mean('gradient_norm', [r for r in rows if r.get('signal_group')]),
        'mean_schema_valid_rate': mean('schema_valid_rate'),
        'mean_execution_valid_rate': mean('execution_valid_rate'),
        'mean_steps': mean('mean_steps'),
        'generated_tokens': sum(token_present) if token_present and not token_missing else None,
        'generated_tokens_missing_rows': token_missing,
        'generated_tokens_status': ('empty' if not n else
                                    'missing' if not token_present else
                                    'partial' if token_missing else 'complete'),
        'total_seconds': sum(r.get('seconds', 0) for r in rows),
        'mean_seconds_per_group': mean('seconds'),
        'peak_cuda_bytes': max((r.get('peak_cuda_bytes', 0) or 0) for r in rows),
        'recovery_groups': sum(1 for r in rows if r.get('recovery_start')),
        'branch_episodes_total': sum(r.get('branch_episodes', 0) or 0 for r in rows),
        'first_quarter_mean_return': mean('mean_regularized_return', rows[:max(1, n//4)]),
        'last_quarter_mean_return': mean('mean_regularized_return', rows[-(max(1, n//4)):]),
        'attempts': attempts,
        'superseded_rows': len(superseded),
        'superseded_seconds': sum(r.get('seconds', 0) or 0 for r in superseded),
        'rows': rows,
    }


def evaluation_summary(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    metrics = data['metrics']
    episodes = data.get('episodes', [])
    token_values = [e.get('generated_tokens') for e in episodes]
    token_present = [v for v in token_values if isinstance(v, (int, float))]
    token_missing = sum(v is None for v in token_values)
    calls = sum(e.get('steps', 0) for e in episodes)
    success = sum(1 for e in episodes if e.get('success'))
    return {'path': str(path), 'metrics': metrics,
            'success_count': success, 'scenario_count': len(episodes),
            'total_generated_tokens': sum(token_present) if token_present and not token_missing else None,
            'generated_tokens_missing_episodes': token_missing,
            'total_tool_calls': calls}


def fmt(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def evaluation_table(rows):
    lines = ['| 指标 | ' + ' | '.join(r['name'] for r in rows) + ' |',
             '|---|' + '---|' * len(rows)]
    fields = [('完成率', lambda m: f"{m['success_rate']*m['scenarios']:.0f}/{m['scenarios']} ({m['success_rate']*100:.1f}%)"),
              ('平均奖励', lambda m: fmt(m['mean_reward'])),
              ('平均工具调用', lambda m: fmt(m['mean_steps'], 2)),
              ('JSON 合法率', lambda m: f"{m['schema_valid_rate']*100:.1f}%"),
              ('执行成功率', lambda m: f"{m['execution_valid_rate']*100:.1f}%")]
    for label, getter in fields:
        lines.append(f'| {label} | ' + ' | '.join(getter(r['metrics']) for r in rows) + ' |')
    for level in ('L0', 'L1', 'L2'):
        def per(m):
            sub = m['by_difficulty'].get(level)
            if not sub:
                return 'n/a'
            return f"{sub['success_rate']*sub['scenarios']:.0f}/{sub['scenarios']}"
        lines.append(f'| {level} 完成 | ' + ' | '.join(per(r['metrics']) for r in rows) + ' |')
    lines.append('| 生成 token | ' + ' | '.join(
        'n/a' if r['total_generated_tokens'] is None else str(r['total_generated_tokens'])
        for r in rows) + ' |')
    lines.append('| 工具调用总数 | ' + ' | '.join(str(r['total_tool_calls']) for r in rows) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', action='append', default=[],
                        help='Training run directory (repeatable, ordered by resume chain)')
    parser.add_argument('--eval', action='append', default=[],
                        help='name=evaluation.json (repeatable)')
    parser.add_argument('--out', help='Write the full JSON result to this path')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow replacing an existing --out file')
    args = parser.parse_args()
    result = {}
    if args.training_run:
        summary = training_summary(args.training_run)
        if summary.get('status') == 'ok':
            summary.pop('rows')
        result['training'] = summary
    if args.eval:
        evaluations = []
        for spec in args.eval:
            name, path = spec.split('=', 1)
            row = evaluation_summary(path)
            row['name'] = name
            evaluations.append(row)
        result['evaluations'] = evaluations
        table = evaluation_table(evaluations)
        result['evaluation_table_markdown'] = table
        print(table)
    print(json.dumps(result.get('training'), ensure_ascii=False, indent=2, default=str))
    if args.out:
        target = Path(args.out)
        if target.exists() and not args.overwrite:
            parser.error(f'refusing to overwrite existing {target}; pass --overwrite explicitly')
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                          encoding='utf-8')
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
