#!/usr/bin/env python3
"""Aggregate training runs and valid150 evaluations into report-ready tables."""
from __future__ import annotations

import argparse
import json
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


def training_summary(run_dirs):
    """Merge metrics.jsonl across resumed run dirs without double counting paused replays."""
    rows, seen = [], set()
    for directory in run_dirs:
        for row in read_jsonl(Path(directory) / 'metrics.jsonl'):
            key = row['update']
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    rows.sort(key=lambda r: r['update'])
    if not rows:
        return None
    n = len(rows)
    signal = sum(1 for r in rows if r.get('signal_group'))
    returns = [r['mean_regularized_return'] for r in rows]
    k = max(1, n // 10)

    def mean(key, subset=None):
        subset = subset or rows
        values = [r[key] for r in subset if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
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
        'generated_tokens': sum(r.get('generated_tokens', 0) for r in rows),
        'total_seconds': sum(r.get('seconds', 0) for r in rows),
        'mean_seconds_per_group': mean('seconds'),
        'peak_cuda_bytes': max(r.get('peak_cuda_bytes', 0) for r in rows),
        'recovery_groups': sum(1 for r in rows if r.get('recovery_start')),
        'branch_episodes_total': sum(r.get('branch_episodes', 0) for r in rows),
        'first_quarter_mean_return': mean('mean_regularized_return', rows[:max(1, n//4)]),
        'last_quarter_mean_return': mean('mean_regularized_return', rows[-(max(1, n//4)):]),
        'rows': rows,
    }


def evaluation_summary(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    metrics = data['metrics']
    episodes = data.get('episodes', [])
    tokens = sum(e.get('generated_tokens', 0) for e in episodes)
    calls = sum(e.get('steps', 0) for e in episodes)
    return {'path': str(path), 'metrics': metrics,
            'total_generated_tokens': tokens, 'total_tool_calls': calls}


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
    lines.append('| 生成 token | ' + ' | '.join(str(r['total_generated_tokens']) for r in rows) + ' |')
    lines.append('| 工具调用总数 | ' + ' | '.join(str(r['total_tool_calls']) for r in rows) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', action='append', default=[],
                        help='Training run directory (repeatable, ordered by resume chain)')
    parser.add_argument('--eval', action='append', default=[],
                        help='name=evaluation.json (repeatable)')
    parser.add_argument('--out')
    args = parser.parse_args()
    result = {}
    if args.training_run:
        summary = training_summary(args.training_run)
        rows = summary.pop('rows')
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
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
