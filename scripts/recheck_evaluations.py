#!/usr/bin/env python3
"""Independently recompute valid150 evaluation statistics from raw episodes.

No model calls: this only re-derives counts from the archived evaluation.json
files and verifies the frozen valid150 task set/order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def categorize(episode):
    if episode['success']:
        return 'success'
    if episode['steps'] >= MAX_STEPS:
        return 'budget_exhausted'
    for row in reversed(episode.get('history') or []):
        error = row.get('error')
        if error:
            if 'Insufficient' in error:
                return 'insufficient_resource'
            if 'Unknown' in error or 'unknown' in error:
                return 'unknown_recipe'
            return 'other_error: ' + error[:60]
    return 'ended_early_no_error'


def valid_task_ids():
    tasks = json.loads((ROOT / 'data/datasets/multistep_v1/tasks.json').read_text(encoding='utf-8'))
    scenes = tasks if isinstance(tasks, list) else tasks.get('scenarios') or tasks.get('tasks')
    return [s['task_id'] for s in scenes if s['split'] == 'valid']


def analyze(name, path, frozen_ids):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    episodes = data['episodes']
    rows = [(ep, i) for ep in episodes for i in ep.get('infos', [])]
    tokens = [ep.get('generated_tokens') for ep in episodes]
    missing_tokens = sum(t is None for t in tokens)
    per_difficulty = {}
    for level in ('L0', 'L1', 'L2'):
        subset = [ep for ep in episodes if ep['difficulty'] == level]
        per_difficulty[level] = {
            'scenarios': len(subset),
            'success': sum(1 for ep in subset if ep['success']),
            'steps': sum(ep['steps'] for ep in subset)}
    failed = [ep for ep in episodes if not ep['success']]
    categories = Counter(categorize(ep) for ep in failed)
    task_ids = [ep['task_id'] for ep in episodes]
    checks = {
        'episode_count_150': len(episodes) == 150,
        'unique_task_ids': len(set(task_ids)) == len(task_ids),
        'task_set_matches_frozen_valid150': set(task_ids) == set(frozen_ids),
        'schema_all_valid': all(bool(i.get('schema_valid')) for _, i in rows),
        'metrics_success_matches': abs(data['metrics']['success_rate'] * data['metrics']['scenarios']
                                       - sum(ep['success'] for ep in episodes)) < 1e-9,
        'metrics_steps_match': abs(data['metrics']['mean_steps'] - sum(ep['steps'] for ep in episodes) / len(episodes)) < 1e-9,
    }
    run_context_path = path.parent / 'run_context.json'
    if run_context_path.is_file():
        context = json.loads(run_context_path.read_text(encoding='utf-8'))
        recorded = context.get('scenario_ids')
        if recorded is None:
            recorded = context.get('validation_scenario_ids')
        if recorded is not None:
            checks['order_matches_run_context'] = task_ids == list(recorded)
    return {
        'name': name,
        'path': str(path),
        'sha256': sha256(path),
        'scenarios': len(episodes),
        'success': sum(1 for ep in episodes if ep['success']),
        'failed': len(failed),
        'by_difficulty': per_difficulty,
        'schema_valid': sum(1 for _, i in rows if i.get('schema_valid')),
        'schema_total': len(rows),
        'execution_valid': sum(1 for _, i in rows if i.get('execution_valid')),
        'execution_total': len(rows),
        'tool_calls': sum(ep['steps'] for ep in episodes),
        'generated_tokens': None if missing_tokens else sum(tokens),
        'generated_tokens_missing_episodes': missing_tokens,
        'mean_steps': sum(ep['steps'] for ep in episodes) / len(episodes),
        'failure_categories': dict(categories),
        'failure_ids': {category: sorted(ep['task_id'] for ep in failed if categorize(ep) == category)
                        for category in categories},
        'checks': checks,
        'task_ids': task_ids,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, help='baseline evaluation.json')
    parser.add_argument('--post', action='append', default=[], help='name=evaluation.json')
    parser.add_argument('--expected', action='append', default=[],
                        help='name=success_count expectation')
    parser.add_argument('--out', required=True)
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow replacing an existing --out file')
    args = parser.parse_args()
    if Path(args.out).exists() and not args.overwrite:
        parser.error(f'refusing to overwrite existing {args.out}; pass --overwrite explicitly')
    frozen_ids = valid_task_ids()
    expected = {}
    for spec in args.expected:
        name, count = spec.split('=', 1)
        expected[name] = int(count)
    reports = {'baseline': analyze('baseline', args.baseline, frozen_ids), 'comparisons': {}}
    baseline_by_id = {}
    baseline_data = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
    baseline_by_id = {ep['task_id']: ep for ep in baseline_data['episodes']}
    base_report = reports['baseline']
    base_report['expected_match'] = expected.get('baseline') in (None, base_report['success'])
    for spec in args.post:
        name, path = spec.split('=', 1)
        report = analyze(name, path, frozen_ids)
        post_data = json.loads(Path(path).read_text(encoding='utf-8'))
        post_by_id = {ep['task_id']: ep for ep in post_data['episodes']}
        gained = sorted(tid for tid in baseline_by_id if not baseline_by_id[tid]['success']
                        and post_by_id.get(tid, {}).get('success'))
        lost = sorted(tid for tid in baseline_by_id if baseline_by_id[tid]['success']
                      and tid in post_by_id and not post_by_id[tid]['success'])
        report['gained_vs_baseline'] = len(gained)
        report['gained_ids'] = gained
        report['lost_vs_baseline'] = len(lost)
        report['lost_ids'] = lost
        report['expected_match'] = expected.get(name) in (None, report['success'])
        report.pop('task_ids')
        reports['comparisons'][name] = report
    base_report.pop('task_ids')
    failures = []
    for report in (base_report, *reports['comparisons'].values()):
        for key, value in report['checks'].items():
            if not value:
                failures.append(f"{report['name']}: check failed: {key}")
        if not report.get('expected_match', True):
            failures.append(f"{report['name']}: expected success count mismatch")
    reports['ok'] = not failures
    reports['failures'] = failures
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {name: {k: row.get(k) for k in ('success', 'failed', 'schema_valid', 'schema_total',
                                              'execution_valid', 'tool_calls', 'generated_tokens',
                                              'gained_vs_baseline', 'lost_vs_baseline',
                                              'failure_categories')}
               for name, row in [('baseline', base_report), *reports['comparisons'].items()]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('OK' if not failures else '\n'.join(failures))
    raise SystemExit(0 if not failures else 1)


if __name__ == '__main__':
    main()
