#!/usr/bin/env python3
"""Failure analysis of the three primary 16-step valid150 runs.

Read-only. Mirrors the registered 12-step analysis categories; results are an
extension and do not modify any original trajectory or evaluation file.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from final_sprint_failure_analysis import analyze_episode

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'rl_78': ROOT / 'runs/final_sprint/eval16/2026-12-12_173353_evaluation/evaluation.json',
    'A': ROOT / 'runs/final_sprint/eval16/2026-12-12_175139_evaluation/evaluation.json',
    'B': ROOT / 'runs/final_sprint/eval16/2026-12-12_180825_evaluation/evaluation.json',
}
EXPECTED_SHA = {
    'rl_78': '46af8de3432293ca9853a7c0d0ad6a54f3aae2b61da0fe34fa2bc7c9671705e9',
    'A': '96bf862828cdf85ec69426221460481f8daf8727d175ba89173c0610fffd02ad',
    'B': '3cbb9c10f0ba53262216cfd9dbeacb29bf32a12e501aad9f52ea914eb196458d',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    report = {'inputs': {}, 'models': {}, 'aggregate': {}}
    all_failures = []
    for name, path in RUNS.items():
        digest = sha256(path)
        if digest != EXPECTED_SHA[name]:
            raise SystemExit(f'{name} 16-step evaluation hash mismatch: {digest}')
        data = json.loads(path.read_text(encoding='utf-8'))
        episodes = data['episodes']
        if len(episodes) != 150:
            raise SystemExit(f'{name}: expected 150 episodes, got {len(episodes)}')
        failures = [analyze_episode(e) for e in episodes if not e['success']]
        for failure in failures:
            failure['model'] = name
        all_failures.extend(failures)
        report['inputs'][name] = {
            'path': str(path.relative_to(ROOT)),
            'sha256': digest,
            'scenarios': len(episodes),
            'success': sum(e['success'] for e in episodes),
            'failure': len(failures),
        }
        report['models'][name] = {
            'failures': len(failures),
            'by_difficulty': dict(Counter(f['difficulty'] for f in failures)),
            'primary_category': dict(Counter(f['primary_category'] for f in failures)),
            'error_type_episodes': dict(Counter(t for f in failures for t in f['error_types'])),
            'repeated_call_episodes': sum(f['has_repeated_call'] for f in failures),
            'consecutive_duplicate_episodes': sum(f['consecutive_duplicate_count'] > 0
                                                  for f in failures),
            'retry_after_error_episodes': sum(f['retry_after_error_count'] > 0 for f in failures),
            'cycle_episodes': sum(f['has_cycle'] for f in failures),
            'execution_invalid_episodes': sum(f['execution_invalid_calls'] > 0 for f in failures),
            'schema_invalid_episodes': sum(f['schema_invalid_calls'] > 0 for f in failures),
            'no_inventory_gain_episodes': sum(not f['has_inventory_gain'] for f in failures),
            'early_error_episodes': sum((f['first_error_step'] or 99) <= 2 for f in failures),
            'budget_exhausted_episodes': sum(f['steps'] >= 16 for f in failures),
            'records': [{k: f[k] for k in (
                'task_id', 'difficulty', 'steps', 'reward', 'primary_category',
                'error_types', 'errors', 'error_steps', 'first_error_step',
                'repeated_call_count', 'retry_after_error_count', 'has_cycle')}
                for f in failures],
        }
    report['aggregate'] = {
        'total_episodes': 450,
        'total_failures': len(all_failures),
        'by_difficulty': dict(Counter(f['difficulty'] for f in all_failures)),
        'primary_category': dict(Counter(f['primary_category'] for f in all_failures)),
        'error_type_episodes': dict(Counter(t for f in all_failures for t in f['error_types'])),
        'repeated_call_episodes': sum(f['has_repeated_call'] for f in all_failures),
        'consecutive_duplicate_episodes': sum(f['consecutive_duplicate_count'] > 0
                                              for f in all_failures),
        'retry_after_error_episodes': sum(f['retry_after_error_count'] > 0 for f in all_failures),
        'cycle_episodes': sum(f['has_cycle'] for f in all_failures),
        'execution_invalid_episodes': sum(f['execution_invalid_calls'] > 0 for f in all_failures),
        'schema_invalid_episodes': sum(f['schema_invalid_calls'] > 0 for f in all_failures),
        'no_inventory_gain_episodes': sum(not f['has_inventory_gain'] for f in all_failures),
        'early_error_episodes': sum((f['first_error_step'] or 99) <= 2 for f in all_failures),
        'budget_exhausted_episodes': sum(f['steps'] >= 16 for f in all_failures),
    }
    examples = defaultdict(list)
    for failure in sorted(all_failures, key=lambda f: (f['primary_category'], f['model'],
                                                      f['task_id'])):
        if len(examples[failure['primary_category']]) < 3:
            examples[failure['primary_category']].append({
                'model': failure['model'],
                'task_id': failure['task_id'],
                'difficulty': failure['difficulty'],
                'steps': failure['steps'],
                'first_error_step': failure['first_error_step'],
                'errors': failure['errors'][:3],
                'repeated_call_count': failure['repeated_call_count'],
                'has_cycle': failure['has_cycle'],
            })
    report['representative_cases'] = dict(examples)
    out = ROOT / 'runs/final_sprint/analysis/failure_analysis16.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['aggregate'], ensure_ascii=False, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
