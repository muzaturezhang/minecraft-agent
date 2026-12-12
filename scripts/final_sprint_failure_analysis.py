#!/usr/bin/env python3
"""Read-only failure analysis of the three original 12-step valid150 runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'rl_78': ROOT / 'outputs/rl_evaluation/2026-12-12_025237_evaluation/evaluation.json',
    'A': ROOT / 'outputs/rl_evaluation/2026-12-12_040230_evaluation/evaluation.json',
    'B': ROOT / 'outputs/rl_evaluation/2026-12-12_050819_evaluation/evaluation.json',
}
EXPECTED_SHA = {
    'rl_78': 'a2021a6451b085432d6f846604b8f5e2d31974e322aff3fdca2a76f457cdedf3',
    'A': 'ed31379c7e33055b282a6e79455993101199df214cd4d21df744c361a34f8c4c',
    'B': '7593562183c307b91aaf33834edeae9880d072c6764a9da76d5818f7d563c943',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_call(history_row):
    call = history_row.get('tool_call') or {}
    return json.dumps([call.get('name'), call.get('arguments')], sort_keys=True,
                      ensure_ascii=False)


def error_types(errors):
    text = ' | '.join(errors)
    types = []
    if 'Insufficient' in text:
        types.append('resource_shortage')
    if 'Need pickaxe' in text or 'Missing equipment' in text:
        types.append('tool_tier_or_equipment')
    if 'Unknown recipe' in text or 'Resource unavailable' in text:
        types.append('invalid_target_or_recipe')
    if errors and not types:
        types.append('other_execution_error')
    return types


def classify_primary(errors):
    types = error_types(errors)
    return types[0] if types else 'no_error_budget_exhausted'


def analyze_episode(episode):
    history = episode.get('history') or []
    infos = episode.get('infos') or []
    calls = [canonical_call(h) for h in history]
    counts = Counter(calls)
    duplicates = sum(v - 1 for v in counts.values())
    consecutive_duplicates = sum(calls[i] == calls[i - 1] for i in range(1, len(calls)))
    retry_after_error = sum(
        calls[i] == calls[i - 1] and bool(history[i - 1].get('error'))
        for i in range(1, len(history)))
    errors = [str(h['error']) for h in history if h.get('error')]
    error_steps = [i + 1 for i, h in enumerate(history) if h.get('error')]
    inventory_gain = any(any(isinstance(v, (int, float)) and v > 0 for v in
                             (h.get('inventory_delta') or {}).values()) for h in history)
    # A repeated 2-cycle with no inventory gain is an observable planning loop.
    cycle = False
    for width in (2, 3):
        for start in range(max(0, len(calls) - 2 * width + 1)):
            if calls[start:start + width] and calls[start:start + width] == calls[start + width:start + 2 * width]:
                cycle = True
                break
        if cycle:
            break
    primary = classify_primary(errors)
    return {
        'task_id': episode['task_id'],
        'difficulty': episode['difficulty'],
        'steps': episode['steps'],
        'reward': episode.get('reward'),
        'generated_tokens': episode.get('generated_tokens'),
        'primary_category': primary,
        'error_types': error_types(errors),
        'errors': errors,
        'error_steps': error_steps,
        'execution_invalid_calls': sum(not (i.get('execution_valid', True)) for i in infos),
        'schema_invalid_calls': sum(not (i.get('schema_valid', True)) for i in infos),
        'repeated_call_count': duplicates,
        'has_repeated_call': duplicates > 0,
        'consecutive_duplicate_count': consecutive_duplicates,
        'retry_after_error_count': retry_after_error,
        'has_cycle': cycle,
        'has_inventory_gain': inventory_gain,
        'first_error_step': error_steps[0] if error_steps else None,
        'calls': [json.loads(c) for c in calls],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='runs/final_sprint/analysis/failure_analysis.json')
    args = parser.parse_args()
    report = {'inputs': {}, 'models': {}, 'aggregate': {}}
    all_failures = []
    for name, path in RUNS.items():
        digest = sha256(path)
        if digest != EXPECTED_SHA[name]:
            raise SystemExit(f'{name} evaluation hash mismatch: {digest}')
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
            'consecutive_duplicate_episodes': sum(f['consecutive_duplicate_count'] > 0 for f in failures),
            'retry_after_error_episodes': sum(f['retry_after_error_count'] > 0 for f in failures),
            'cycle_episodes': sum(f['has_cycle'] for f in failures),
            'execution_invalid_episodes': sum(f['execution_invalid_calls'] > 0 for f in failures),
            'schema_invalid_episodes': sum(f['schema_invalid_calls'] > 0 for f in failures),
            'no_inventory_gain_episodes': sum(not f['has_inventory_gain'] for f in failures),
            'early_error_episodes': sum((f['first_error_step'] or 99) <= 2 for f in failures),
            'budget_exhausted_episodes': sum(f['steps'] >= 12 for f in failures),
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
        'consecutive_duplicate_episodes': sum(f['consecutive_duplicate_count'] > 0 for f in all_failures),
        'retry_after_error_episodes': sum(f['retry_after_error_count'] > 0 for f in all_failures),
        'cycle_episodes': sum(f['has_cycle'] for f in all_failures),
        'execution_invalid_episodes': sum(f['execution_invalid_calls'] > 0 for f in all_failures),
        'schema_invalid_episodes': sum(f['schema_invalid_calls'] > 0 for f in all_failures),
        'no_inventory_gain_episodes': sum(not f['has_inventory_gain'] for f in all_failures),
        'early_error_episodes': sum((f['first_error_step'] or 99) <= 2 for f in all_failures),
        'budget_exhausted_episodes': sum(f['steps'] >= 12 for f in all_failures),
    }
    # Representative examples: earliest task id per category/model, deterministic.
    examples = defaultdict(list)
    for failure in sorted(all_failures, key=lambda f: (f['primary_category'], f['model'], f['task_id'])):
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
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['aggregate'], ensure_ascii=False, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
