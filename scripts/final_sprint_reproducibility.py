#!/usr/bin/env python3
"""Quantify run-to-run task flips between identical greedy evaluation settings."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'rl_78': ROOT / 'models/rl_78',
    'A_conditional_recovery': ROOT / 'outputs/rl_handoff/2026-12-12_030747/checkpoint_100',
    'B_adaptive_curriculum': ROOT / 'outputs/rl_handoff_curriculum/2026-12-12_041638/checkpoint_100',
}
ORIGINAL_12 = {
    'rl_78': ROOT / 'outputs/rl_evaluation/2026-12-12_025237_evaluation',
    'A_conditional_recovery': ROOT / 'outputs/rl_evaluation/2026-12-12_040230_evaluation',
    'B_adaptive_curriculum': ROOT / 'outputs/rl_evaluation/2026-12-12_050819_evaluation',
}


def load(path):
    payload = json.loads((path / 'evaluation.json').read_text(encoding='utf-8'))
    return payload['metrics'], {e['task_id']: e for e in payload['episodes']}


def dirs_for(root, adapter, max_steps):
    result = []
    for directory in sorted((ROOT / root).glob('*_evaluation')):
        context = directory / 'run_context.json'
        evaluation = directory / 'evaluation.json'
        if not context.is_file() or not evaluation.is_file():
            continue
        payload = json.loads(context.read_text(encoding='utf-8'))
        if payload['config'].get('max_steps') != max_steps:
            continue
        if Path(payload['adapter']).resolve() == Path(adapter).resolve():
            result.append(directory)
    return result


def compare(primary, repeat):
    m1, a = load(primary)
    m2, b = load(repeat)
    if set(a) != set(b):
        raise SystemExit(f'task sets differ: {primary} vs {repeat}')
    flips = Counter()
    gained, lost = [], []
    for task in sorted(a):
        if a[task]['success'] and b[task]['success']:
            flips['both_success'] += 1
        elif not a[task]['success'] and not b[task]['success']:
            flips['both_fail'] += 1
        elif not a[task]['success'] and b[task]['success']:
            flips['fail_to_success'] += 1
            gained.append({'task_id': task, 'steps_primary': a[task]['steps'],
                           'steps_repeat': b[task]['steps']})
        else:
            flips['success_to_fail'] += 1
            lost.append({'task_id': task, 'steps_primary': a[task]['steps'],
                         'steps_repeat': b[task]['steps']})
    return {
        'primary': str(primary.relative_to(ROOT)),
        'repeat': str(repeat.relative_to(ROOT)),
        'success_primary': sum(e['success'] for e in a.values()),
        'success_repeat': sum(e['success'] for e in b.values()),
        'mean_steps_primary': m1['mean_steps'],
        'mean_steps_repeat': m2['mean_steps'],
        'task_flips': dict(flips),
        'total_flips': flips['fail_to_success'] + flips['success_to_fail'],
        'gained_tasks': gained,
        'lost_tasks': lost,
    }


def main():
    report = {'models': {}, 'summary': {}}
    for label, adapter in MODELS.items():
        twelve = ORIGINAL_12[label]
        repeat12 = dirs_for('runs/final_sprint/eval12_repeat', adapter, 12)
        if len(repeat12) != 1:
            raise SystemExit(f'{label}: expected one 12-step repeat, got {repeat12}')
        primary16 = dirs_for('runs/final_sprint/eval16', adapter, 16)
        repeat16 = dirs_for('runs/final_sprint/eval16_repeat', adapter, 16)
        if len(primary16) != 1:
            raise SystemExit(f'{label}: expected one primary 16-step run, got {primary16}')
        entry = {'twelve_original_vs_repeat': compare(twelve, repeat12[0])}
        if len(repeat16) == 1:
            entry['sixteen_primary_vs_repeat'] = compare(primary16[0], repeat16[0])
            entry['sixteen_original12_flip_reference'] = {
                'primary16_vs_original12': compare(primary16[0], twelve),
                'repeat16_vs_original12': compare(repeat16[0], twelve),
            }
        report['models'][label] = entry
    report['summary'] = {
        'twelve_repeat_run_to_run_task_flips': {
            label: report['models'][label]['twelve_original_vs_repeat']['total_flips']
            for label in MODELS
        },
        'sixteen_repeat_run_to_run_task_flips': {
            label: report['models'][label].get('sixteen_primary_vs_repeat', {}).get('total_flips')
            for label in MODELS
        },
        'note': 'Flips are task-level outcome changes between identical settings in separate processes.',
    }
    out = ROOT / 'runs/final_sprint/analysis/reproducibility.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
