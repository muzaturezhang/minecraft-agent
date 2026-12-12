#!/usr/bin/env python3
"""Build the final-sprint statistics manifest from completed, verified runs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW_RUNS = {
    ('A', 123): 'A_seed_123',
    ('B', 123): 'B_seed_123',
    ('A', 456): 'A_seed_456',
    ('B', 456): 'B_seed_456',
}


def discover_eval(root, adapter, max_steps):
    matches = []
    for directory in sorted((ROOT / root).glob('*_evaluation')):
        context_path = directory / 'run_context.json'
        evaluation_path = directory / 'evaluation.json'
        if not context_path.is_file() or not evaluation_path.is_file():
            continue
        context = json.loads(context_path.read_text(encoding='utf-8'))
        if context.get('config', {}).get('max_steps') != max_steps:
            continue
        if Path(context['adapter']).resolve() == Path(adapter).resolve():
            matches.append(directory)
    if len(matches) != 1:
        raise SystemExit(f'expected one evaluation for {adapter}, found {len(matches)}')
    return str(matches[0].relative_to(ROOT) / 'evaluation.json')


def main():
    records = []
    original = {
        'baseline': (42, ROOT / 'outputs/rl_evaluation/2026-12-12_025237_evaluation/evaluation.json',
                     ROOT / 'models/rl_78'),
        'A': (42, ROOT / 'outputs/rl_evaluation/2026-12-12_040230_evaluation/evaluation.json',
              ROOT / 'outputs/rl_handoff/2026-12-12_030747/checkpoint_100'),
        'B': (42, ROOT / 'outputs/rl_evaluation/2026-12-12_050819_evaluation/evaluation.json',
              ROOT / 'outputs/rl_handoff_curriculum/2026-12-12_041638/checkpoint_100'),
    }
    for role, (seed, eval12, adapter) in original.items():
        records.append({
            'label': f'{role}_seed{seed}',
            'role': role,
            'seed': seed,
            'evals12': [
                str(eval12.relative_to(ROOT)),
                discover_eval('runs/final_sprint/eval12_repeat', adapter, 12),
            ],
            'evals16': [
                discover_eval('runs/final_sprint/eval16', adapter, 16),
                discover_eval('runs/final_sprint/eval16_repeat', adapter, 16),
            ],
        })

    for (role, seed), label in sorted(NEW_RUNS.items()):
        outroot = ROOT / 'runs/final_sprint' / label
        control_path = outroot / 'control.json'
        postcheck_path = outroot / 'postcheck.json'
        if not control_path.is_file() or not postcheck_path.is_file():
            print(f'skipping incomplete run {label}')
            continue
        control = json.loads(control_path.read_text(encoding='utf-8'))
        train = ROOT / control['run_dir']
        adapter = train / 'checkpoint_100'
        record = {
            'label': f'{role}_seed{seed}',
            'role': role,
            'seed': seed,
            'evals12': [
                discover_eval('runs/final_sprint/eval12', adapter, 12),
                discover_eval('runs/final_sprint/eval12_repeat', adapter, 12),
            ],
            'train': str(train.relative_to(ROOT)),
        }
        try:
            record['evals16'] = [
                discover_eval('runs/final_sprint/eval16', adapter, 16),
                discover_eval('runs/final_sprint/eval16_repeat', adapter, 16),
            ]
        except SystemExit:
            pass
        records.append(record)

    out = ROOT / 'runs/final_sprint/analysis/manifest.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(records, ensure_ascii=False, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
