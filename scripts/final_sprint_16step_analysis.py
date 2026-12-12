#!/usr/bin/env python3
"""Compare the frozen 12-step evaluations with the pre-registered 16-step extension."""
import json
from collections import Counter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import ROOT, digest

PAIRS = {
    'rl_78': {
        'twelve': ROOT / 'outputs/rl_evaluation/2026-12-12_025237_evaluation',
        'adapter': ROOT / 'models/rl_78',
        'sha12': 'a2021a6451b085432d6f846604b8f5e2d31974e322aff3fdca2a76f457cdedf3',
    },
    'A_conditional_recovery': {
        'twelve': ROOT / 'outputs/rl_evaluation/2026-12-12_040230_evaluation',
        'adapter': ROOT / 'outputs/rl_handoff/2026-12-12_030747/checkpoint_100',
        'sha12': 'ed31379c7e33055b282a6e79455993101199df214cd4d21df744c361a34f8c4c',
    },
    'B_adaptive_curriculum': {
        'twelve': ROOT / 'outputs/rl_evaluation/2026-12-12_050819_evaluation',
        'adapter': ROOT / 'outputs/rl_handoff_curriculum/2026-12-12_041638/checkpoint_100',
        'sha12': '7593562183c307b91aaf33834edeae9880d072c6764a9da76d5818f7d563c943',
    },
}


def discover_sixteen():
    found = {}
    for directory in sorted((ROOT / 'runs/final_sprint/eval16').glob('*_evaluation')):
        evaluation = directory / 'evaluation.json'
        context = directory / 'run_context.json'
        if not evaluation.exists() or not context.exists():
            continue
        payload = json.loads(context.read_text())
        if payload['config'].get('max_steps') != 16:
            continue
        found[Path(payload['adapter']).resolve()] = directory
    return found


def load_eval(path):
    payload = json.loads((path / 'evaluation.json').read_text())
    return payload['metrics'], payload['episodes']


def last_error(episode):
    errors = [i.get('error') for i in episode.get('infos', []) if i.get('error')]
    return errors[-1] if errors else None


def compare(label, spec):
    metrics12, episodes12 = load_eval(spec['twelve'])
    metrics16, episodes16 = load_eval(spec['sixteen'])
    if len(episodes12) != 150 or len(episodes16) != 150:
        raise SystemExit(f'{label}: expected 150 episodes in both evaluations')
    ids12 = [e['task_id'] for e in episodes12]
    ids16 = [e['task_id'] for e in episodes16]
    if ids12 != ids16:
        raise SystemExit(f'{label}: task order differs between 12 and 16 step evaluations')
    if digest(spec['twelve'] / 'evaluation.json') != spec['sha12']:
        raise SystemExit(f'{label}: frozen 12-step evaluation hash mismatch')

    transitions = Counter()
    gained = []
    lost = []
    still = []
    for a, b in zip(episodes12, episodes16):
        if a['success'] and b['success']:
            transitions['success12_success16'] += 1
        elif a['success'] and not b['success']:
            transitions['success12_fail16'] += 1
            lost.append({'task_id': b['task_id'], 'difficulty': b['difficulty'],
                         'steps12': a['steps'], 'steps16': b['steps'],
                         'last_error16': last_error(b)})
        elif not a['success'] and b['success']:
            transitions['fail12_success16'] += 1
            gained.append({'task_id': b['task_id'], 'difficulty': b['difficulty'],
                           'steps12': a['steps'], 'steps16': b['steps'],
                           'error12': last_error(a)})
        else:
            transitions['fail12_fail16'] += 1
            still.append({'task_id': b['task_id'], 'difficulty': b['difficulty'],
                          'steps12': a['steps'], 'steps16': b['steps'],
                          'last_error12': last_error(a), 'last_error16': last_error(b)})

    exhausted12 = [e for e in episodes12 if not e['success'] and e['steps'] >= 12]
    exhausted_ids = {e['task_id'] for e in exhausted12}
    gained_from_exhaustion = [g for g in gained if g['task_id'] in exhausted_ids]
    gained_by_step = Counter(g['steps16'] for g in gained)
    still_by_reason = Counter(g['last_error16'] or 'no_error_reported' for g in still)
    failures16 = [e for e in episodes16 if not e['success']]
    failure16_by_error = Counter(last_error(e) or 'no_error_reported' for e in failures16)
    failure16_by_difficulty = Counter(e['difficulty'] for e in failures16)

    return {
        'label': label,
        'metrics12': metrics12,
        'metrics16': metrics16,
        'transitions': dict(transitions),
        'delta_successes': len(gained) - len(lost),
        'delta_success_rate': (len(gained) - len(lost)) / 150,
        'exhausted_at_12_count': len(exhausted12),
        'exhausted_at_12_completed_by_16': len(gained_from_exhaustion),
        'gained_successes': sorted(gained, key=lambda x: x['task_id']),
        'gained_by_steps16': dict(sorted(gained_by_step.items())),
        'lost_successes': sorted(lost, key=lambda x: x['task_id']),
        'still_failed_count': len(still),
        'still_failed_by_difficulty': dict(sorted(Counter(x['difficulty'] for x in still).items())),
        'still_failed_by_last_error16': dict(still_by_reason.most_common()),
        'still_failed': sorted(still, key=lambda x: x['task_id']),
        'failures16_count': len(failures16),
        'failures16_by_difficulty': dict(sorted(failure16_by_difficulty.items())),
        'failures16_by_last_error': dict(failure16_by_error.most_common()),
    }


def main():
    found = discover_sixteen()
    missing = [label for label, spec in PAIRS.items() if Path(spec['adapter']).resolve() not in found]
    if missing:
        raise SystemExit(f'missing completed 16-step evaluations for: {missing}')
    out = {label: compare(label, {**spec, 'sixteen': found[Path(spec['adapter']).resolve()]})
           for label, spec in PAIRS.items()}
    for label, result in out.items():
        print(label, result['metrics12']['success_rate'], '->', result['metrics16']['success_rate'],
              result['transitions'], 'delta', result['delta_successes'])
    target = ROOT / 'runs/final_sprint/analysis/sixteen_step_comparison.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', target)


if __name__ == '__main__':
    main()
