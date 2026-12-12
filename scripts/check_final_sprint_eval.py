#!/usr/bin/env python3
"""Sanity-check one final-sprint evaluation directory without modifying it."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval', required=True)
    parser.add_argument('--adapter-sha256', required=True)
    parser.add_argument('--expected-steps', type=int, required=True)
    parser.add_argument('--out')
    args = parser.parse_args()
    directory = ROOT / args.eval
    context = json.loads((directory / 'run_context.json').read_text(encoding='utf-8'))
    payload = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
    episodes = payload['episodes']
    adapters = context['model']['actor']
    result = {
        'directory': str(directory.relative_to(ROOT)),
        'evaluation_sha256': sha256(directory / 'evaluation.json'),
        'context_sha256': sha256(directory / 'run_context.json'),
        'adapter_path': context['adapter'],
        'adapter_sha256': adapters.get('adapter_sha256'),
        'adapter_sha256_expected': args.adapter_sha256,
        'adapter_hash_ok': adapters.get('adapter_sha256') == args.adapter_sha256,
        'max_steps_config': context['config']['max_steps'],
        'max_steps_ok': context['config']['max_steps'] == args.expected_steps,
        'scenarios': len(episodes),
        'scenarios_ok': len(episodes) == 150,
        'task_ids_unique': len({e['task_id'] for e in episodes}) == 150,
        'success_count': sum(e['success'] for e in episodes),
        'success_rate': payload['metrics']['success_rate'],
        'schema_valid_rate': payload['metrics']['schema_valid_rate'],
        'execution_valid_rate': payload['metrics']['execution_valid_rate'],
        'mean_steps': payload['metrics']['mean_steps'],
        'step_range': [min(e['steps'] for e in episodes), max(e['steps'] for e in episodes)],
        'steps_above_config': sum(e['steps'] > args.expected_steps for e in episodes),
        'by_difficulty': payload['metrics']['by_difficulty'],
        'failure_last_errors': dict(Counter(
            next((i['error'] for i in reversed(e['infos']) if i.get('error')), 'no_error_reported')
            for e in episodes if not e['success']).most_common()),
    }
    if result['adapter_sha256'] != args.adapter_sha256:
        raise SystemExit(f'adapter hash mismatch: {result["adapter_sha256"]} != {args.adapter_sha256}')
    if not (result['max_steps_ok'] and result['scenarios_ok'] and result['task_ids_unique']
            and result['steps_above_config'] == 0):
        raise SystemExit(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
