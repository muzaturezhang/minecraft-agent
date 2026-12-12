#!/usr/bin/env python3
"""Evaluate one completed new-seed checkpoint twice on valid150 at 12 steps.

Each of the two evaluations is an independent process in its own output
directory (eval12 and eval12_repeat configs). The adapter hash is verified
against the training postcheck before each process and by the eval checker
after each process. No resume or automatic retry is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ('A_seed_123', 'B_seed_123', 'A_seed_456', 'B_seed_456')
CONFIGS = ('eval12', 'eval12_repeat')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, choices=RUNS)
    args = parser.parse_args()
    label = args.run
    outroot = ROOT / 'runs/final_sprint' / label
    post = json.loads((outroot / 'postcheck.json').read_text(encoding='utf-8'))
    if not post.get('checkpoint_valid'):
        raise SystemExit(f'{label}: training checkpoint is not valid')
    run_dir = ROOT / post['run_dir']
    adapter = run_dir / 'checkpoint_100'
    adapter_sha = sha256(adapter / 'adapter_model.safetensors')
    if adapter_sha != post['final_adapter_sha256']:
        raise SystemExit(f'{label}: adapter hash changed: {adapter_sha}')

    results = {}
    for config_name in CONFIGS:
        config_rel = f'configs/final_sprint/{config_name}.json'
        cfg = json.loads((ROOT / config_rel).read_text(encoding='utf-8'))
        before = {p.name for p in (ROOT / cfg['output_root']).glob('*_evaluation')} \
            if (ROOT / cfg['output_root']).is_dir() else set()
        log_path = ROOT / 'runs/final_sprint/logs' / f'{label}_{config_name}.log'
        env = os.environ.copy()
        env['PYTHONUTF8'] = '1'
        env['MC_REMOTE_HOSTNAME'] = os.environ.get('MC_REMOTE_HOSTNAME', '') or socket.gethostname()
        command = [sys.executable, 'scripts/evaluate_rl.py', '--config', config_rel,
                   '--adapter', str(adapter)]
        print(f'{label}: starting {config_name}', flush=True)
        with log_path.open('w', encoding='utf-8', newline='') as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, text=True,
                                     encoding='utf-8', errors='replace')
        if process.returncode != 0:
            raise SystemExit(f'{label}/{config_name}: evaluation failed with '
                             f'exit {process.returncode}; see {log_path}')
        after = {p.name for p in (ROOT / cfg['output_root']).glob('*_evaluation')}
        created = sorted(after - before)
        if len(created) != 1:
            raise SystemExit(f'{label}/{config_name}: expected one new eval dir, got {created}')
        eval_dir = ROOT / cfg['output_root'] / created[0]
        check_out = f'runs/final_sprint/analysis/check_{label}_{config_name}.json'
        check = subprocess.run(
            [sys.executable, 'scripts/check_final_sprint_eval.py',
             '--eval', str(eval_dir), '--adapter-sha256', adapter_sha,
             '--expected-steps', '12', '--out', check_out],
            cwd=ROOT, env=env, text=True, encoding='utf-8')
        if check.returncode != 0:
            raise SystemExit(f'{label}/{config_name}: eval check failed')
        context = json.loads((eval_dir / 'run_context.json').read_text(encoding='utf-8'))
        payload = json.loads((eval_dir / 'evaluation.json').read_text(encoding='utf-8'))
        results[config_name] = {
            'eval_dir': str(eval_dir.relative_to(ROOT)),
            'evaluation_sha256': sha256(eval_dir / 'evaluation.json'),
            'adapter': context['adapter'],
            'adapter_sha256': context['model']['actor']['adapter_sha256'],
            'success_count': sum(e['success'] for e in payload['episodes']),
            'success_rate': payload['metrics']['success_rate'],
        }
        print(f"{label}/{config_name}: {results[config_name]['success_count']}/150 "
              f"-> {results[config_name]['eval_dir']}", flush=True)

    summary = {'label': label, 'adapter_sha256': adapter_sha,
               'evaluations': results}
    out = ROOT / 'runs/final_sprint/analysis' / f'eval12_{label}.json'
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
