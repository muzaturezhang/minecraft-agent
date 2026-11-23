#!/usr/bin/env python3
"""Stop an owned run at a verified checkpoint and compare full validation."""
import argparse
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.core import digest, require_remote


def compare(before, after):
    a, b = ({x['task_id']: x for x in rows} for rows in (before, after))
    if a.keys() != b.keys() or len(a) != len(before) or len(b) != len(after):
        raise ValueError('Validation scenarios differ or contain duplicates')
    result = {'scenarios': len(a), 'before_successes': sum(x['success'] for x in a.values()),
              'after_successes': sum(x['success'] for x in b.values()),
              'gains': [k for k in a if not a[k]['success'] and b[k]['success']],
              'regressions': [k for k in a if a[k]['success'] and not b[k]['success']]}
    result['net_gain'] = len(result['gains']) - len(result['regressions'])
    result['by_difficulty'] = {d: {'before': sum(x['success'] for x in a.values() if x['difficulty'] == d),
                                 'after': sum(x['success'] for x in b.values() if x['difficulty'] == d)}
                               for d in sorted({x['difficulty'] for x in a.values()})}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--control', required=True)
    p.add_argument('--update', type=int, required=True)
    p.add_argument('--train-pid', type=int, required=True)
    p.add_argument('--controller-pid', type=int, required=True)
    p.add_argument('--baseline', required=True)
    args = p.parse_args()
    require_remote()
    run, control = Path(args.run).resolve(), Path(args.control).resolve()
    if not run.is_relative_to(ROOT / 'outputs') or not control.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Run and control must belong to this project')
    if not (run / 'config.json').exists():
        raise ValueError('Unknown training run')
    cfg = json.loads(Path(args.config).read_text())
    if json.loads((run / 'config.json').read_text()) != cfg:
        raise ValueError('Run configuration mismatch')
    expected = [(args.controller_pid, 'scripts/run_rl_stage.py'), (args.train_pid, 'scripts/train_rl.py')]

    def owned(pid, script):
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return script.encode() in cmd and args.config.encode() in cmd

    if not all(owned(pid, script) for pid, script in expected):
        raise ValueError('Process identity does not match this training stage')
    if Path(f'/proc/{args.train_pid}/cwd').resolve() != ROOT:
        raise ValueError('Training process belongs to another project root')
    status = Path(f'/proc/{args.train_pid}/status').read_text().splitlines()
    parent = int(next(line.split()[1] for line in status if line.startswith('PPid:')))
    if parent != args.controller_pid:
        raise ValueError('Training process is not owned by the specified controller')
    report = {'status': 'waiting_for_checkpoint', 'target_update': args.update,
              'run': str(run), 'config': args.config, 'baseline': args.baseline,
              'automatic_training_continuation': False}

    def save():
        report['updated'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        temp = control / 'early_check.new.json'
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temp.replace(control / 'early_check.json')

    save()
    checkpoint = run / f'checkpoint_{args.update}'
    try:
        while not (checkpoint / 'training_state.pt').exists():
            if not all(owned(pid, script) for pid, script in expected):
                raise RuntimeError('Training process ended before checkpoint')
            time.sleep(3)
        import torch
        saved = None
        for _ in range(20):
            try:
                saved = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=True)
                break
            except (EOFError, RuntimeError, pickle.UnpicklingError):
                time.sleep(1)
        if saved is None or saved['update'] != args.update or saved['config'] != cfg:
            raise ValueError('Checkpoint is incomplete or mismatched')
        for key in ('optimizer', 'python_rng', 'torch_rng', 'cuda_rng', 'adaptive_curriculum'):
            if key not in saved:
                raise ValueError('Checkpoint lacks recovery state: ' + key)
        if not (checkpoint / 'adapter_model.safetensors').is_file():
            raise ValueError('Missing checkpoint adapter')
        # Freeze the owner first so it cannot automatically advance the pipeline.
        for pid, script in expected:
            if not owned(pid, script):
                raise ValueError('Process identity changed')
            os.kill(pid, signal.SIGSTOP)
        report.update(status='checkpoint_verified', checkpoint=str(checkpoint),
                      adapter_sha256=digest(checkpoint / 'adapter_model.safetensors'),
                      training_state_sha256=digest(checkpoint / 'training_state.pt'))
        save()
        # The persistent checkpoint now owns continuation; release the GPU contexts.
        for pid, _ in expected:
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
        time.sleep(2)
        state_path = control / 'state.json'
        stage_state = json.loads(state_path.read_text())
        stage_state.update(status='paused_for_early_validation', pause_checkpoint=str(checkpoint))
        state_path.write_text(json.dumps(stage_state, ensure_ascii=False, indent=2))
        report['status'] = 'validation'
        save()
        with (control / 'early_validation.log').open('w') as log:
            result = subprocess.run([sys.executable, 'scripts/evaluate_rl.py', '--config', args.config,
                                     '--adapter', str(checkpoint), '--split', 'valid', '--limit', '0'],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Early validation failed; training remains stopped at its checkpoint')
        lines = (control / 'early_validation.log').read_text().splitlines()
        start = next(i for i, line in enumerate(lines) if line.strip() == '{')
        evaluation = Path(json.loads('\n'.join(lines[start:]))['run_dir'])
        before = json.loads(Path(args.baseline).read_text())
        after = json.loads((evaluation / 'evaluation.json').read_text())
        comparison = compare(before['episodes'], after['episodes'])
        if comparison['scenarios'] != 150:
            raise ValueError('Expected complete valid150')
        (control / 'early_comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
        report.update(status='completed', evaluation_dir=str(evaluation), comparison=comparison)
        save()
        stage_state.update(status='early_check_completed', early_evaluation=str(evaluation),
                           early_metrics=after['metrics'], automatic_training_continuation=False)
        state_path.write_text(json.dumps(stage_state, ensure_ascii=False, indent=2))
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise


if __name__ == '__main__':
    main()
