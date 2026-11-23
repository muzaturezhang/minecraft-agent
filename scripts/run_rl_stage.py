#!/usr/bin/env python3
"""Verify a real GPU update, train a complete stage, then evaluate valid150."""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.core import digest, load_config, require_remote, run_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    require_remote()
    cfg = load_config(args.config)
    control = Path(args.output)
    control.mkdir(parents=True, exist_ok=True)
    (ROOT / 'tmp').mkdir(exist_ok=True)
    lock = (ROOT / 'tmp/rl_training.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if busy:
        raise RuntimeError(f'GPU already has compute processes: {busy}')
    state = {'status': 'starting', 'config': args.config, 'context': run_context(cfg)}

    def save():
        state['updated'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        temp = control / 'state.new.json'
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        temp.replace(control / 'state.json')

    def run(label, command):
        state['status'] = label
        state['command'] = command
        save()
        with (control / f'{label}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state[label + '_exit_code'] = result.returncode
        save()
        if result.returncode:
            raise RuntimeError(f'{label} failed: see {label}.log')
        lines = (control / f'{label}.log').read_text().splitlines()
        if label in {'smoke', 'train'}:
            directory = Path(next(line.split('=', 1)[1] for line in lines if line.startswith('RUN_DIR=')))
        else:
            start = next(i for i, line in enumerate(lines) if line.strip() == '{')
            directory = Path(json.loads('\n'.join(lines[start:]))['run_dir'])
        state[label + '_dir'] = str(directory)
        save()
        return directory

    try:
        smoke = run('smoke', [sys.executable, 'scripts/train_rl.py', '--config', args.config, '--updates', '4'])
        rows = [json.loads(s) for s in (smoke / 'metrics.jsonl').read_text().splitlines()]
        if len(rows) != 4 or not any(math.isfinite(r['gradient_norm']) and r['gradient_norm'] > 0 for r in rows):
            raise RuntimeError('GPU check requires a finite nonzero update')
        if cfg.get('adaptive_curriculum_path') and not any(r['curriculum_sampling']['mode'] == 'bridge' and r['prefix_steps'] > 0 for r in rows):
            raise RuntimeError('GPU check did not exercise a bridge start')
        from safetensors.torch import load_file
        import torch
        before = load_file(str(Path(cfg['actor_adapter']) / 'adapter_model.safetensors'))
        after = load_file(str(smoke / 'checkpoint_4/adapter_model.safetensors'))
        if before.keys() != after.keys() or not any(not torch.equal(before[k], after[k]) for k in before):
            raise RuntimeError('GPU check did not update adapter parameters')
        state['smoke_verified'] = True
        state['actor_sha256'] = digest(Path(cfg['actor_adapter']) / 'adapter_model.safetensors')
        save()
        train = run('train', [sys.executable, 'scripts/train_rl.py', '--config', args.config])
        metrics = [json.loads(s) for s in (train / 'metrics.jsonl').read_text().splitlines()]
        if [r['update'] for r in metrics] != list(range(1, cfg['updates'] + 1)):
            raise RuntimeError('Stage update coverage mismatch')
        checkpoint = train / f"checkpoint_{cfg['updates']}"
        if not (checkpoint / 'training_state.pt').is_file():
            raise RuntimeError('Missing final optimizer/RNG checkpoint')
        evaluation = run('validation', [sys.executable, 'scripts/evaluate_rl.py', '--config', args.config,
                                       '--adapter', str(checkpoint), '--split', 'valid', '--limit', '0'])
        result = json.loads((evaluation / 'evaluation.json').read_text())
        if len(result['episodes']) != 150:
            raise RuntimeError('Expected complete valid150')
        state.update(status='completed', metrics=result['metrics'],
                     unique_sampled_scenarios=len({r['task_id'] for r in metrics}),
                     sampled_calls=sum(r['sampled_calls'] for r in metrics),
                     generated_tokens=sum(r['generated_tokens'] for r in metrics))
        save()
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise


if __name__ == '__main__':
    main()
