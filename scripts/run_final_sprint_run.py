#!/usr/bin/env python3
"""Run one pre-registered final-sprint training job with manual pre/post checks.

No supervisor, no --resume and no automatic restart are used. A failure leaves
the run directory and logs intact and exits nonzero without retrying.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.checkpointing import config_sha256, verify_checkpoint

RUNS = {
    'A_seed_123': ('configs/final_sprint/A_seed_123.json', 123),
    'B_seed_123': ('configs/final_sprint/B_seed_123.json', 123),
    'A_seed_456': ('configs/final_sprint/A_seed_456.json', 456),
    'B_seed_456': ('configs/final_sprint/B_seed_456.json', 456),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, choices=sorted(RUNS))
    args = parser.parse_args()
    label = args.run
    config_rel, expected_seed = RUNS[label]
    config_path = ROOT / config_rel
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['seed'] != expected_seed:
        raise SystemExit('pre-registered seed mismatch')
    if cfg['updates'] != 100 or cfg['max_steps'] != 12:
        raise SystemExit('pre-registered budget mismatch')
    if cfg['output_root'] != f'runs/final_sprint/{label}':
        raise SystemExit('pre-registered output root mismatch')

    outroot = ROOT / cfg['output_root']
    if outroot.exists():
        raise SystemExit(f'refusing to reuse existing output root: {outroot}')
    drive = shutil.disk_usage(ROOT)
    if drive.free < 15 * 1024 ** 3:
        raise SystemExit(f'insufficient disk: {drive.free / 1024 ** 3:.1f} GiB free')
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.total,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    if len(gpu) != 1:
        raise SystemExit(f'expected one GPU, got: {gpu}')
    total, used, util = [int(float(x.strip())) for x in gpu[0].split(',')]
    if total - used < 12000 or util > 10:
        raise SystemExit(f'GPU not free enough: total={total} used={used} util={util}')

    actor = ROOT / cfg['actor_adapter'] / 'adapter_model.safetensors'
    reference = ROOT / cfg['reference_adapter'] / 'adapter_model.safetensors'
    for name, path, expected in (
            ('actor', actor, cfg.get('actor_adapter_sha256')),
            ('reference', reference, cfg.get('reference_adapter_sha256'))):
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise SystemExit(f'{name} hash mismatch: {actual} != {expected}')
        print(f'{name}_sha256={actual}')
    for key in ('recovery_pool_path', 'adaptive_curriculum_path'):
        if cfg.get(key):
            path = ROOT / cfg[key]
            expected = cfg.get(key.replace('_path', '_sha256'))
            actual = sha256(path)
            if expected is not None and actual != expected:
                raise SystemExit(f'{key} hash mismatch: {actual} != {expected}')
            print(f'{key}_sha256={actual}')

    if os.environ.get('MC_PAUSE_FILE') or os.environ.get('MC_RUN_ID'):
        raise SystemExit('refusing inherited pause/run-id environment')
    outroot.mkdir(parents=True)
    log_path = outroot / 'train.log'
    control = {
        'label': label,
        'config': config_rel,
        'config_sha256': sha256(config_path),
        'config_canonical_sha256': config_sha256(cfg),
        'seed': cfg['seed'],
        'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'command': [sys.executable, 'scripts/train_rl.py', '--config', config_rel],
        'resume': False,
        'supervisor': False,
        'preflight_gpu': {'total_mib': total, 'used_mib': used, 'util': util},
        'preflight_disk_free_bytes': drive.free,
    }
    (outroot / 'control.json').write_text(json.dumps(control, indent=2), encoding='utf-8')

    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    env['MC_REMOTE_HOSTNAME'] = os.environ.get('MC_REMOTE_HOSTNAME', '') or socket.gethostname()
    run_dir = None
    returncode = None
    with log_path.open('w', encoding='utf-8', newline='') as log:
        process = subprocess.Popen(
            control['command'], cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            if line.startswith('RUN_DIR='):
                run_dir = ROOT / line.strip().split('=', 1)[1]
                print(line.rstrip(), flush=True)
            elif line.startswith('{'):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                update = row.get('update')
                if isinstance(update, int) and (update == 1 or update % 10 == 0):
                    print(f"{label}: update={update} success={row.get('success_rate')} "
                          f"seconds={row.get('seconds'):.1f}", flush=True)
        returncode = process.wait()
    control['finished_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    control['returncode'] = returncode
    control['run_dir'] = str(run_dir.relative_to(ROOT)) if run_dir else None
    (outroot / 'control.json').write_text(json.dumps(control, indent=2), encoding='utf-8')
    if returncode != 0:
        print(f'{label}: training failed with exit {returncode}; no restart attempted', flush=True)
        return 3
    if run_dir is None:
        print(f'{label}: RUN_DIR missing from log', flush=True)
        return 4

    run_context = json.loads((run_dir / 'run_context.json').read_text(encoding='utf-8'))
    complete_path = run_dir / 'run_complete.json'
    if not complete_path.is_file():
        print(f'{label}: run_complete.json missing', flush=True)
        return 5
    complete = json.loads(complete_path.read_text(encoding='utf-8'))
    metrics = [json.loads(s) for s in (run_dir / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    if [row.get('update') for row in metrics] != list(range(1, 101)):
        print(f'{label}: metrics coverage mismatch', flush=True)
        return 6
    if complete.get('completed_groups') != list(range(1, 101)):
        print(f'{label}: completed_groups mismatch', flush=True)
        return 7
    final = run_dir / complete['final_checkpoint']
    info = verify_checkpoint(
        final, cfg=cfg,
        expected_run_id=run_context.get('run_id'),
        expected_config_sha256=config_sha256(cfg),
        expected_source_sha256=run_context['sha256'],
        expected_data_sha256=complete.get('data_hash'),
        expected_actor_sha256=complete.get('actor_hash'),
        expected_reference_sha256=complete.get('reference_hash'),
        expected_supervisor_sha256=complete.get('supervisor_hash'))
    post = {
        'label': label,
        'run_dir': str(run_dir.relative_to(ROOT)),
        'metrics_rows': len(metrics),
        'updates': [metrics[0]['update'], metrics[-1]['update']],
        'optimizer_steps': complete.get('optimizer_steps'),
        'signal_groups': sum(row.get('signal_group') for row in metrics),
        'final_checkpoint': complete.get('final_checkpoint'),
        'final_adapter_sha256': info.get('adapter_sha256'),
        'final_manifest_sha256': info.get('manifest_sha256'),
        'run_id': info.get('run_id'),
        'checkpoint_valid': info.get('valid'),
        'checkpoint_errors': info.get('errors'),
        'run_complete': complete,
        'generated_tokens': sum(row.get('generated_tokens', 0) for row in metrics),
        'training_seconds': sum(row.get('seconds', 0) for row in metrics),
    }
    (outroot / 'postcheck.json').write_text(json.dumps(post, indent=2), encoding='utf-8')
    if not info.get('valid'):
        print(f'{label}: checkpoint verification failed: {info.get("errors")}', flush=True)
        return 8
    if info.get('adapter_sha256') != complete.get('final_adapter_sha256'):
        print(f'{label}: final adapter hash differs from run_complete', flush=True)
        return 9
    print(f'{label}: OK run_dir={run_dir} adapter={info.get("adapter_sha256")}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
