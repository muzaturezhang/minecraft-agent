#!/usr/bin/env python3
"""Independent training supervisor for the local RTX 4070 Ti SUPER.

Spawns the real RL training worker, samples GPU telemetry, extracts per-group
metrics, validates checkpoints, detects NaN/stall/crash conditions, requests a
safe group-boundary pause, and resumes from the latest verified checkpoint.

Protocol with the training worker (see src/rl/training.py):
  - The supervisor exports MC_PAUSE_FILE=<control>/pause.request.
  - At a group boundary the worker writes checkpoint_pause_<U>, records
    pause_state.json in its run dir and exits 0.
  - Resume uses --resume <checkpoint dir>; the worker continues at U+1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = [
    'models/rl_78/adapter_model.safetensors',
    'models/sft_warmup/adapter_model.safetensors',
    'data/datasets/multistep_v1/tasks.json',
    'data/datasets/multistep_v1/recipe_catalog.json',
    'data/datasets/recovery_v2/pool.json',
    'data/datasets/rl_curriculum_v2/pool.json',
]
METRIC_FIELDS = ['update', 'task_id', 'difficulty', 'loss', 'gradient_norm', 'signal_group',
                 'success_rate', 'mean_reward', 'schema_valid_rate', 'execution_valid_rate',
                 'mean_steps', 'seconds', 'rollout_seconds', 'scoring_seconds',
                 'backward_seconds', 'peak_cuda_bytes', 'generated_tokens',
                 'recovery_start', 'branch_episodes', 'mean_sampled_log_ratio']


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def nonfinite_paths(value, prefix=''):
    bad = []
    if isinstance(value, float):
        if not math.isfinite(value):
            bad.append(prefix or 'value')
    elif isinstance(value, dict):
        for k, v in value.items():
            bad += nonfinite_paths(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            bad += nonfinite_paths(v, f'{prefix}[{i}]')
    return bad


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.root = ROOT
        cfg = json.loads((self.root / args.config).read_text())
        self.base_cfg = cfg
        if args.checkpoint_every:
            cfg = {**cfg, 'checkpoint_every_updates': args.checkpoint_every}
        self.cfg = cfg
        self.target_updates = args.updates or cfg['updates']
        cfg = {**cfg, 'updates': self.target_updates}
        self.cfg = cfg
        stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
        self.control = self.root / args.supervisor_root / f'{args.name}_{stamp}'
        self.control.mkdir(parents=True)
        (self.control / 'config_used.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
        diff = {k: {'supervisor_value': v, 'config_value': self.base_cfg.get(k)}
                for k, v in cfg.items() if self.base_cfg.get(k) != v}
        (self.control / 'config_override_diff.json').write_text(json.dumps(diff, ensure_ascii=False, indent=2))
        self.log_handle = (self.control / 'supervisor.log').open('a', encoding='utf-8')
        self.events = (self.control / 'events.jsonl').open('a', encoding='utf-8')
        gpu_csv = self.control / 'gpu_samples.csv'
        fresh = not gpu_csv.exists()
        self.gpu_file = gpu_csv.open('a', newline='', encoding='utf-8')
        self.gpu_writer = csv.writer(self.gpu_file)
        if fresh:
            self.gpu_writer.writerow(['timestamp', 'attempt', 'mem_used_mib', 'mem_total_mib',
                                      'util_pct', 'temp_c', 'child_alive'])
        met_csv = self.control / 'metrics_summary.csv'
        fresh = not met_csv.exists()
        self.met_file = met_csv.open('a', newline='', encoding='utf-8')
        self.met_writer = csv.writer(self.met_file)
        if fresh:
            self.met_writer.writerow(['attempt', 'run_dir', *METRIC_FIELDS])
        self.checkpoint_log = (self.control / 'checkpoints.jsonl').open('a', encoding='utf-8')
        self.protected_before = {p: sha256(self.root / p) for p in PROTECTED if (self.root / p).is_file()}
        self.state = 'STARTING'
        self.attempt = 0
        self.child = None
        self.run_dir = None
        self.metrics_file = None
        self.metrics_offset = 0
        self.metrics_rows = 0
        self.updates_seen = set()
        self.checkpoints_seen = set()
        self.valid_checkpoints = []
        self.last_progress = time.monotonic()
        self.last_protected_check = time.monotonic()
        self.signal_groups = 0
        self.last_metric_at = None
        self.group_seconds = []
        self.started_at = time.time()
        self.pause_grace_deadline = None
        self.stall_reported = False
        self.samples_for_temp = []
        self.final_status = None
        self.exit_code = None

    def emit(self, event, **fields):
        record = {'time': now(), 'event': event, **fields}
        self.events.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.events.flush()
        self.log(f'[{event}] ' + json.dumps(fields, ensure_ascii=False, default=str))

    def log(self, message):
        self.log_handle.write(f'{now()} {message}\n')
        self.log_handle.flush()

    def write_status(self, extra=None):
        status = {
            'state': self.state,
            'name': self.args.name,
            'config': str(self.args.config),
            'target_updates': self.target_updates,
            'completed_updates': len(self.updates_seen),
            'last_update': max(self.updates_seen) if self.updates_seen else None,
            'run_dir': str(self.run_dir) if self.run_dir else None,
            'attempt': self.attempt,
            'child_pid': self.child.pid if self.child and self.child.poll() is None else None,
            'last_metric_at': self.last_metric_at,
            'seconds_since_progress': round(time.monotonic() - self.last_progress, 1),
            'median_group_seconds': sorted(self.group_seconds)[len(self.group_seconds)//2] if self.group_seconds else None,
            'latest_valid_checkpoint': self.valid_checkpoints[-1] if self.valid_checkpoints else None,
            'control_dir': str(self.control),
            'started_at': datetime.fromtimestamp(self.started_at).astimezone().isoformat(timespec='seconds'),
            'updated_at': now(),
        }
        if extra:
            status.update(extra)
        (self.control / 'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
        return status

    def gpu_sample(self):
        try:
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                 '--format=csv,noheader,nounits'], text=True, timeout=20)
            mem_used, mem_total, util, temp = [x.strip() for x in out.splitlines()[0].split(',')]
            alive = self.child is not None and self.child.poll() is None
            self.gpu_writer.writerow([now(), self.attempt, mem_used, mem_total, util, temp, int(alive)])
            self.gpu_file.flush()
            if temp.isdigit():
                self.samples_for_temp.append(int(temp))
                self.samples_for_temp = self.samples_for_temp[-6:]
                if len(self.samples_for_temp) >= 4 and min(self.samples_for_temp[-4:]) >= 87:
                    self.request_pause(f'GPU temperature {self.samples_for_temp[-4:]} C')
        except (subprocess.SubprocessError, OSError, IndexError, ValueError) as exc:
            self.emit('gpu_sample_error', error=str(exc))

    def discover_run_dir(self):
        if self.run_dir and (self.run_dir / 'metrics.jsonl').exists():
            return
        log_path = self.control / f'attempt_{self.attempt}.log'
        if log_path.exists():
            text = log_path.read_text(encoding='utf-8', errors='replace')
            marker = text.rfind('RUN_DIR=')
            if marker >= 0:
                candidate = Path(text[marker + len('RUN_DIR='):].splitlines()[0].strip())
                if candidate.exists():
                    self.run_dir = candidate
                    self.metrics_file = self.run_dir / 'metrics.jsonl'
                    self.metrics_offset = 0
                    self.emit('run_dir', run_dir=str(self.run_dir))
                    return

    def parse_metrics(self):
        if self.run_dir is None:
            return
        mfile = self.run_dir / 'metrics.jsonl'
        if not mfile.exists():
            return
        with mfile.open('r', encoding='utf-8', errors='replace') as f:
            f.seek(self.metrics_offset)
            while True:
                line = f.readline()
                if not line:
                    break
                self.metrics_offset = f.tell()
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                self.record_metric(row)

    def record_metric(self, row):
        self.metrics_rows += 1
        update = row.get('update')
        self.updates_seen.add(update if isinstance(update, int) else self.metrics_rows)
        self.last_progress = time.monotonic()
        self.last_metric_at = now()
        self.group_seconds.append(float(row.get('seconds', 0)))
        self.signal_groups += bool(row.get('signal_group'))
        self.met_writer.writerow([self.attempt, str(self.run_dir), *[row.get(k) for k in METRIC_FIELDS]])
        self.met_file.flush()
        bad = nonfinite_paths({k: row.get(k) for k in METRIC_FIELDS if k in row})
        if bad:
            self.emit('nonfinite_metric', update=update, fields=bad)
            self.request_pause(f'nonfinite metrics at update {update}: {bad[:5]}')
        for key in ('loss', 'gradient_norm'):
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value) and abs(value) > 1e3:
                self.emit('metric_spike', update=update, field=key, value=value)
        if row.get('gradient_norm') == 0 and row.get('signal_group'):
            self.emit('zero_gradient_on_signal_group', update=update)
        self.emit('update_done', update=update, success_rate=row.get('success_rate'),
                  mean_reward=row.get('mean_reward'), loss=row.get('loss'),
                  gradient_norm=row.get('gradient_norm'), seconds=row.get('seconds'))

    def scan_checkpoints(self):
        if not self.run_dir:
            return
        for directory in sorted(self.run_dir.iterdir()):
            if not directory.is_dir() or directory.name in self.checkpoints_seen:
                continue
            if not (directory.name.startswith('checkpoint_') or directory.name.startswith('best_')):
                continue
            self.checkpoints_seen.add(directory.name)
            info = self.verify_checkpoint(directory)
            self.checkpoint_log.write(json.dumps(info, ensure_ascii=False) + '\n')
            self.checkpoint_log.flush()
            if info['valid']:
                self.valid_checkpoints.append(str(directory))
                self.emit('checkpoint_verified', path=str(directory), update=info.get('update'))
            else:
                self.emit('checkpoint_invalid', path=str(directory), errors=info['errors'])
                if 'checkpoint_pause_' not in directory.name:
                    self.request_pause(f'invalid checkpoint {directory.name}')

    def verify_checkpoint(self, directory):
        import torch
        errors = []
        adapter = directory / 'adapter_model.safetensors'
        config = directory / 'adapter_config.json'
        state = directory / 'training_state.pt'
        info = {'path': str(directory), 'valid': False, 'errors': errors, 'time': now()}
        for required in (adapter, config, state):
            if not required.is_file():
                errors.append(f'missing {required.name}')
        if errors:
            return info
        info['adapter_sha256'] = sha256(adapter)
        info['bytes'] = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
        try:
            saved = torch.load(state, map_location='cpu', weights_only=True)
            info['update'] = int(saved['update'])
            if 'optimizer' not in saved or 'python_rng' not in saved:
                errors.append('training_state missing optimizer/rng')
            opt_state = saved.get('optimizer', {}).get('state', {})
            info['optimizer_state_tensors'] = sum(
                len(v) for v in opt_state.values() if isinstance(v, dict))
        except Exception as exc:  # noqa: BLE001 - supervisor must log any corruption
            errors.append(f'training_state load failed: {type(exc).__name__}: {exc}')
        info['valid'] = not errors
        return info

    def request_pause(self, reason):
        if self.args.no_pause:
            self.emit('pause_suppressed', reason=reason)
            return
        request = self.control / 'pause.request'
        if request.exists():
            return
        request.write_text(json.dumps({'requested_at': now(), 'reason': reason,
                                       'id': uuid.uuid4().hex}, ensure_ascii=False))
        self.state = 'PAUSE_REQUESTED'
        self.pause_grace_deadline = time.monotonic() + self.args.pause_grace_seconds
        self.emit('pause_requested', reason=reason)

    def check_protected(self):
        changed = []
        for path, expected in self.protected_before.items():
            current = sha256(self.root / path)
            if current != expected:
                changed.append({'path': path, 'before': expected, 'after': current})
        if changed:
            self.emit('protected_asset_changed', changes=changed)
            self.request_pause('protected model/data file changed on disk')

    def latest_resume_checkpoint(self):
        best = None
        for path in self.valid_checkpoints:
            directory = Path(path)
            if 'checkpoint_pause_' in directory.name or directory.name.startswith('checkpoint_'):
                try:
                    state = directory / 'training_state.pt'
                    import torch
                    saved = torch.load(state, map_location='cpu', weights_only=True)
                    update = int(saved['update'])
                except Exception:  # noqa: BLE001
                    continue
                if best is None or update > best[0]:
                    best = (update, directory)
        if best and best[0] >= self.target_updates:
            return None
        return best[1] if best else None

    def spawn_child(self, resume_dir=None):
        self.attempt += 1
        pause_file = self.control / 'pause.request'
        if pause_file.exists():
            pause_file.unlink()
        env = dict(os.environ)
        env['MC_REMOTE_HOSTNAME'] = socket.gethostname()
        env['PYTHONUTF8'] = '1'
        env.setdefault('HF_HOME', r'C:\Users\pc\AppData\Local\venvs\minecraft-agent-local-hf')
        env.setdefault('HF_HUB_OFFLINE', '1')
        env['MC_SCORE_BATCH_SIZE'] = str(self.args.score_batch)
        env['MC_GRAD_BATCH_SIZE'] = str(self.args.grad_batch)
        env['MC_PAUSE_FILE'] = str(pause_file)
        cmd = [sys.executable, '-X', 'utf8', str(self.root / 'scripts/train_rl.py'),
               '--config', str((self.control / 'config_used.json').resolve()),
               '--updates', str(self.target_updates)]
        if resume_dir:
            cmd += ['--resume', str(Path(resume_dir).resolve())]
        log_path = self.control / f'attempt_{self.attempt}.log'
        self.emit('spawn_attempt', attempt=self.attempt, resume=resume_dir, cmd=cmd)
        with log_path.open('ab') as log:
            self.child = subprocess.Popen(cmd, cwd=self.root, env=env,
                                          stdout=log, stderr=subprocess.STDOUT,
                                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        self.run_dir = None
        self.metrics_offset = 0
        self.last_progress = time.monotonic()
        self.stall_reported = False
        self.pause_grace_deadline = None
        self.state = 'RUNNING'

    def check_exit(self):
        code = self.child.poll()
        if code is None:
            return False
        self.exit_code = code
        pause_state = (self.run_dir / 'pause_state.json') if self.run_dir else None
        paused = bool(pause_state and pause_state.exists())
        reached = self.updates_seen and max(self.updates_seen) >= self.target_updates
        self.emit('child_exit', code=code, paused=paused,
                  last_update=max(self.updates_seen) if self.updates_seen else None,
                  target=self.target_updates)
        if paused:
            self.state = 'PAUSED'
            self.final_status = json.loads(pause_state.read_text())
            return True
        if reached and code == 0:
            self.state = 'COMPLETED'
            return True
        if self.args.auto_resume_attempts and self.attempt < self.args.auto_resume_attempts:
            resume_dir = self.latest_resume_checkpoint()
            if resume_dir:
                self.state = 'CRASHED_RECOVERING'
                self.emit('auto_resume', from_checkpoint=str(resume_dir), exit_code=code)
                self.spawn_child(resume_dir=str(resume_dir))
                return False
        self.state = 'FAILED'
        return True

    def run(self):
        self.emit('supervisor_start', python=sys.executable, hostname=socket.gethostname(),
                  protected=self.protected_before)
        resume = self.args.resume
        self.spawn_child(resume_dir=resume)
        try:
            while True:
                self.gpu_sample()
                self.discover_run_dir()
                self.parse_metrics()
                self.scan_checkpoints()
                if time.monotonic() - self.last_protected_check > 600:
                    self.check_protected()
                    self.last_protected_check = time.monotonic()
                alive = self.child.poll() is None
                if alive and time.monotonic() - self.last_progress > self.args.stall_seconds:
                    if not self.stall_reported:
                        self.stall_reported = True
                        self.emit('stall_detected', seconds=self.args.stall_seconds,
                                  last_update=max(self.updates_seen) if self.updates_seen else None)
                        self.request_pause(f'no training progress for {self.args.stall_seconds}s')
                if self.state == 'PAUSE_REQUESTED' and alive and self.pause_grace_deadline \
                        and time.monotonic() > self.pause_grace_deadline:
                    self.emit('pause_grace_expired', attempt=self.attempt)
                    if self.args.kill_on_pause_timeout:
                        self.child.terminate()
                if not alive:
                    if self.check_exit():
                        break
                self.write_status()
                time.sleep(self.args.interval)
        except KeyboardInterrupt:
            self.emit('supervisor_interrupted')
            if self.child.poll() is None:
                self.request_pause('supervisor interrupted')
            self.state = 'INTERRUPTED'
        except Exception:  # noqa: BLE001 - persist any supervisor failure
            (self.control / 'supervisor_failure.log').write_text(traceback.format_exc())
            self.emit('supervisor_exception', traceback=traceback.format_exc())
            self.state = 'SUPERVISOR_FAILED'
            try:
                if self.child.poll() is None:
                    self.request_pause('supervisor internal failure')
            except Exception:  # noqa: BLE001
                pass
        finally:
            summary = self.write_status({'final_state': self.state,
                                         'final_exit_code': self.exit_code,
                                         'metrics_rows': self.metrics_rows,
                                         'optimizer_updates': self.signal_groups,
                                         })
            summary['protected_changed_at_end'] = {
                path: sha256(self.root / path) != expected
                for path, expected in self.protected_before.items()}
            (self.control / 'final_summary.json').write_text(
                json.dumps(summary, ensure_ascii=False, indent=2))
            self.emit('supervisor_stop', state=self.state)
            for handle in (self.events, self.log_handle, self.gpu_file, self.met_file, self.checkpoint_log):
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass
        return 0 if self.state == 'COMPLETED' else 2 if self.state == 'PAUSED' else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--supervisor-root', default='outputs/supervisor')
    parser.add_argument('--checkpoint-every', type=int, default=10,
                        help='Operational override; 0 keeps the config value')
    parser.add_argument('--interval', type=float, default=15.0)
    parser.add_argument('--stall-seconds', type=float, default=1800.0)
    parser.add_argument('--pause-grace-seconds', type=float, default=900.0)
    parser.add_argument('--auto-resume-attempts', type=int, default=3)
    parser.add_argument('--score-batch', type=int, default=1)
    parser.add_argument('--grad-batch', type=int, default=1)
    parser.add_argument('--no-pause', action='store_true')
    parser.add_argument('--kill-on-pause-timeout', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    supervisor = Supervisor(args)
    sys.exit(supervisor.run())


if __name__ == '__main__':
    main()
