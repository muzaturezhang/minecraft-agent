#!/usr/bin/env python3
"""Independent training supervisor for the local RTX 4070 Ti SUPER.

Spawns the real RL training worker, samples GPU telemetry, extracts per-group
metrics, validates checkpoints, detects NaN/stall/crash conditions, requests a
safe group-boundary pause, and resumes from the latest verified checkpoint.

Protocol with the training worker (see src/rl/training.py):
  - The supervisor exports MC_PAUSE_FILE=<control>/pause.request.
  - At a group boundary the worker finishes validation/stop checks, writes
    checkpoint_pause_<U>, records pause_state.json in its run dir and exits 0.
  - Checkpoints are published atomically (hidden staging dir + rename) and carry
    a checkpoint_manifest.json binding update, config and data hashes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from rl.checkpointing import (CHECKPOINT_NAME, admit_resume, config_sha256,
                              run_artifact_hashes, sha256_file, verify_checkpoint,
                              verify_unchanged)
from rl.core import run_context

PROTECTED = [
    'models/rl_78/adapter_model.safetensors',
    'models/rl_78/adapter_config.json',
    'models/sft_warmup/adapter_model.safetensors',
    'models/sft_warmup/adapter_config.json',
    'data/datasets/multistep_v1/tasks.json',
    'data/datasets/multistep_v1/recipe_catalog.json',
    'data/datasets/multistep_v1/manifest.json',
    'data/datasets/multistep_v1/train.jsonl',
    'data/datasets/multistep_v1/valid.jsonl',
    'data/datasets/multistep_v1/test.jsonl',
    'data/datasets/recovery_v2/pool.json',
    'data/datasets/recovery_v2/manifest.json',
    'data/datasets/rl_curriculum_v2/pool.json',
    'data/datasets/rl_curriculum_v2/manifest.json',
]
METRIC_FIELDS = ['update', 'task_id', 'difficulty', 'loss', 'gradient_norm', 'signal_group',
                 'success_rate', 'mean_reward', 'schema_valid_rate', 'execution_valid_rate',
                 'mean_steps', 'seconds', 'rollout_seconds', 'scoring_seconds',
                 'backward_seconds', 'peak_cuda_bytes', 'generated_tokens',
                 'recovery_start', 'branch_episodes', 'mean_sampled_log_ratio']

STATE_TRANSITIONS = {
    'IDLE': {'READY'},
    'READY': {'RUNNING', 'CHECKPOINT_VERIFYING', 'FAILED'},
    'RUNNING': {'WARNING', 'PAUSE_REQUESTED', 'CHECKPOINT_VERIFYING', 'PAUSED',
                'COMPLETED', 'INCOMPLETE', 'FAILED'},
    'WARNING': {'RUNNING', 'PAUSE_REQUESTED', 'CHECKPOINT_VERIFYING',
                'COMPLETED', 'INCOMPLETE', 'FAILED'},
    'PAUSE_REQUESTED': {'PAUSED', 'RUNNING', 'WARNING', 'CHECKPOINT_VERIFYING',
                        'COMPLETED', 'INCOMPLETE', 'FAILED'},
    'PAUSED': {'RUNNING', 'CHECKPOINT_VERIFYING', 'FAILED'},
    'CHECKPOINT_VERIFYING': {'RECOVERY_READY', 'FAILED'},
    'RECOVERY_READY': {'AWAITING_USER_AUTHORIZATION', 'RUNNING', 'FAILED'},
    'AWAITING_USER_AUTHORIZATION': {'RUNNING', 'FAILED'},
    'COMPLETED': set(),
    'INCOMPLETE': set(),
    'FAILED': set(),
}
RUN_COMPLETE_SCHEMA_VERSION = 1


class StateTransitionError(RuntimeError):
    pass


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


sha256 = sha256_file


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


class MetricsTail:
    """Incremental JSONL reader that only consumes newline-terminated records.

    A partial trailing line left by a concurrent writer is never parsed or
    skipped: the offset stays before it until the rest of the line arrives.
    Complete but malformed lines are reported once and never reread. A shrunken
    file (truncation) resets the offset and is reported explicitly.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0

    def read(self):
        rows, errors = [], []
        try:
            size = self.path.stat().st_size
        except OSError:
            return rows, errors
        if size < self.offset:
            errors.append({'event': 'metrics_truncated',
                           'previous_offset': self.offset, 'size': size})
            self.offset = 0
        try:
            handle = self.path.open('rb')
        except OSError:
            return rows, errors
        with handle:
            handle.seek(self.offset)
            while True:
                raw = handle.readline()
                if not raw:
                    break
                if not raw.endswith(b'\n'):
                    break  # writer may still be appending this record
                new_offset = handle.tell()
                stripped = raw.strip()
                if not stripped:
                    self.offset = new_offset
                    continue
                try:
                    rows.append(json.loads(stripped.decode('utf-8')))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    errors.append({'event': 'metric_line_invalid', 'offset': new_offset,
                                   'error': f'{type(exc).__name__}: {exc}'})
                self.offset = new_offset
        return rows, errors


def read_complete_jsonl(path):
    """Read a JSONL file that must end with a flushed newline."""
    rows, errors = [], []
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return rows, [f'{path.name}: {type(exc).__name__}: {exc}']
    if data and not data.endswith(b'\n'):
        errors.append(f'{path.name}: last record is not flushed (missing newline)')
    for index, raw in enumerate(data.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw.decode('utf-8')))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f'{path.name}: invalid record on line {index}: {type(exc).__name__}')
    return rows, errors


def list_new_checkpoints(run_dir, seen):
    """Only final checkpoint directories are candidates; staging dirs are ignored."""
    found = []
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return found
    for directory in sorted(run_dir.iterdir()):
        if not directory.is_dir():
            continue
        name = directory.name
        if name in seen or not CHECKPOINT_NAME.match(name):
            continue
        seen.add(name)
        found.append(directory)
    return found


def validate_pause_state(run_dir, cfg, *, run_id=None, resume_update=None,
                         expected_source_sha256=None, expected_config_sha256=None,
                         expected_data_sha256=None, expected_actor_sha256=None,
                         expected_reference_sha256=None, expected_supervisor_sha256=None):
    run_dir = Path(run_dir)
    errors, details = [], {}
    marker = run_dir / 'pause_state.json'
    if not marker.is_file():
        return False, details, ['pause_state.json missing']
    try:
        state = json.loads(marker.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return False, details, [f'pause_state.json invalid: {type(exc).__name__}: {exc}']
    if not isinstance(state, dict):
        return False, details, ['pause_state.json root must be an object']
    update, name = state.get('update'), state.get('checkpoint')
    if type(update) is not int or not isinstance(name, str) or not name:
        errors.append('pause_state.json missing integer update or checkpoint name')
    else:
        details.update(update=update, checkpoint=name)
        directory = run_dir / name
        if not directory.is_dir():
            errors.append(f'pause checkpoint missing: {name}')
        else:
            info = verify_checkpoint(
                directory, cfg=cfg, expected_name=name, expected_update=update,
                expected_run_id=run_id, expected_config_sha256=expected_config_sha256,
                expected_source_sha256=expected_source_sha256,
                expected_data_sha256=expected_data_sha256,
                expected_actor_sha256=expected_actor_sha256,
                expected_reference_sha256=expected_reference_sha256,
                expected_supervisor_sha256=expected_supervisor_sha256)
            errors += info['errors']
            if info.get('update') != update:
                errors.append('pause checkpoint update differs from pause_state.json')
            details['verification'] = {
                'valid': info['valid'], 'update': info.get('update'),
                'manifest_sha256': info.get('manifest_sha256'),
                'adapter_sha256': info.get('adapter_sha256')}
        rows, row_errors = read_complete_jsonl(run_dir / 'metrics.jsonl')
        errors += row_errors
        updates = {r.get('update') for r in rows if type(r.get('update')) is int}
        start = (resume_update + 1) if isinstance(resume_update, int) else 1
        if not updates:
            errors.append('metrics log has no complete records before pause')
        else:
            if min(updates) != start:
                errors.append(f'metrics start at {min(updates)} but this attempt started at {start}')
            expected = set(range(start, update + 1))
            if not expected.issubset(updates):
                errors.append('metrics log misses groups before the pause update')
    details['errors'] = errors
    return not errors, details, errors


_MISSING = object()


def _strict_int(complete, name, errors):
    value = complete.get(name, _MISSING)
    if value is _MISSING:
        errors.append(f'run_complete.json missing {name}')
        return None
    if type(value) is not int:
        errors.append(f'run_complete.json {name} must be an integer')
        return None
    return value


def validate_completion(run_dir, target, cfg, updates_seen, *, coverage=None,
                        resume_update=None, run_id=None, supervisor_sha256=None,
                        expected_source_sha256=None, expected_config_sha256=None,
                        expected_data_sha256=None, expected_actor_sha256=None,
                        expected_reference_sha256=None, expected_supervisor_sha256=None):
    """A run only completes when the full plan and all artifact identities agree."""
    run_dir = Path(run_dir)
    errors, details = [], {}
    for required in ('config.json', 'run_context.json', 'run_complete.json',
                     'metrics.jsonl', 'rollouts.jsonl'):
        if not (run_dir / required).is_file():
            errors.append(f'missing {required}')
    expected_groups = set(range(1, target + 1))
    start = resume_update + 1 if isinstance(resume_update, int) else 1
    details['resume_update'] = resume_update
    details['expected_attempt_groups'] = [start, target]

    final = run_dir / f'checkpoint_{target}'
    info = {}
    if not final.is_dir():
        errors.append(f'missing final checkpoint checkpoint_{target}')
    else:
        info = verify_checkpoint(
            final, cfg=cfg, expected_name=f'checkpoint_{target}', expected_update=target,
            expected_run_id=run_id, expected_config_sha256=expected_config_sha256,
            expected_source_sha256=expected_source_sha256,
            expected_data_sha256=expected_data_sha256,
            expected_actor_sha256=expected_actor_sha256,
            expected_reference_sha256=expected_reference_sha256)
        errors += info['errors']
        if info.get('update') != target:
            errors.append('final checkpoint update differs from target')
        details['final_checkpoint'] = {
            'update': info.get('update'), 'valid': info['valid'],
            'manifest_sha256': info.get('manifest_sha256'),
            'adapter_sha256': info.get('adapter_sha256')}

    complete = _MISSING
    try:
        complete = json.loads((run_dir / 'run_complete.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        errors.append(f'run_complete.json invalid: {type(exc).__name__}: {exc}')
    if complete is not _MISSING and not isinstance(complete, dict):
        errors.append('run_complete.json root must be a JSON object')
        complete = _MISSING
    if isinstance(complete, dict):
        schema = complete.get('schema_version', _MISSING)
        if schema is _MISSING or type(schema) is not int or schema != RUN_COMPLETE_SCHEMA_VERSION:
            errors.append(f'run_complete.json schema_version must be {RUN_COMPLETE_SCHEMA_VERSION}')
        for name in ('completed_at', 'run_id', 'final_checkpoint',
                     'final_checkpoint_sha256', 'final_adapter_sha256',
                     'config_sha256', 'data_hash', 'supervisor_hash'):
            value = complete.get(name, _MISSING)
            if value is _MISSING:
                errors.append(f'run_complete.json missing {name}')
            elif not isinstance(value, str) or not value:
                errors.append(f'run_complete.json {name} must be a nonempty string')
        if 'resume_from' not in complete:
            errors.append('run_complete.json missing resume_from')
        elif complete['resume_from'] is not None and not isinstance(complete['resume_from'], str):
            errors.append('run_complete.json resume_from must be a string or null')
        for name in ('actor_hash', 'reference_hash'):
            if name not in complete:
                errors.append(f'run_complete.json missing {name}')
            elif complete[name] is not None and not isinstance(complete[name], str):
                errors.append(f'run_complete.json {name} must be a string or null')
        if not isinstance(complete.get('source_sha256'), dict):
            errors.append('run_complete.json source_sha256 must be an object')
        if _strict_int(complete, 'updates', errors) not in (None, target):
            errors.append('run_complete.json updates differs from target')
        total = _strict_int(complete, 'total_groups', errors)
        if total not in (None, target):
            errors.append('run_complete.json total_groups differs from the plan')
        resume_start = _strict_int(complete, 'resume_start_group', errors)
        if resume_start is not None:
            if resume_start != start:
                errors.append(f'run_complete.json resume_start_group {resume_start} != {start}')
            if resume_start < 1 or resume_start > target:
                errors.append('run_complete.json resume_start_group outside the plan')
        remaining = _strict_int(complete, 'remaining_groups', errors)
        if remaining is not None and remaining != target - start + 1:
            errors.append('run_complete.json remaining_groups mismatch')
        first_update = _strict_int(complete, 'first_update', errors)
        if first_update is not None and first_update != start:
            errors.append('run_complete.json first_update mismatch')
        last_update = _strict_int(complete, 'last_update', errors)
        if last_update is not None and last_update != target:
            errors.append('run_complete.json last_update differs from target')
        optimizer_steps = _strict_int(complete, 'optimizer_steps', errors)
        if optimizer_steps is not None and optimizer_steps < 0:
            errors.append('run_complete.json optimizer_steps must be nonnegative')
        resume_from_value = complete.get('resume_from', _MISSING)
        if resume_from_value is not _MISSING:
            if resume_from_value is None and start != 1:
                errors.append('run_complete.json claims no resume but starts after group 1')
            if resume_from_value is not None and start == 1:
                errors.append('run_complete.json claims a resume but starts at group 1')
        groups = complete.get('completed_groups', _MISSING)
        if groups is _MISSING:
            errors.append('run_complete.json missing completed_groups')
        elif not isinstance(groups, list) or any(type(v) is not int for v in groups):
            errors.append('run_complete.json completed_groups must be an integer list')
        elif len(groups) != target or set(groups) != expected_groups:
            errors.append('run_complete.json completed_groups does not cover the full plan')
        if complete.get('final_checkpoint') != f'checkpoint_{target}':
            errors.append('run_complete.json final_checkpoint mismatch')

        final_source = info.get('source_sha256')
        wanted_source = expected_source_sha256 if expected_source_sha256 is not None else final_source
        if not isinstance(wanted_source, dict):
            errors.append('expected source hash map unavailable')
        else:
            if isinstance(complete.get('source_sha256'), dict) and complete['source_sha256'] != wanted_source:
                errors.append('run_complete.json source hash differs from running assets')
            if isinstance(final_source, dict) and final_source != wanted_source:
                errors.append('final checkpoint source hash differs from running assets')
        wanted_config = expected_config_sha256 if expected_config_sha256 is not None else info.get('config_sha256')
        if not isinstance(wanted_config, str):
            errors.append('expected config hash unavailable')
        else:
            if complete.get('config_sha256') != wanted_config:
                errors.append('run_complete.json config hash differs from running assets')
            if info.get('config_sha256') != wanted_config:
                errors.append('final checkpoint config hash differs from running assets')
        wanted_data = expected_data_sha256 if expected_data_sha256 is not None else info.get('data_sha256')
        if not isinstance(wanted_data, str):
            errors.append('expected data hash unavailable')
        else:
            if complete.get('data_hash') != wanted_data:
                errors.append('run_complete.json data hash differs from running assets')
            if info.get('data_sha256') != wanted_data:
                errors.append('final checkpoint data hash differs from running assets')
        wanted_actor = expected_actor_sha256 if expected_actor_sha256 is not None else info.get('actor_sha256')
        if complete.get('actor_hash') != wanted_actor or info.get('actor_sha256') != wanted_actor:
            errors.append('actor hash differs from running assets or final checkpoint')
        wanted_reference = (expected_reference_sha256 if expected_reference_sha256 is not None
                            else info.get('reference_sha256'))
        if complete.get('reference_hash') != wanted_reference or info.get('reference_sha256') != wanted_reference:
            errors.append('reference hash differs from running assets or final checkpoint')
        wanted_supervisor = (expected_supervisor_sha256 if expected_supervisor_sha256 is not None
                             else supervisor_sha256 if supervisor_sha256 is not None
                             else info.get('supervisor_sha256'))
        if not isinstance(wanted_supervisor, str) or not wanted_supervisor:
            errors.append('supervisor certification hash unavailable')
        else:
            if complete.get('supervisor_hash') != wanted_supervisor:
                errors.append('run_complete.json supervisor hash mismatch')
            if info.get('supervisor_sha256') != wanted_supervisor:
                errors.append('final checkpoint supervisor hash mismatch')
        if run_id is not None and complete.get('run_id') != run_id:
            errors.append('run_complete.json run_id mismatch')
        if info.get('run_id') is not None and complete.get('run_id') != info.get('run_id'):
            errors.append('run_complete.json run_id differs from the final checkpoint')
        if run_id is not None and info.get('run_id') != run_id:
            errors.append('final checkpoint run_id mismatch')
        if optimizer_steps is not None and info.get('optimizer_steps') != optimizer_steps:
            errors.append('run_complete.json optimizer_steps differs from the final checkpoint')
        if complete.get('final_checkpoint_sha256') != info.get('manifest_sha256'):
            errors.append('run_complete.json final checkpoint hash mismatch')
        if complete.get('final_adapter_sha256') != info.get('adapter_sha256'):
            errors.append('run_complete.json final adapter hash mismatch')
        details.update(total_groups=total, completed_groups=groups,
                       run_id=complete.get('run_id'), resume_from=complete.get('resume_from'))

    metrics_rows, metric_errors = read_complete_jsonl(run_dir / 'metrics.jsonl')
    errors += metric_errors
    updates = [r.get('update') for r in metrics_rows if type(r.get('update')) is int]
    if not updates:
        errors.append('metrics log has no complete records')
    else:
        expected_updates = list(range(start, target + 1))
        if len(updates) != len(expected_updates) or set(updates) != set(expected_updates):
            errors.append(f'metrics updates must be exactly {start}..{target}')
        if len(updates) != len(set(updates)):
            errors.append('metrics contains duplicate updates')
        details.update(metrics_first_update=min(updates), metrics_rows=len(metrics_rows))
    rollout_rows, rollout_errors = read_complete_jsonl(run_dir / 'rollouts.jsonl')
    errors += rollout_errors
    rollout_updates = [r.get('update') for r in rollout_rows if type(r.get('update')) is int]
    expected_updates = list(range(start, target + 1))
    if len(rollout_updates) != len(expected_updates) or set(rollout_updates) != set(expected_updates):
        errors.append(f'rollouts updates must be exactly {start}..{target}')
    if isinstance(complete, dict):
        if complete.get('metrics_rows') != len(metrics_rows):
            errors.append('run_complete.json metrics_rows differs from metrics.jsonl')
        if complete.get('rollouts_rows') != len(rollout_rows):
            errors.append('run_complete.json rollouts_rows differs from rollouts.jsonl')
    if coverage is not None:
        covered = set(coverage)
        if covered != expected_groups:
            errors.append(f'verified coverage does not equal the plan: missing {sorted(expected_groups - covered)[:5]}')
        details['verified_coverage'] = sorted(covered)
    else:
        missing = sorted(expected_groups - set(updates_seen))
        if missing:
            errors.append(f'supervisor did not observe updates {missing[:5]}')
    details['errors'] = errors
    return not errors, details, errors


def supervisor_exit_code(state, recovery_rejected=False):
    if recovery_rejected:
        return 4
    return 0 if state == 'COMPLETED' else 2 if state == 'PAUSED' else 3


def classify_exit(*, code, pause_ok, complete_ok, failure_present, attempts_left, resume_available):
    """Pure exit-state decision used by Supervisor.check_exit."""
    if code == 0 and pause_ok:
        return 'PAUSED'
    if code == 0 and complete_ok:
        return 'COMPLETED'
    if code == 0:
        return 'INCOMPLETE'
    if failure_present:
        return 'FAILED'
    if attempts_left and resume_available:
        return 'RECOVER'
    return 'FAILED'


def git_output(root, *args):
    try:
        return subprocess.check_output(['git', *args], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_supervisor_identity(control, root, config_path):
    """Record the exact code/config identity before the worker starts."""
    control, root = Path(control), Path(root)
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    # --untracked-files=all overrides status.showUntrackedFiles=no so an
    # untracked-only dirty tree cannot be reported as a clean commit.
    status = git_output(root, 'status', '--porcelain', '--untracked-files=all')
    show_untracked = git_output(root, 'config', '--get', 'status.showUntrackedFiles')
    identity = {
        'recorded_at': now(),
        'root': str(root),
        'git_available': status is not None,
        'git_head': git_output(root, 'rev-parse', 'HEAD'),
        'git_branch': git_output(root, 'rev-parse', '--abbrev-ref', 'HEAD'),
        'git_dirty': None if status is None else bool(status),
        'git_status_porcelain': status,
        'git_status_command': 'git status --porcelain --untracked-files=all',
        'git_status_show_untracked_config': show_untracked,
        'git_tracked_changes': None,
        'git_staged_changes': None,
        'supervisor_path': str(Path(__file__).resolve()),
        'supervisor_sha256': sha256(Path(__file__).resolve()),
        'config_path': str(config_file),
        'config_sha256': sha256(config_file),
        'config_used_sha256': sha256(control / 'config_used.json'),
        'python_version': sys.version.split()[0],
        'python_executable': sys.executable,
        'os_platform': platform.platform(),
        'workspace_patch_sha256': None,
        'untracked_files': [],
    }
    try:
        import torch
        identity['torch_version'] = torch.__version__
        identity['cuda_version'] = torch.version.cuda
        identity['cuda_available'] = torch.cuda.is_available()
    except Exception as exc:  # noqa: BLE001 - identity must still be recorded
        identity['torch_error'] = f'{type(exc).__name__}: {exc}'
    tracked = subprocess.run(['git', 'diff', 'HEAD', '--quiet'], cwd=root, capture_output=True)
    staged = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=root, capture_output=True)
    identity['git_tracked_changes'] = tracked.returncode == 1
    identity['git_staged_changes'] = staged.returncode == 1
    if status is None:
        identity['git_dirty'] = None
    elif status:
        identity['git_dirty'] = True
    else:
        identity['git_dirty'] = bool(identity['git_tracked_changes'] or identity['git_staged_changes'])
    if status or identity['git_tracked_changes'] or identity['git_staged_changes']:
        diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=root, capture_output=True)
        patch = control / 'workspace_changes.patch'
        patch.write_bytes(diff.stdout)
        identity['workspace_patch_sha256'] = sha256(patch)
        identity['workspace_patch_bytes'] = len(diff.stdout)
    if status:
        untracked = git_output(root, 'ls-files', '--others', '--exclude-standard')
        identity['untracked_files'] = untracked.splitlines() if untracked else []
    target = control / 'supervisor_identity.json'
    tmp = target.with_name(target.name + '.tmp')
    tmp.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, target)
    return identity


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
        self.identity = write_supervisor_identity(self.control, self.root, args.config)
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
        self.protected_before = {}
        self.protected_missing = []
        for path in PROTECTED:
            candidate = self.root / path
            if candidate.is_file():
                self.protected_before[path] = sha256(candidate)
            else:
                self.protected_missing.append(path)
        self.state = 'IDLE'
        self.attempt = 0
        self.child = None
        self.run_dir = None
        self.metrics_tail = None
        self.metrics_rows = 0
        self.updates_seen = set()
        self.checkpoints_seen = set()
        self.valid_checkpoints = []
        self.checkpoint_infos = {}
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
        self.run_id = None
        self.attempts = []
        self.historical_prefix = 0
        self.recovery_rejected = False
        self.manual_authorization = False
        self.expected_context_error = None
        self.expected_source_sha256 = None
        self.expected_config_sha256 = None
        self.expected_data_sha256 = None
        self.expected_actor_sha256 = None
        self.expected_reference_sha256 = None
        try:
            context = run_context(self.cfg)
            self.expected_source_sha256 = context['sha256']
            self.expected_config_sha256 = config_sha256(self.cfg)
            hashes = run_artifact_hashes(self.cfg, self.expected_source_sha256)
            self.expected_data_sha256 = hashes['data_sha256']
            self.expected_actor_sha256 = hashes['actor_sha256']
            self.expected_reference_sha256 = hashes['reference_sha256']
        except Exception as exc:  # noqa: BLE001 - fail closed before spawning
            self.expected_context_error = f'{type(exc).__name__}: {exc}'
        self.set_state('READY', 'supervisor initialized',
                       git_dirty=self.identity.get('git_dirty'))
        if self.expected_context_error:
            self.emit('run_context_invalid', error=self.expected_context_error)

    def set_state(self, target, reason, **fields):
        if target == self.state:
            return
        if target not in STATE_TRANSITIONS.get(self.state, set()):
            raise StateTransitionError(f'{self.state} -> {target} is not allowed')
        if self.state == 'PAUSED' and target == 'RUNNING' and not fields.get('manual_authorization'):
            raise StateTransitionError('PAUSED requires explicit user authorization before RUNNING')
        previous = self.state
        self.state = target
        self.emit('state_transition', from_state=previous, to_state=target,
                  reason=reason, **fields)

    def effective_coverage(self):
        coverage = set(range(1, self.historical_prefix + 1)) if self.historical_prefix else set()
        for record in self.attempts:
            resume_update = record.get('resume_update')
            if isinstance(resume_update, int):
                # A resume explicitly discards everything after the parent update.
                coverage = {u for u in coverage if u <= resume_update}
                coverage |= set(range(1, resume_update + 1))
            coverage |= set(record.get('observed') or ())
        return coverage

    def emit(self, event, **fields):
        record = {'time': now(), 'event': event, **fields}
        self.events.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.events.flush()
        self.log(f'[{event}] ' + json.dumps(fields, ensure_ascii=False, default=str))

    def log(self, message):
        self.log_handle.write(f'{now()} {message}\n')
        self.log_handle.flush()

    def write_status(self, extra=None):
        coverage = self.effective_coverage()
        status = {
            'state': self.state,
            'name': self.args.name,
            'config': str(self.args.config),
            'target_updates': self.target_updates,
            'completed_updates': len(coverage),
            'completed_groups': sorted(coverage),
            'last_update': max(coverage) if coverage else None,
            'run_id': self.run_id,
            'run_dir': str(self.run_dir) if self.run_dir else None,
            'attempt': self.attempt,
            'attempts': [{k: (sorted(v) if isinstance(v, set) else v)
                          for k, v in record.items()} for record in self.attempts],
            'child_pid': self.child.pid if self.child and self.child.poll() is None else None,
            'last_metric_at': self.last_metric_at,
            'seconds_since_progress': round(time.monotonic() - self.last_progress, 1),
            'median_group_seconds': sorted(self.group_seconds)[len(self.group_seconds)//2] if self.group_seconds else None,
            'latest_valid_checkpoint': self.valid_checkpoints[-1] if self.valid_checkpoints else None,
            'control_dir': str(self.control),
            'supervisor_sha256': self.identity.get('supervisor_sha256'),
            'git_head': self.identity.get('git_head'),
            'git_dirty': self.identity.get('git_dirty'),
            'identity_file': str(self.control / 'supervisor_identity.json'),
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
                    self.metrics_tail = MetricsTail(candidate / 'metrics.jsonl')
                    self.emit('run_dir', run_dir=str(self.run_dir))
                    return

    def parse_metrics(self):
        if self.run_dir is None:
            return
        mfile = self.run_dir / 'metrics.jsonl'
        if not mfile.exists():
            return
        if self.metrics_tail is None or self.metrics_tail.path != mfile:
            self.metrics_tail = MetricsTail(mfile)
        rows, errors = self.metrics_tail.read()
        for error in errors:
            fields = dict(error)
            event = fields.pop('event')
            self.emit(event, **fields)
        for row in rows:
            self.record_metric(row)

    def record_metric(self, row):
        self.metrics_rows += 1
        update = row.get('update')
        if type(update) is not int:
            update = self.metrics_rows
        self.updates_seen.add(update)
        if self.attempts:
            self.attempts[-1]['observed'].add(update)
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

    def checkpoint_expectations(self):
        return {'cfg': self.cfg,
                'expected_run_id': self.run_id,
                'expected_config_sha256': self.expected_config_sha256,
                'expected_source_sha256': self.expected_source_sha256,
                'expected_data_sha256': self.expected_data_sha256,
                'expected_actor_sha256': self.expected_actor_sha256,
                'expected_reference_sha256': self.expected_reference_sha256,
                'expected_supervisor_sha256': self.identity.get('supervisor_sha256')}

    def scan_checkpoints(self):
        if not self.run_dir:
            return
        for directory in list_new_checkpoints(self.run_dir, self.checkpoints_seen):
            info = verify_checkpoint(directory, **self.checkpoint_expectations())
            info['attempt'] = self.attempt
            self.checkpoint_log.write(json.dumps(info, ensure_ascii=False) + '\n')
            self.checkpoint_log.flush()
            if info['valid']:
                path = str(directory)
                self.valid_checkpoints.append(path)
                self.checkpoint_infos[path] = info
                self.emit('checkpoint_verified', path=path, update=info.get('update'),
                          manifest_sha256=info.get('manifest_sha256'),
                          adapter_sha256=info.get('adapter_sha256'))
            else:
                self.emit('checkpoint_invalid', path=str(directory), errors=info['errors'])
                if 'checkpoint_pause_' not in directory.name:
                    self.request_pause(f'invalid checkpoint {directory.name}')

    def request_pause(self, reason):
        if self.args.no_pause:
            self.emit('pause_suppressed', reason=reason)
            return
        request = self.control / 'pause.request'
        if request.exists():
            return
        request.write_text(json.dumps({'requested_at': now(), 'reason': reason,
                                       'id': uuid.uuid4().hex}, ensure_ascii=False))
        try:
            self.set_state('PAUSE_REQUESTED', reason=reason)
        except StateTransitionError:
            self.emit('pause_request_ignored', reason=reason, state=self.state)
            return
        self.pause_grace_deadline = time.monotonic() + self.args.pause_grace_seconds
        self.emit('pause_requested', reason=reason)

    def check_protected(self):
        changed = []
        for path, expected in self.protected_before.items():
            try:
                current = sha256(self.root / path)
            except OSError as exc:
                changed.append({'path': path, 'before': expected, 'after': None,
                                'error': f'{type(exc).__name__}: {exc}'})
                continue
            if current != expected:
                changed.append({'path': path, 'before': expected, 'after': current})
        if changed:
            self.emit('protected_asset_changed', changes=changed)
            self.request_pause('protected model/data file changed on disk')

    def latest_resume_checkpoint(self):
        best = None
        for path in list(self.valid_checkpoints):
            directory = Path(path)
            recorded = self.checkpoint_infos.get(path)
            if not directory.is_dir():
                self.emit('checkpoint_revalidation_failed', path=path,
                          errors=['checkpoint directory disappeared'])
                self.valid_checkpoints.remove(path)
                self.checkpoint_infos.pop(path, None)
                continue
            info = verify_unchanged(directory, recorded, **self.checkpoint_expectations())
            if not info['valid']:
                self.emit('checkpoint_revalidation_failed', path=path, errors=info['errors'])
                self.valid_checkpoints.remove(path)
                self.checkpoint_infos.pop(path, None)
                continue
            update = info.get('update')
            if not isinstance(update, int):
                continue
            if best is None or update > best[0]:
                best = (update, directory)
        if best and best[0] >= self.target_updates:
            return None
        return best[1] if best else None

    def reject_recovery(self, source, errors, stages=None):
        """Fail closed before any training subprocess exists."""
        self.recovery_rejected = True
        self.final_status = {'recovery_rejected': {
            'source': source, 'errors': list(errors)[:20], 'stages': stages or []}}
        self.emit('recovery_rejected', source=source, errors=list(errors)[:20],
                  stages=stages or [], child_started=False)
        try:
            self.set_state('FAILED', 'checkpoint recovery rejected', source=source)
        except StateTransitionError:
            self.state = 'FAILED'
        return False

    def spawn_child(self, resume_dir=None, authorization='fresh'):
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
        source = str(resume_dir) if resume_dir else None
        resume_update = None
        if self.expected_context_error:
            return self.reject_recovery(source or 'fresh-start',
                                        [f'run context unavailable: {self.expected_context_error}'])
        if resume_dir:
            try:
                self.set_state('CHECKPOINT_VERIFYING', f'{authorization} resume admission',
                               source=source)
            except StateTransitionError as exc:
                return self.reject_recovery(source, [str(exc)])
            admission = admit_resume(
                resume_dir, cfg=self.cfg, expected_run_id=self.run_id,
                expected_config_sha256=self.expected_config_sha256,
                expected_source_sha256=self.expected_source_sha256,
                expected_data_sha256=self.expected_data_sha256,
                expected_actor_sha256=self.expected_actor_sha256,
                expected_reference_sha256=self.expected_reference_sha256,
                expected_supervisor_sha256=self.identity.get('supervisor_sha256'),
                create_snapshot=True,
                snapshot_parent=self.control / 'recovery_snapshots')
            if not admission.ok:
                return self.reject_recovery(source, admission.errors, admission.stages)
            resume_update = admission.info.get('update')
            if not isinstance(resume_update, int):
                return self.reject_recovery(source, ['checkpoint update is not an integer'],
                                            admission.stages)
            if resume_update >= self.target_updates:
                return self.reject_recovery(
                    source, [f'checkpoint update {resume_update} already reached target '
                             f'{self.target_updates}; terminal state requires run_complete.json'],
                    admission.stages)
            if self.run_id is None:
                self.run_id = admission.run_id
                self.emit('run_id_adopted', run_id=self.run_id, source=source)
            elif self.run_id != admission.run_id:
                return self.reject_recovery(
                    source, [f'checkpoint run_id {admission.run_id} differs from {self.run_id}'],
                    admission.stages)
            if not self.attempts:
                self.historical_prefix = resume_update
            try:
                self.set_state('RECOVERY_READY', 'checkpoint and artifacts verified',
                               source=source, update=resume_update,
                               admission_stages=admission.stages,
                               snapshot=admission.snapshot_dir)
                if authorization == 'cli':
                    self.set_state('AWAITING_USER_AUTHORIZATION',
                                   'manual --resume requires an explicit transition')
                    self.manual_authorization = True
                    self.set_state('RUNNING', 'manual --resume authorized by CLI flag',
                                   manual_authorization=True)
                else:
                    self.set_state('RUNNING', 'automatic crash recovery authorized',
                                   authorization='automatic_crash_recovery')
            except StateTransitionError as exc:
                return self.reject_recovery(source, [str(exc)], admission.stages)
            self.emit('recovery_admitted', source=source, snapshot=admission.snapshot_dir,
                      update=resume_update, start_group=resume_update + 1,
                      manifest_sha256=admission.info.get('manifest_sha256'),
                      admission_stages=admission.stages)
            cmd_resume = admission.snapshot_dir
        else:
            if self.run_id is None:
                self.run_id = uuid.uuid4().hex
            try:
                self.set_state('RUNNING', 'fresh training start', authorization=authorization)
            except StateTransitionError as exc:
                return self.reject_recovery('fresh-start', [str(exc)])
            cmd_resume = None
        start_group = resume_update + 1 if isinstance(resume_update, int) else 1
        self.attempts.append({'attempt': self.attempt, 'authorization': authorization,
                              'resume_source': source,
                              'resume_update': resume_update,
                              'start_group': start_group,
                              'observed': set()})
        env['MC_RUN_ID'] = self.run_id
        env['MC_SUPERVISOR_SHA256'] = self.identity['supervisor_sha256']
        cmd = [sys.executable, '-X', 'utf8', str(self.root / 'scripts/train_rl.py'),
               '--config', str((self.control / 'config_used.json').resolve()),
               '--updates', str(self.target_updates)]
        if cmd_resume:
            cmd += ['--resume', str(Path(cmd_resume).resolve())]
        log_path = self.control / f'attempt_{self.attempt}.log'
        self.emit('spawn_attempt', attempt=self.attempt, resume_source=source,
                  resume_snapshot=cmd_resume, authorization=authorization,
                  start_group=start_group, run_id=self.run_id, cmd=cmd)
        try:
            with log_path.open('ab') as log:
                self.child = subprocess.Popen(
                    cmd, cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        except OSError as exc:
            self.emit('spawn_failed', error=f'{type(exc).__name__}: {exc}')
            try:
                self.set_state('FAILED', 'training subprocess could not start')
            except StateTransitionError:
                self.state = 'FAILED'
            return False
        self.run_dir = None
        self.metrics_tail = None
        self.last_progress = time.monotonic()
        self.stall_reported = False
        self.pause_grace_deadline = None
        return True

    def check_exit(self):
        code = self.child.poll()
        if code is None:
            return False
        self.exit_code = code
        pause_ok, pause_details, pause_errors = (False, {}, ['no run directory'])
        complete_ok, complete_details, complete_errors = (False, {}, ['no run directory'])
        failure_present, failure = False, None
        current = self.attempts[-1] if self.attempts else {}
        resume_update = current.get('resume_update')
        coverage = self.effective_coverage()
        if self.run_dir:
            pause_ok, pause_details, pause_errors = validate_pause_state(
                self.run_dir, self.cfg, run_id=self.run_id, resume_update=resume_update,
                expected_source_sha256=self.expected_source_sha256,
                expected_config_sha256=self.expected_config_sha256,
                expected_data_sha256=self.expected_data_sha256,
                expected_actor_sha256=self.expected_actor_sha256,
                expected_reference_sha256=self.expected_reference_sha256,
                expected_supervisor_sha256=self.identity.get('supervisor_sha256'))
            complete_ok, complete_details, complete_errors = validate_completion(
                self.run_dir, self.target_updates, self.cfg, self.updates_seen,
                coverage=coverage, resume_update=resume_update, run_id=self.run_id,
                supervisor_sha256=self.identity.get('supervisor_sha256'),
                expected_source_sha256=self.expected_source_sha256,
                expected_config_sha256=self.expected_config_sha256,
                expected_data_sha256=self.expected_data_sha256,
                expected_actor_sha256=self.expected_actor_sha256,
                expected_reference_sha256=self.expected_reference_sha256,
                expected_supervisor_sha256=self.identity.get('supervisor_sha256'))
            failure_path = self.run_dir / 'failure.json'
            failure_present = failure_path.is_file()
            if failure_present:
                try:
                    failure = json.loads(failure_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    failure = {'raw': 'unreadable failure.json'}
            if (self.run_dir / 'pause_state.json').exists() and pause_errors:
                self.emit('pause_state_invalid', errors=pause_errors[:10])
            if code == 0 and complete_errors:
                self.emit('completion_check_failed', errors=complete_errors[:10])
        pause_ok = bool(pause_ok and code == 0)
        complete_ok = bool(complete_ok and code == 0)
        self.emit('child_exit', code=code, paused=pause_ok, complete=complete_ok,
                  failure=failure, last_update=max(coverage) if coverage else None,
                  verified_coverage=sorted(coverage), target=self.target_updates)
        attempts_left = bool(self.args.auto_resume_attempts
                             and self.attempt < self.args.auto_resume_attempts)
        resume_dir = None
        if not failure_present and attempts_left and code != 0:
            resume_dir = self.latest_resume_checkpoint()
        decision = classify_exit(code=code, pause_ok=pause_ok, complete_ok=complete_ok,
                                 failure_present=failure_present, attempts_left=attempts_left,
                                 resume_available=resume_dir is not None)
        if decision == 'PAUSED':
            self.set_state('PAUSED', 'verified pause state', exit_code=code)
            self.final_status = {'pause': pause_details}
            return True
        if decision == 'COMPLETED':
            self.set_state('COMPLETED', 'verified terminal artifacts', exit_code=code,
                           run_id=self.run_id, coverage=sorted(coverage))
            self.final_status = {'completion': complete_details}
            return True
        if decision == 'RECOVER':
            self.emit('auto_resume', from_checkpoint=str(resume_dir), exit_code=code)
            if not self.spawn_child(resume_dir=str(resume_dir), authorization='auto'):
                return True
            return False
        if code == 0:
            self.set_state('INCOMPLETE', 'process exited zero without verified completion',
                           exit_code=code, errors=complete_errors[:5])
            self.final_status = {'completion_errors': complete_errors[:20],
                                 'pause_errors': pause_errors[:20]}
        else:
            self.set_state('FAILED', 'training process failed', exit_code=code)
            self.final_status = {'failure': failure} if failure else {
                'exit_code': code,
                'pause_errors': pause_errors[:20],
                'completion_errors': complete_errors[:20]}
        return True

    def run(self):
        self.emit('supervisor_start', python=sys.executable, hostname=socket.gethostname(),
                  protected=self.protected_before, protected_missing=self.protected_missing,
                  identity=self.identity, identity_path=str(self.control / 'supervisor_identity.json'),
                  state_machine=list(STATE_TRANSITIONS))
        resume = self.args.resume
        if not self.spawn_child(resume_dir=resume,
                                authorization='cli' if resume else 'fresh'):
            self.write_status()
            return 4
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
            if self.child is not None and self.child.poll() is None:
                self.request_pause('supervisor interrupted')
            try:
                self.set_state('FAILED', 'supervisor interrupted')
            except StateTransitionError:
                self.state = 'FAILED'
        except Exception:  # noqa: BLE001 - persist any supervisor failure
            (self.control / 'supervisor_failure.log').write_text(traceback.format_exc())
            self.emit('supervisor_exception', traceback=traceback.format_exc())
            try:
                if self.child is not None and self.child.poll() is None:
                    self.request_pause('supervisor internal failure')
            except Exception:  # noqa: BLE001
                pass
            try:
                self.set_state('FAILED', 'supervisor internal failure')
            except StateTransitionError:
                self.state = 'FAILED'
        finally:
            summary = self.write_status({'final_state': self.state,
                                         'final_exit_code': self.exit_code,
                                         'metrics_rows': self.metrics_rows,
                                         'optimizer_updates': self.signal_groups,
                                         'recovery_rejected': self.recovery_rejected,
                                         'final_status': self.final_status,
                                         })
            summary['protected_changed_at_end'] = {}
            for path, expected in self.protected_before.items():
                try:
                    summary['protected_changed_at_end'][path] = sha256(self.root / path) != expected
                except OSError as exc:
                    summary['protected_changed_at_end'][path] = f'missing: {type(exc).__name__}'
            (self.control / 'final_summary.json').write_text(
                json.dumps(summary, ensure_ascii=False, indent=2))
            self.emit('supervisor_stop', state=self.state)
            for handle in (self.events, self.log_handle, self.gpu_file, self.met_file, self.checkpoint_log):
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass
        return supervisor_exit_code(self.state, self.recovery_rejected)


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
