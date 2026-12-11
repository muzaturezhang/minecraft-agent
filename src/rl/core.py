"""Dependency-free configuration, curriculum, advantages and run provenance."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg['algorithm'] != 'episodic_rloo' or cfg['group_size'] < 2:
        raise ValueError('Use episodic_rloo with group_size >= 2')
    if cfg['generation']['temperature'] != 1.0:
        raise ValueError('On-policy RLOO requires untempered sampling in this implementation')
    if cfg['lora']['dropout'] != 0:
        raise ValueError('Policy rescoring requires dropout=0')
    if cfg['updates'] < 1 or cfg['loss_normalizer'] <= 0:
        raise ValueError('Invalid update count or fixed loss normalization')
    for key in ('updates', 'group_size', 'max_steps', 'abort_after_zero_signal_groups', 'checkpoint_every_updates'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['train_scene_limit'] < 0 or cfg['kl_beta'] < 0 or cfg['learning_rate'] <= 0:
        raise ValueError('Invalid scene limit, KL coefficient or learning rate')
    if cfg['validation']['every_updates'] < 1 or cfg['validation']['scene_limit'] < 1:
        raise ValueError('Validation cadence and scene limit must be positive')
    variant = cfg['validation'].get('instruction_variant', 0)
    if type(variant) is not int or variant not in range(3):
        raise ValueError('validation.instruction_variant must be 0, 1 or 2')
    if not cfg['curriculum'] or cfg['generation']['max_prompt_tokens'] < 1 or cfg['generation']['max_new_tokens'] < 1:
        raise ValueError('Missing curriculum or invalid context/generation length')
    if cfg['rewards']['success'] <= 0 or any(v < 0 for v in cfg['rewards'].values()):
        raise ValueError('Success reward must be positive; costs must be nonnegative')
    if cfg['dtype'] not in {'auto', 'bf16', 'fp32'}:
        raise ValueError('Supported dtypes: auto, bf16, fp32')
    if cfg.get('scene_sampling', 'with_replacement') not in {'with_replacement', 'shuffled_epoch'}:
        raise ValueError('Unsupported scene sampling strategy')
    if not 0 <= cfg.get('recovery_fraction', .5) <= 1:
        raise ValueError('Recovery fraction must be in [0, 1]')
    if cfg.get('credit_assignment', 'episode') not in {'episode', 'stepwise_branch', 'recovery_local'}:
        raise ValueError('Unsupported credit assignment')
    if cfg.get('credit_assignment') in {'stepwise_branch','recovery_local'}:
        if not cfg.get('batch_rollouts') or cfg.get('branch_weight', .5) < 0:
            raise ValueError('Stepwise branching requires batched rollout and nonnegative weight')
        if not 0 <= cfg.get('branch_max_prefix', 6) < cfg['max_steps']:
            raise ValueError('Branch prefix must leave action budget')
    return cfg


def advantages(returns):
    if len(returns) < 2 or not all(math.isfinite(x) for x in returns):
        raise ValueError('Need at least two finite returns')
    total = sum(returns)
    return [r - (total - r) / (len(returns) - 1) for r in returns]


def curriculum_pool(scenes, update, stages):
    stage = next((s for s in stages if update <= s['through_update']), stages[-1])
    return [s for s in scenes if s['metadata']['difficulty'] in stage['difficulties']]


def training_scene(scenes, update, cfg, rng):
    pool = curriculum_pool(scenes, update, cfg['curriculum'])
    if not pool:
        raise ValueError('Empty training scene pool')
    if cfg.get('scene_sampling', 'with_replacement') == 'with_replacement':
        return rng.choice(pool)
    # Update-indexed permutations make coverage deterministic across resume.
    epoch, offset = divmod(update - 1, len(pool))
    pool = sorted(pool, key=lambda s: s['task_id'])
    random.Random(cfg['seed'] + epoch).shuffle(pool)
    return pool[offset]


def stratified_subset(scenes, limit, rng):
    if not limit or limit >= len(scenes):
        return list(scenes)
    groups = {}
    for s in scenes:
        groups.setdefault((s['metadata']['difficulty'], s['metadata']['category']), []).append(s)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    while len(result) < limit:
        for key in sorted(groups):
            if groups[key] and len(result) < limit:
                result.append(groups[key].pop())
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_adapter_path(cfg):
    # Existing experiment configs used initial_adapter for the fixed reference.
    return cfg.get('reference_adapter', cfg.get('initial_adapter'))


def adapter_identities(cfg, adapter=None):
    """Resolve the training roles and verify each selected local adapter."""
    configured_actor = cfg.get('actor_adapter')
    actor = adapter or configured_actor
    reference = reference_adapter_path(cfg)
    if reference and not actor:
        raise ValueError('Set actor_adapter explicitly when using a reference adapter')

    identities = {}
    for role, path in (('actor', actor), ('reference', reference)):
        expected = cfg.get(f'{role}_adapter_sha256')
        if not path:
            if expected is not None:
                raise ValueError(f'{role} SHA256 requires an adapter path')
            identities[role] = None
            continue
        directory = (ROOT / path).resolve()
        if role == 'actor' and adapter and configured_actor:
            # Resume and evaluation can explicitly select another checkpoint.
            if directory != (ROOT / configured_actor).resolve():
                expected = None
        weights = directory / 'adapter_model.safetensors'
        if not weights.is_file():
            raise FileNotFoundError(f'{role} adapter weights not found: {weights}')
        actual = digest(weights)
        if expected is not None and actual != expected:
            raise ValueError(f'{role} adapter SHA256 mismatch: {weights} (expected {expected}, got {actual})')
        metadata = json.loads((directory / 'adapter_config.json').read_text(encoding='utf-8'))
        if metadata['base_model_name_or_path'] != cfg['model_name']:
            raise ValueError(f'{role} adapter base model mismatch: {directory}')
        if metadata.get('revision') and metadata['revision'] != cfg.get('model_revision'):
            raise ValueError(f'{role} adapter base revision mismatch: {directory}')
        identities[role] = {'adapter_path': str(directory), 'adapter_sha256': actual,
                            'expected_adapter_sha256': expected}
    return identities


def run_context(cfg):
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    files = [ROOT / cfg['tasks_path'], ROOT / cfg['recipes_path'], ROOT / 'src/dataset/world_model.py']
    files += sorted((ROOT / 'src/rl').glob('*.py'))
    files += [ROOT / f'scripts/{name}.py' for name in ('train_rl', 'evaluate_rl', 'preflight_rl')]
    files += [ROOT / 'configs/requirements_rl.txt']
    reference = reference_adapter_path(cfg)
    if reference:
        files += sorted(Path(reference).glob('adapter*'))
    if cfg.get('recovery_pool_path'):
        pool = ROOT / cfg['recovery_pool_path']
        files += [pool, pool.with_name('manifest.json')] if pool.with_name('manifest.json').is_file() else [pool]
    if cfg.get('adaptive_curriculum_path'):
        pool = ROOT / cfg['adaptive_curriculum_path']
        files += [pool, pool.with_name('manifest.json')] if pool.with_name('manifest.json').is_file() else [pool]
    dirty = git('status', '--porcelain')
    deployment_file = ROOT / 'DEPLOYMENT_CONTEXT.json'
    deployment = json.loads(deployment_file.read_text()) if deployment_file.is_file() else None
    return {'timestamp': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'hostname': socket.gethostname(), 'cwd': os.getcwd(), 'python': sys.executable,
            'platform': platform.platform(), 'git_commit': git('rev-parse', 'HEAD'),
            'git_dirty': bool(dirty) if dirty is not None else None,
            'sha256': {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p) for p in files}, 'config': cfg,
            'deployment_context': deployment}


def require_remote():
    expected = os.environ.get('MC_REMOTE_HOSTNAME')
    if not expected or expected != socket.gethostname():
        raise RuntimeError('Set MC_REMOTE_HOSTNAME to the verified training server hostname. '
                           'Model experiments must run on the designated remote server.')
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f'Run from the remote project root: {ROOT}')


def create_run(cfg, tag=None):
    parent = ROOT / cfg['output_root']
    stem = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H%M%S')
    if tag:
        stem += '_' + tag
    for n in range(100):
        path = parent / (stem if n == 0 else f'{stem}_r{n+1:02d}')
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError('Could not create independent output directory')
