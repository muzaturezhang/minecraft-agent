"""Atomic checkpoint publication and strict verification.

Checkpoint directories are written to a hidden staging directory and published
with a single same-volume directory rename. A manifest committed with the
checkpoint binds the update number, configuration and source/data hashes to the
exact bytes of every required file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = 'checkpoint_manifest.json'
REQUIRED_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'training_state.pt')
STATE_KEYS = ('optimizer', 'update', 'best_success', 'config', 'python_rng', 'torch_rng',
              'cuda_rng', 'zero_signal', 'no_success', 'seen_scene_ids', 'source_sha256')
FORMAT_VERSION = 1
CHECKPOINT_NAME = re.compile(r'^(checkpoint|best|checkpoint_pause)_(\d+)$')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def config_sha256(cfg):
    return hashlib.sha256(canonical_json(cfg).encode('utf-8')).hexdigest()


def _manifest_body_digest(manifest):
    body = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    return hashlib.sha256(canonical_json(body).encode('utf-8')).hexdigest()


def file_digests(directory):
    digests = {}
    for name in REQUIRED_FILES:
        path = Path(directory) / name
        digests[name] = {'sha256': sha256_file(path), 'bytes': path.stat().st_size}
    return digests


def build_manifest(directory, name, update, cfg, source_sha256):
    manifest = {
        'format_version': FORMAT_VERSION,
        'name': name,
        'update': int(update),
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_sha256': config_sha256(cfg),
        'source_sha256': source_sha256,
        'files': file_digests(directory),
    }
    manifest['manifest_sha256'] = _manifest_body_digest(manifest)
    return manifest


def write_manifest(directory, manifest):
    target = Path(directory) / MANIFEST_NAME
    tmp = target.with_name(target.name + '.tmp')
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, target)


def publish_checkpoint(run, name, writer):
    """Write a checkpoint via staging + atomic rename; never expose partial dirs."""
    if not CHECKPOINT_NAME.match(name):
        raise ValueError(f'Unsafe checkpoint name: {name}')
    run = Path(run)
    final = run / name
    if final.exists():
        raise FileExistsError(f'Checkpoint already exists: {final}')
    staging = run / f'.{name}.writing-{os.getpid()}'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        writer(staging)
        for required in REQUIRED_FILES:
            if not (staging / required).is_file():
                raise FileNotFoundError(f'writer did not produce {required}')
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def _verify_name(name):
    match = CHECKPOINT_NAME.match(name)
    if not match:
        return None, f'invalid checkpoint directory name: {name}'
    return int(match.group(2)), None


def verify_checkpoint(directory, cfg=None):
    """Strictly verify a published checkpoint. Returns an info dict with errors."""
    import torch
    directory = Path(directory)
    errors = []
    info = {'path': str(directory), 'valid': False, 'errors': errors,
            'verified_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    if not directory.is_dir():
        errors.append('checkpoint directory missing')
        return info
    expected_update, name_error = _verify_name(directory.name)
    if name_error:
        errors.append(name_error)
    for required in REQUIRED_FILES:
        if not (directory / required).is_file():
            errors.append(f'missing {required}')
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        errors.append(f'missing {MANIFEST_NAME}')
    if errors:
        return info
    if any((directory / name).stat().st_size <= 0 for name in REQUIRED_FILES):
        errors.append('empty required file')
    manifest = None
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('format_version') != FORMAT_VERSION:
            errors.append(f"unsupported manifest format {manifest.get('format_version')!r}")
        if manifest.get('manifest_sha256') != _manifest_body_digest(manifest):
            errors.append('manifest self-hash mismatch')
        if manifest.get('name') != directory.name:
            errors.append('manifest name does not match directory')
        if expected_update is not None and manifest.get('update') != expected_update:
            errors.append('manifest update does not match directory name')
        files = manifest.get('files') or {}
        actual = file_digests(directory)
        for name in REQUIRED_FILES:
            recorded = files.get(name) or {}
            if recorded.get('sha256') != actual[name]['sha256']:
                errors.append(f'{name} sha256 differs from manifest')
            if recorded.get('bytes') != actual[name]['bytes']:
                errors.append(f'{name} byte size differs from manifest')
        info['manifest_sha256'] = sha256_file(manifest_path)
        info['files'] = actual
        info['adapter_sha256'] = actual['adapter_model.safetensors']['sha256']
        info['bytes'] = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
        info['config_sha256'] = manifest.get('config_sha256')
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f'manifest invalid: {type(exc).__name__}: {exc}')
        return info
    if cfg is not None and manifest.get('config_sha256') != config_sha256(cfg):
        errors.append('config hash differs from supervisor configuration')
    try:
        adapter_config = json.loads((directory / 'adapter_config.json').read_text(encoding='utf-8'))
        if not isinstance(adapter_config, dict) or not isinstance(adapter_config.get('r'), int) \
                or adapter_config.get('r') <= 0:
            errors.append('adapter_config.json missing positive LoRA rank r')
    except (OSError, ValueError) as exc:
        errors.append(f'adapter_config.json invalid: {type(exc).__name__}: {exc}')
    try:
        from safetensors import safe_open
        with safe_open(str(directory / 'adapter_model.safetensors'), framework='pt') as handle:
            tensor_names = list(handle.keys())
        if not tensor_names:
            errors.append('adapter safetensors contains no tensors')
        info['adapter_tensors'] = len(tensor_names)
    except Exception as exc:  # noqa: BLE001 - any parse failure invalidates the checkpoint
        errors.append(f'adapter safetensors unreadable: {type(exc).__name__}: {exc}')
    try:
        saved = torch.load(directory / 'training_state.pt', map_location='cpu', weights_only=True)
        for key in STATE_KEYS:
            if key not in saved:
                errors.append(f'training_state missing {key}')
        info['update'] = int(saved.get('update', -1))
        if expected_update is not None and info['update'] != expected_update:
            errors.append('training_state update does not match directory name')
        state_cfg = saved.get('config')
        if not isinstance(state_cfg, dict):
            errors.append('training_state config is not a dict')
        elif cfg is not None and state_cfg != cfg:
            errors.append('training_state config differs from supervisor configuration')
        elif manifest.get('config_sha256') != config_sha256(state_cfg):
            errors.append('training_state config hash differs from manifest')
        if saved.get('source_sha256') != manifest.get('source_sha256'):
            errors.append('source/data hash differs from manifest')
        info['source_sha256'] = saved.get('source_sha256')
        optimizer = saved.get('optimizer')
        if not isinstance(optimizer, dict) or not optimizer.get('state') \
                or not optimizer.get('param_groups'):
            errors.append('optimizer state incomplete')
        else:
            steps = []
            for state in optimizer['state'].values():
                if not isinstance(state, dict) or 'step' not in state:
                    errors.append('optimizer state entry missing step')
                    break
                steps.append(state['step'])
            info['optimizer_state_tensors'] = len(optimizer['state'])
            info['optimizer_param_groups'] = len(optimizer['param_groups'])
        scheduler = saved.get('scheduler')
        if scheduler is not None:
            if not isinstance(scheduler, dict) or not scheduler.get('param_groups'):
                errors.append('scheduler state incomplete')
            info['scheduler'] = 'present'
        else:
            info['scheduler'] = 'not_configured'
        python_rng = saved.get('python_rng')
        if not isinstance(python_rng, (tuple, list)) or len(python_rng) != 3:
            errors.append('python RNG state malformed')
        torch_rng = saved.get('torch_rng')
        if not isinstance(torch_rng, torch.Tensor) or torch_rng.numel() == 0:
            errors.append('torch RNG state malformed')
        cuda_rng = saved.get('cuda_rng')
        if not isinstance(cuda_rng, list) or any(not isinstance(x, torch.Tensor) for x in cuda_rng):
            errors.append('CUDA RNG state malformed')
        for key in ('best_success',):
            if not isinstance(saved.get(key), (int, float)):
                errors.append(f'training_state {key} malformed')
        for key in ('zero_signal', 'no_success'):
            if not isinstance(saved.get(key), int):
                errors.append(f'training_state {key} malformed')
        if not isinstance(saved.get('seen_scene_ids'), list):
            errors.append('training_state seen_scene_ids malformed')
        curriculum = saved.get('adaptive_curriculum')
        if curriculum is not None and not isinstance(curriculum, dict):
            errors.append('adaptive curriculum state malformed')
    except Exception as exc:  # noqa: BLE001 - any load failure invalidates the checkpoint
        errors.append(f'training_state load failed: {type(exc).__name__}: {exc}')
    info['valid'] = not errors
    return info


def verification_digest(info):
    return {
        'manifest_sha256': info.get('manifest_sha256'),
        'adapter_sha256': info.get('adapter_sha256'),
        'files': {name: entry.get('sha256') for name, entry in (info.get('files') or {}).items()},
        'update': info.get('update'),
    }


def verify_unchanged(directory, recorded, cfg=None):
    """Re-verify a previously verified checkpoint and detect post-verification changes."""
    info = verify_checkpoint(directory, cfg=cfg)
    errors = list(info['errors'])
    if recorded and verification_digest(info) != verification_digest(recorded):
        errors.append('checkpoint bytes changed after verification')
    info['errors'] = errors
    info['valid'] = not errors
    return info
