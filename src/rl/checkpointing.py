"""Atomic checkpoint publication, strict verification and recovery admission.

A checkpoint is written to a hidden staging directory and published with one
same-volume directory rename. The manifest binds the update, run identity,
configuration, data version and optimizer step count to the exact bytes of the
adapter, adapter config and training state.

Every resume path (supervisor manual/auto, worker ``--resume``) goes through
``admit_resume``. It verifies a manifest-bound checkpoint and, by default,
creates a private snapshot that the worker loads from, so a file swapped after
verification cannot become the loaded weights.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = 'checkpoint_manifest.json'
REQUIRED_FILES = ('adapter_model.safetensors', 'adapter_config.json', 'training_state.pt')
STATE_KEYS = ('optimizer', 'update', 'best_success', 'config', 'python_rng', 'torch_rng',
              'cuda_rng', 'zero_signal', 'no_success', 'seen_scene_ids', 'source_sha256',
              'scheduler', 'run_id', 'optimizer_steps', 'actor_sha256', 'reference_sha256',
              'data_sha256', 'supervisor_sha256')
FORMAT_VERSION = 1
RUN_COMPLETE_SCHEMA_VERSION = 1
CHECKPOINT_NAME = re.compile(r'^(checkpoint|best|checkpoint_pause)_(\d+)$')
ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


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


def _relative_key(path, root=ROOT):
    path = Path(path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def data_paths(cfg, root=ROOT):
    """Return the versioned data files that must not change across a run."""
    paths = [cfg['tasks_path'], cfg['recipes_path']]
    for key in ('recovery_pool_path', 'adaptive_curriculum_path'):
        if cfg.get(key):
            paths.append(cfg[key])
            manifest = (Path(root) / cfg[key]).with_name('manifest.json')
            if manifest.is_file():
                paths.append(str(manifest.relative_to(root)))
    return sorted({_relative_key(p, root) for p in paths})


def data_sha256(cfg, source_sha256, root=ROOT):
    """Hash the data-version subset of a run-context source hash map."""
    if not isinstance(source_sha256, dict):
        raise TypeError('source hash map must be a dict')
    normalized = {_relative_key(k, root): v for k, v in source_sha256.items()}
    selected = {}
    missing = []
    for key in data_paths(cfg, root):
        if key in normalized:
            selected[key] = normalized[key]
        else:
            missing.append(key)
    if missing:
        raise KeyError(f'run context lacks data files: {missing}')
    return hashlib.sha256(canonical_json(selected).encode('utf-8')).hexdigest()


def adapter_weights_sha256(path, root=ROOT):
    if not path:
        return None
    directory = Path(path)
    if not directory.is_absolute():
        directory = Path(root) / directory
    weights = directory / 'adapter_model.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(f'adapter weights not found: {weights}')
    return sha256_file(weights)


def run_artifact_hashes(cfg, source_sha256, root=ROOT):
    """Hashes that identify the experiment start, independent of a checkpoint."""
    actor = adapter_weights_sha256(cfg.get('actor_adapter'), root)
    reference = adapter_weights_sha256(
        cfg.get('reference_adapter', cfg.get('initial_adapter')), root)
    expected_actor = cfg.get('actor_adapter_sha256')
    expected_reference = cfg.get('reference_adapter_sha256')
    if expected_actor is not None and actor != expected_actor:
        raise ValueError(f'actor adapter sha256 differs from configuration: {actor} != {expected_actor}')
    if expected_reference is not None and reference != expected_reference:
        raise ValueError('reference adapter sha256 differs from configuration')
    return {'actor_sha256': actor, 'reference_sha256': reference,
            'data_sha256': data_sha256(cfg, source_sha256, root)}


def _step_int(value):
    if isinstance(value, bool):
        raise TypeError('boolean optimizer step')
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f'optimizer step is not an integer: {type(value).__name__}')
    return value


def build_manifest(directory, name, update, cfg, source_sha256, *, run_id=None,
                   actor_sha256=None, reference_sha256=None, data_sha256=None,
                   supervisor_sha256=None, optimizer_steps=None):
    manifest = {
        'format_version': FORMAT_VERSION,
        'name': name,
        'update': int(update),
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_sha256': config_sha256(cfg),
        'source_sha256': source_sha256,
        'run_id': run_id,
        'actor_sha256': actor_sha256,
        'reference_sha256': reference_sha256,
        'data_sha256': data_sha256,
        'supervisor_sha256': supervisor_sha256,
        'optimizer_steps': optimizer_steps,
        'files': file_digests(directory),
    }
    manifest['manifest_sha256'] = _manifest_body_digest(manifest)
    return manifest


def write_manifest(directory, manifest):
    target = Path(directory) / MANIFEST_NAME
    tmp = target.with_name(target.name + '.tmp')
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, target)


def _manifest_and_files(directory, expected_name=None, expected_update=None):
    """Validate manifest self-consistency and file hashes.

    Returns (manifest, errors, info). Used both before publishing (R1) and as
    the first stages of full verification.
    """
    directory = Path(directory)
    errors = []
    info = {'path': str(directory), 'valid': False, 'errors': errors,
            'verified_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    if expected_name is None:
        expected_name = directory.name
    match = CHECKPOINT_NAME.match(expected_name)
    if not match:
        errors.append(f'invalid checkpoint name: {expected_name}')
        return None, errors, info
    name_update = int(match.group(2))
    if expected_update is not None and int(expected_update) != name_update:
        errors.append('expected update does not match checkpoint name')
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        errors.append(f'missing {MANIFEST_NAME}')
        return None, errors, info
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        errors.append(f'manifest invalid: {type(exc).__name__}: {exc}')
        return None, errors, info
    if not isinstance(manifest, dict):
        errors.append('manifest is not a JSON object')
        return None, errors, info
    info['manifest'] = manifest
    if manifest.get('format_version') != FORMAT_VERSION:
        errors.append(f"unsupported manifest format {manifest.get('format_version')!r}")
    if manifest.get('manifest_sha256') != _manifest_body_digest(manifest):
        errors.append('manifest self-hash mismatch')
    if manifest.get('name') != expected_name:
        errors.append('manifest name does not match checkpoint')
    if manifest.get('update') != name_update:
        errors.append('manifest update does not match checkpoint name')
    if not isinstance(manifest.get('run_id'), str) or not manifest.get('run_id'):
        errors.append('manifest run_id missing or not a string')
    if not isinstance(manifest.get('optimizer_steps'), int) or manifest.get('optimizer_steps') < 0:
        errors.append('manifest optimizer_steps missing or invalid')
    for key in ('actor_sha256', 'reference_sha256', 'supervisor_sha256'):
        if manifest.get(key) is not None and not isinstance(manifest.get(key), str):
            errors.append(f'manifest {key} must be a string or null')
    if not isinstance(manifest.get('data_sha256'), str) or not manifest.get('data_sha256'):
        errors.append('manifest data_sha256 missing')
    if not isinstance(manifest.get('source_sha256'), dict):
        errors.append('manifest source_sha256 must be an object')
    for required in REQUIRED_FILES:
        if not (directory / required).is_file():
            errors.append(f'missing {required}')
    if errors:
        return manifest, errors, info
    try:
        actual = file_digests(directory)
        files = manifest.get('files') or {}
        for name in REQUIRED_FILES:
            recorded = files.get(name) or {}
            if recorded.get('sha256') != actual[name]['sha256']:
                errors.append(f'{name} sha256 differs from manifest')
            if recorded.get('bytes') != actual[name]['bytes']:
                errors.append(f'{name} byte size differs from manifest')
        info['files'] = actual
        info['adapter_sha256'] = actual['adapter_model.safetensors']['sha256']
        info['bytes'] = sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())
        info['manifest_sha256'] = sha256_file(manifest_path)
        info['name'] = manifest.get('name')
        info['update'] = manifest.get('update')
        info['run_id'] = manifest.get('run_id')
        info['config_sha256'] = manifest.get('config_sha256')
        info['source_sha256'] = manifest.get('source_sha256')
        info['data_sha256'] = manifest.get('data_sha256')
        info['actor_sha256'] = manifest.get('actor_sha256')
        info['reference_sha256'] = manifest.get('reference_sha256')
        info['supervisor_sha256'] = manifest.get('supervisor_sha256')
        info['optimizer_steps'] = manifest.get('optimizer_steps')
    except OSError as exc:
        errors.append(f'checkpoint files unreadable: {type(exc).__name__}: {exc}')
    return manifest, errors, info


def publish_checkpoint(run, name, writer):
    """Write a checkpoint via staging + atomic rename; never expose partial dirs.

    The manifest is validated before the rename, so a writer that forgets the
    manifest (or binds wrong file hashes) cannot publish a final directory.
    """
    match = CHECKPOINT_NAME.match(name)
    if not match:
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
        manifest, errors, _ = _manifest_and_files(staging, expected_name=name,
                                                  expected_update=int(match.group(2)))
        if manifest is None or errors or not (staging / MANIFEST_NAME).is_file():
            raise ValueError('checkpoint manifest invalid: ' + '; '.join(errors))
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def _stage(stages, name, errors):
    stages.append({'stage': name, 'ok': not errors, 'errors': list(errors)})


def verify_checkpoint_ex(directory, cfg=None, *, expected_name=None, expected_update=None,
                         expected_run_id=None, expected_config_sha256=None,
                         expected_source_sha256=None, expected_data_sha256=None,
                         expected_actor_sha256=None, expected_reference_sha256=None,
                         expected_supervisor_sha256=None):
    """Full verification. Returns (info, artifacts); artifacts hold verified bytes.

    All files are read once; hashes and parsed contents come from the same
    byte strings. Stages follow the recovery admission order.
    """
    import torch
    directory = Path(directory)
    errors = []
    stages = []
    info = {'path': str(directory), 'valid': False, 'errors': errors, 'stages': stages,
            'verified_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    artifacts = {'manifest': None, 'blobs': {}, 'state': None, 'adapter': None,
                 'adapter_config': None}
    if not directory.is_dir():
        errs = ['checkpoint directory missing']
        errors += errs
        _stage(stages, 'path', errs)
        return info, artifacts
    _stage(stages, 'path', [])
    manifest, manifest_errors, manifest_info = _manifest_and_files(
        directory, expected_name=expected_name, expected_update=expected_update)
    errors += manifest_errors
    _stage(stages, 'manifest', manifest_errors)
    for key in ('manifest_sha256', 'files', 'adapter_sha256', 'bytes', 'config_sha256',
                'source_sha256', 'data_sha256', 'actor_sha256', 'reference_sha256',
                'supervisor_sha256', 'optimizer_steps'):
        if key in manifest_info:
            info[key] = manifest_info[key]
    if manifest is None or errors:
        return info, artifacts
    artifacts['manifest'] = manifest

    required_errors = [f'missing {required}' for required in REQUIRED_FILES
                       if not (directory / required).is_file()]
    _stage(stages, 'required_files', required_errors)
    if required_errors:
        errors += required_errors
        return info, artifacts

    blobs = {}
    hash_errors = []
    try:
        for name in REQUIRED_FILES:
            data = (directory / name).read_bytes()
            if not data:
                hash_errors.append(f'{name} is empty')
            blobs[name] = data
    except OSError as exc:
        hash_errors.append(f'checkpoint files unreadable: {type(exc).__name__}: {exc}')
    actual = {}
    for name, data in blobs.items():
        actual[name] = {'sha256': sha256_bytes(data), 'bytes': len(data)}
        recorded = (manifest.get('files') or {}).get(name) or {}
        if recorded.get('sha256') != actual[name]['sha256']:
            hash_errors.append(f'{name} sha256 differs from manifest')
        if recorded.get('bytes') != actual[name]['bytes']:
            hash_errors.append(f'{name} byte size differs from manifest')
    info['files'] = actual
    info['adapter_sha256'] = actual.get('adapter_model.safetensors', {}).get('sha256')
    info['bytes'] = sum(len(data) for data in blobs.values())
    _stage(stages, 'file_hashes', hash_errors)
    errors += hash_errors
    artifacts['blobs'] = blobs
    if hash_errors:
        return info, artifacts

    adapter_errors = []
    try:
        from safetensors.torch import load as load_safetensors
        tensors = load_safetensors(blobs['adapter_model.safetensors'])
        if not tensors:
            adapter_errors.append('adapter safetensors contains no tensors')
        info['adapter_tensors'] = len(tensors)
        artifacts['adapter'] = tensors
    except Exception as exc:  # noqa: BLE001 - any parse failure invalidates the checkpoint
        adapter_errors.append(f'adapter safetensors unreadable: {type(exc).__name__}: {exc}')
    try:
        adapter_config = json.loads(blobs['adapter_config.json'].decode('utf-8'))
        artifacts['adapter_config'] = adapter_config
        if not isinstance(adapter_config, dict) or not isinstance(adapter_config.get('r'), int) \
                or adapter_config.get('r') <= 0:
            adapter_errors.append('adapter_config.json missing positive LoRA rank r')
    except (UnicodeDecodeError, ValueError) as exc:
        adapter_errors.append(f'adapter_config.json invalid: {type(exc).__name__}: {exc}')
    _stage(stages, 'adapter', adapter_errors)
    errors += adapter_errors

    state_errors = []
    saved = None
    try:
        saved = torch.load(io.BytesIO(blobs['training_state.pt']), map_location='cpu',
                           weights_only=True)
        if not isinstance(saved, dict):
            state_errors.append('training_state is not a dict')
            saved = None
        else:
            artifacts['state'] = saved
            for key in STATE_KEYS:
                if key not in saved:
                    state_errors.append(f'training_state missing {key}')
    except Exception as exc:  # noqa: BLE001 - any load failure invalidates the checkpoint
        state_errors.append(f'training_state load failed: {type(exc).__name__}: {exc}')
    _stage(stages, 'training_state', state_errors)
    errors += state_errors
    if saved is None:
        info['valid'] = False
        return info, artifacts

    optimizer_errors = []
    optimizer = saved.get('optimizer')
    optimizer_steps = saved.get('optimizer_steps')
    if not isinstance(optimizer_steps, int) or optimizer_steps < 0:
        optimizer_errors.append('training_state optimizer_steps missing or invalid')
    if not isinstance(optimizer, dict) or not optimizer.get('param_groups'):
        optimizer_errors.append('optimizer state incomplete')
    else:
        state_entries = optimizer.get('state')
        if not isinstance(state_entries, dict):
            optimizer_errors.append('optimizer state is not a dict')
        elif optimizer_steps == 0:
            # AdamW may legitimately have no tensor state before its first step.
            if state_entries:
                steps = []
                for entry in state_entries.values():
                    if not isinstance(entry, dict) or 'step' not in entry:
                        optimizer_errors.append('optimizer state entry missing step')
                        break
                    try:
                        steps.append(_step_int(entry['step']))
                    except TypeError as exc:
                        optimizer_errors.append(str(exc))
                        break
                if steps and any(step != 0 for step in steps):
                    optimizer_errors.append('optimizer has step state but optimizer_steps is zero')
            info['optimizer_state_tensors'] = len(state_entries)
        elif not state_entries:
            optimizer_errors.append('optimizer state missing despite nonzero optimizer_steps')
        else:
            steps = []
            for entry in state_entries.values():
                if not isinstance(entry, dict) or 'step' not in entry:
                    optimizer_errors.append('optimizer state entry missing step')
                    break
                try:
                    steps.append(_step_int(entry['step']))
                except TypeError as exc:
                    optimizer_errors.append(str(exc))
                    break
            if steps:
                if any(step != optimizer_steps for step in steps):
                    optimizer_errors.append('optimizer step counts differ from optimizer_steps')
                info['optimizer_state_tensors'] = len(state_entries)
                info['optimizer_step_values'] = sorted(set(steps))[:5]
        info['optimizer_param_groups'] = len(optimizer.get('param_groups') or [])
    if isinstance(optimizer_steps, int) and manifest.get('optimizer_steps') != optimizer_steps:
        optimizer_errors.append('manifest optimizer_steps differs from training_state')
    info['optimizer_steps'] = optimizer_steps
    _stage(stages, 'optimizer', optimizer_errors)
    errors += optimizer_errors

    scheduler_errors = []
    scheduler = saved.get('scheduler')
    if scheduler is not None:
        if not isinstance(scheduler, dict) or not scheduler.get('param_groups'):
            scheduler_errors.append('scheduler state incomplete')
        info['scheduler'] = 'present'
    else:
        info['scheduler'] = 'not_configured'
    _stage(stages, 'scheduler', scheduler_errors)
    errors += scheduler_errors

    rng_errors = []
    python_rng = saved.get('python_rng')
    if not isinstance(python_rng, (tuple, list)) or len(python_rng) != 3:
        rng_errors.append('python RNG state malformed')
    torch_rng = saved.get('torch_rng')
    if not isinstance(torch_rng, torch.Tensor) or torch_rng.numel() == 0:
        rng_errors.append('torch RNG state malformed')
    cuda_rng = saved.get('cuda_rng')
    if not isinstance(cuda_rng, list) or any(not isinstance(x, torch.Tensor) for x in cuda_rng):
        rng_errors.append('CUDA RNG state malformed')
    _stage(stages, 'rng', rng_errors)
    errors += rng_errors

    step_errors = []
    saved_update = saved.get('update')
    if not isinstance(saved_update, int) or saved_update < 0:
        step_errors.append('training_state update missing or invalid')
    else:
        info['update'] = saved_update
        expected = expected_update if expected_update is not None else manifest.get('update')
        if expected is not None and saved_update != expected:
            step_errors.append('training_state update does not match checkpoint')
        if saved_update != manifest.get('update'):
            step_errors.append('training_state update differs from manifest')
    if isinstance(optimizer_steps, int) and optimizer_steps < 0:
        step_errors.append('global optimizer step is negative')
    _stage(stages, 'global_step', step_errors)
    errors += step_errors

    config_errors = []
    state_cfg = saved.get('config')
    if not isinstance(state_cfg, dict):
        config_errors.append('training_state config is not a dict')
    else:
        if cfg is not None and state_cfg != cfg:
            config_errors.append('training_state config differs from supervisor configuration')
        if manifest.get('config_sha256') != config_sha256(state_cfg):
            config_errors.append('training_state config hash differs from manifest')
    expected_config = expected_config_sha256 or (config_sha256(cfg) if cfg is not None else None)
    if expected_config is not None and manifest.get('config_sha256') != expected_config:
        config_errors.append('config hash differs from expected run configuration')
    _stage(stages, 'config', config_errors)
    errors += config_errors

    data_errors = []
    state_source = saved.get('source_sha256')
    if not isinstance(state_source, dict):
        data_errors.append('training_state source_sha256 is not an object')
    else:
        if manifest.get('source_sha256') != state_source:
            data_errors.append('source/data hash differs from manifest')
        if expected_source_sha256 is not None and state_source != expected_source_sha256:
            data_errors.append('source/data hashes differ from current run context')
    state_data = saved.get('data_sha256')
    if not isinstance(state_data, str) or not state_data:
        data_errors.append('training_state data_sha256 missing')
    else:
        if manifest.get('data_sha256') != state_data:
            data_errors.append('data version differs from manifest')
        if expected_data_sha256 is not None and state_data != expected_data_sha256:
            data_errors.append('data version differs from current configuration')
    _stage(stages, 'data_version', data_errors)
    errors += data_errors

    identity_errors = []
    state_run_id = saved.get('run_id')
    info['run_id'] = state_run_id
    if not isinstance(state_run_id, str) or not state_run_id:
        identity_errors.append('training_state run_id missing or not a string')
    elif state_run_id != manifest.get('run_id'):
        identity_errors.append('training_state run_id differs from manifest')
    if expected_run_id is not None and state_run_id != expected_run_id:
        identity_errors.append('run_id differs from the current experiment')
    state_actor = saved.get('actor_sha256')
    if state_actor is not None and not isinstance(state_actor, str):
        identity_errors.append('training_state actor_sha256 must be a string or null')
    if state_actor != manifest.get('actor_sha256'):
        identity_errors.append('actor hash differs from manifest')
    if expected_actor_sha256 is not None and state_actor != expected_actor_sha256:
        identity_errors.append('actor hash differs from the experiment start')
    state_reference = saved.get('reference_sha256')
    if state_reference is not None and not isinstance(state_reference, str):
        identity_errors.append('training_state reference_sha256 must be a string or null')
    if state_reference != manifest.get('reference_sha256'):
        identity_errors.append('reference hash differs from manifest')
    if expected_reference_sha256 is not None and state_reference != expected_reference_sha256:
        identity_errors.append('reference hash differs from the configured reference')
    state_supervisor = saved.get('supervisor_sha256')
    if state_supervisor is not None and not isinstance(state_supervisor, str):
        identity_errors.append('training_state supervisor_sha256 must be a string or null')
    if state_supervisor != manifest.get('supervisor_sha256'):
        identity_errors.append('supervisor hash differs from manifest')
    if expected_supervisor_sha256 is not None and state_supervisor != expected_supervisor_sha256:
        identity_errors.append('supervisor hash differs from the current supervisor')
    _stage(stages, 'run_identity', identity_errors)
    errors += identity_errors

    for key, label in (('best_success', 'best_success'), ('zero_signal', 'zero_signal'),
                       ('no_success', 'no_success')):
        value = saved.get(key)
        if key == 'best_success':
            if not isinstance(value, (int, float)):
                errors.append(f'training_state {label} malformed')
        elif not isinstance(value, int):
            errors.append(f'training_state {label} malformed')
    if not isinstance(saved.get('seen_scene_ids'), list):
        errors.append('training_state seen_scene_ids malformed')
    curriculum = saved.get('adaptive_curriculum')
    if curriculum is not None and not isinstance(curriculum, dict):
        errors.append('adaptive curriculum state malformed')

    info['valid'] = not errors
    return info, artifacts


def verify_checkpoint(directory, cfg=None, **kwargs):
    """Strict verification without exposing the parsed payloads."""
    info, _ = verify_checkpoint_ex(directory, cfg=cfg, **kwargs)
    return info


def verification_digest(info):
    return {
        'manifest_sha256': info.get('manifest_sha256'),
        'adapter_sha256': info.get('adapter_sha256'),
        'files': {name: entry.get('sha256') for name, entry in (info.get('files') or {}).items()},
        'update': info.get('update'),
        'run_id': info.get('run_id'),
    }


def verify_unchanged(directory, recorded, cfg=None, **kwargs):
    """Re-verify a previously verified checkpoint and detect post-verification changes."""
    info = verify_checkpoint(directory, cfg=cfg, **kwargs)
    errors = list(info['errors'])
    if recorded and verification_digest(info) != verification_digest(recorded):
        errors.append('checkpoint bytes changed after verification')
    info['errors'] = errors
    info['valid'] = not errors
    return info


class ResumeRejected(RuntimeError):
    def __init__(self, message, errors=None, info=None):
        self.errors = list(errors or [])
        self.info = info or {}
        detail = '; '.join(self.errors[:5]) if self.errors else message
        super().__init__(f'{message}: {detail}' if detail else message)


@dataclass
class ResumeAdmission:
    ok: bool
    source_dir: str
    snapshot_dir: str | None = None
    info: dict = field(default_factory=dict)
    manifest: dict | None = None
    state: dict | None = None
    run_id: str | None = None
    errors: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    cleanup_root: str | None = None

    def require(self):
        if not self.ok:
            raise ResumeRejected('checkpoint recovery rejected', self.errors, self.info)
        return self


def _read_manifest_name(directory):
    try:
        manifest = json.loads((Path(directory) / MANIFEST_NAME).read_text(encoding='utf-8'))
        name = manifest.get('name') if isinstance(manifest, dict) else None
        return name if isinstance(name, str) and CHECKPOINT_NAME.match(name) else None
    except (OSError, ValueError):
        return None


def _snapshot(source, expected_name, expected_update, cfg, expected, parent):
    source = Path(source)
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    staging = parent / f'.snapshot-{token}.writing'
    staging.mkdir()
    try:
        for name in (MANIFEST_NAME, *REQUIRED_FILES):
            shutil.copy2(source / name, staging / name)
        info, artifacts = verify_checkpoint_ex(
            staging, cfg=cfg, expected_name=expected_name,
            expected_update=expected_update, **expected)
        if not info['valid']:
            raise ResumeRejected('checkpoint snapshot failed verification', info['errors'], info)
        final = parent / f"snapshot-{expected_name}-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{token[:8]}"
        os.replace(staging, final)
        return final, info, artifacts
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def admit_resume(directory, *, cfg, expected_run_id=None, expected_config_sha256=None,
                 expected_source_sha256=None, expected_data_sha256=None,
                 expected_actor_sha256=None, expected_reference_sha256=None,
                 expected_supervisor_sha256=None, create_snapshot=True, snapshot_parent=None):
    """Single admission gate for every recovery entry point.

    Verification order: path, manifest, required files, adapter, optimizer,
    scheduler, RNG, global step, config, data version, run identity. On any
    failure the caller must not start or initialize training.

    With ``create_snapshot`` the verified payload is copied to a private
    directory and re-verified; the returned ``snapshot_dir``/``state`` are what
    the worker must load, closing the verify-then-swap window.
    """
    directory = Path(directory)
    expected = {
        'expected_run_id': expected_run_id,
        'expected_config_sha256': expected_config_sha256,
        'expected_source_sha256': expected_source_sha256,
        'expected_data_sha256': expected_data_sha256,
        'expected_actor_sha256': expected_actor_sha256,
        'expected_reference_sha256': expected_reference_sha256,
        'expected_supervisor_sha256': expected_supervisor_sha256,
    }
    expected_name = _read_manifest_name(directory) or directory.name
    manifest_update = None
    try:
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding='utf-8'))
        if isinstance(manifest, dict) and isinstance(manifest.get('update'), int):
            manifest_update = manifest['update']
    except (OSError, ValueError):
        pass
    info, artifacts = verify_checkpoint_ex(
        directory, cfg=cfg, expected_name=expected_name,
        expected_update=manifest_update, **expected)
    admission = ResumeAdmission(
        ok=bool(info['valid']), source_dir=str(directory), info=info,
        manifest=artifacts.get('manifest'), state=artifacts.get('state'),
        run_id=info.get('run_id'), errors=list(info['errors']),
        stages=list(info.get('stages') or []))
    if not admission.ok:
        return admission
    if create_snapshot:
        parent = Path(snapshot_parent) if snapshot_parent else Path(tempfile.mkdtemp(prefix='mc-resume-'))
        try:
            snapshot, snapshot_info, snapshot_artifacts = _snapshot(
                directory, expected_name, manifest_update, cfg, expected, parent)
        except ResumeRejected as exc:
            admission.ok = False
            admission.errors = list(exc.errors)
            admission.info = exc.info
            return admission
        except Exception as exc:  # noqa: BLE001 - fail closed on any snapshot error
            admission.ok = False
            admission.errors = [f'snapshot failed: {type(exc).__name__}: {exc}']
            return admission
        if verification_digest(snapshot_info) != verification_digest(info):
            admission.ok = False
            admission.errors = ['snapshot bytes differ from verified checkpoint']
            return admission
        admission.snapshot_dir = str(snapshot)
        admission.info = snapshot_info
        admission.manifest = snapshot_artifacts.get('manifest')
        admission.state = snapshot_artifacts.get('state')
        admission.run_id = snapshot_info.get('run_id')
        admission.cleanup_root = str(parent) if snapshot_parent is None else None
    return admission
