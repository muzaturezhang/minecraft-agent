"""Versioned and content-verified Recovery/Curriculum pool files."""

import hashlib
import json
import subprocess
from pathlib import Path

from .core import ROOT, digest
from .isolation import PROTOCOL, CompositionIsolation

RECOVERY_VERSION = 'recovery_v2'
CURRICULUM_VERSION = 'rl_curriculum_v2'


def read_json(path):
    return json.loads(Path(path).read_bytes())


def isolation_for(cfg):
    tasks = ROOT / cfg['tasks_path']
    return CompositionIsolation(read_json(tasks), read_json(tasks.with_name('config.json')))


def read_pool(path, version, expected_sha256=None):
    path = ROOT / path
    manifest_path = path.with_name('manifest.json')
    if not manifest_path.is_file():
        raise ValueError(f'{version} requires a versioned pool manifest: {manifest_path}')
    manifest = read_json(manifest_path)
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != manifest.get('pool_sha256') or (expected_sha256 is not None and actual != expected_sha256):
        raise ValueError(f'Pool SHA256 mismatch: {path}')
    data = json.loads(payload)
    for document in (data, manifest):
        if document.get('version') != version or document.get('isolation_protocol') != PROTOCOL:
            raise ValueError(f'Pool version or isolation protocol mismatch: {path}')
    sources = manifest.get('sources')
    if not sources or not manifest.get('build_code_commit') or not manifest.get('parameters') or 'summary' not in manifest:
        raise ValueError(f'Missing documented build provenance: {path}')
    for entry in sources:
        source_path = ROOT / entry['path']
        # Original rollouts/metrics supplied to the rebuild CLI may be external.
        if entry['required'] or source_path.is_file():
            if not source_path.is_file() or digest(source_path) != entry['sha256']:
                raise ValueError(f'Pool source SHA256 mismatch: {source_path}')
    return data, manifest


def source_entry(path, *, required=True):
    path = (ROOT / path).resolve()
    return {'path': path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
            'sha256': digest(path), 'required': required}


def write_pool(path, version, data, sources, parameters, summary):
    path = ROOT / path
    manifest_path = path.with_name('manifest.json')
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f'Choose a fresh pool directory: {path.parent}')
    build_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**data, 'version': version, 'isolation_protocol': PROTOCOL}
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    manifest = {'version': version, 'isolation_protocol': PROTOCOL, 'pool_sha256': digest(path),
                'build_code_commit': build_commit,
                'sources': sources, 'parameters': parameters, 'summary': summary}
    with manifest_path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    return manifest
