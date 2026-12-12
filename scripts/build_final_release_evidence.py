#!/usr/bin/env python3
"""Build the Final Research Release 1.0 evidence ZIP from the desktop bundle.

The desktop bundle (README, docs, experiments, evaluations, audit, evidence) is
assembled separately from verified artifacts; this script packages it together
with a code snapshot, writes the bundle's SHA256 manifest, and records git
state. Model weights, optimizer states, rollout dumps and credential-like files
are excluded. No experiment artifact is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_SUFFIXES = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.zip'}
EXCLUDED_NAME_PARTS = ('credential', 'secret', 'id_rsa', 'id_ed25519', '.env')
EXCLUDED_DIR_PARTS = ('__pycache__', '.git')
PREFIX = 'Minecraft-Agent-Final-Release-Evidence'
CODE_DOCS = (
    'docs/agent_collaboration/FINAL_SPRINT_PLAN.md',
    'docs/agent_collaboration/FINAL_SPRINT_REPRODUCIBILITY_ADDENDUM.md',
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def excluded(path):
    return (path.suffix.lower() in EXCLUDED_SUFFIXES
            or any(part in path.name.lower() for part in EXCLUDED_NAME_PARTS)
            or any(part in path.parts for part in EXCLUDED_DIR_PARTS))


def iter_release(release_root):
    for path in sorted(release_root.rglob('*')):
        if path.is_file() and not excluded(path):
            yield path, path.relative_to(release_root)


def iter_code():
    for sub in ('src', 'scripts'):
        base = ROOT / sub
        for path in sorted(base.rglob('*.py')):
            if not excluded(path):
                yield path, Path('code') / path.relative_to(ROOT)
    for path in sorted((ROOT / 'configs').rglob('*')):
        if path.is_file() and path.suffix.lower() in {'.json', '.txt'} \
                and not excluded(path):
            yield path, Path('code') / path.relative_to(ROOT)
    for rel in CODE_DOCS:
        path = ROOT / rel
        if path.is_file():
            yield path, Path('code') / Path(rel)


def write_release_manifest(release_root):
    lines = []
    for path, rel in iter_release(release_root):
        if rel.as_posix() == 'audit/SHA256_MANIFEST.txt':
            continue
        lines.append(f'{sha256(path)}  {rel.as_posix()}')
    target = release_root / 'audit' / 'SHA256_MANIFEST.txt'
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f'wrote {target} ({len(lines)} files)')
    return target


def git_state():
    def run(*args):
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                              encoding='utf-8', errors='replace').stdout.strip()
    status = run('git', 'status', '--porcelain')
    counts = {'modified': 0, 'untracked': 0}
    for line in status.splitlines():
        if line.startswith('??'):
            counts['untracked'] += 1
        elif line.strip():
            counts['modified'] += 1
    return '\n'.join([
        f'generated_at={datetime.now(timezone.utc).isoformat()}',
        f'branch={run("git", "branch", "--show-current")}',
        f'head={run("git", "rev-parse", "HEAD")}',
        f'head_subject={run("git", "log", "-1", "--pretty=%s")}',
        f'remote_origin={run("git", "remote", "get-url", "origin")}',
        f'worktree_modified={counts["modified"]}',
        f'worktree_untracked={counts["untracked"]}',
        'note=The release bundle is assembled on the desktop from verified artifacts; '
        'this snapshot records the repository state at build time. Model weights are '
        'not included.',
    ]) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', default=str(Path.home() / 'Desktop'
                                                 / 'Minecraft-Agent-Final-Release-1.0'))
    parser.add_argument('--out', default=str(Path.home() / 'Desktop'
                                             / 'Minecraft-Agent-Final-Release-Evidence.zip'))
    args = parser.parse_args()
    release_root = Path(args.release)
    out = Path(args.out)
    if not release_root.is_dir():
        raise SystemExit(f'release bundle not found: {release_root}')

    write_release_manifest(release_root)

    members = []  # (source path or None, arcname, bytes or None)
    for path, rel in iter_release(release_root):
        members.append((path, f'{PREFIX}/{rel.as_posix()}'))
    for path, rel in iter_code():
        members.append((path, f'{PREFIX}/{rel.as_posix()}'))
    git_info = git_state()
    members.append((None, f'{PREFIX}/git_info.txt'))

    sums = []
    for path, arcname in members:
        digest = sha256(path) if path is not None else hashlib.sha256(
            git_info.encode()).hexdigest()
        sums.append(f'{digest}  {arcname}')
    sums_text = '\n'.join(sums) + '\n'

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, arcname in members:
            if path is None:
                archive.writestr(arcname, git_info)
            else:
                archive.write(path, arcname)
        archive.writestr(f'{PREFIX}/SHA256SUMS.txt', sums_text)

    with zipfile.ZipFile(out) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f'ZIP CRC failure at {bad}')
        entries = len(archive.namelist())
    print(f'wrote {out}')
    print(f'entries={entries} bytes={out.stat().st_size}')
    print(f'zip_sha256={sha256(out)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
