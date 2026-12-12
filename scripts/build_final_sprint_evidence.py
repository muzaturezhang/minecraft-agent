#!/usr/bin/env python3
"""Build the final-sprint evidence ZIP from completed artifacts.

Excludes model weights, optimizer states, rollout dumps and credential-like
files. Every included file is listed with its SHA256 in MANIFEST.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_SUFFIXES = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.zip'}
EXCLUDED_NAME_PARTS = ('credential', 'secret', 'id_rsa', 'id_ed25519', '.env')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_file(files, path, arcname):
    path = Path(path)
    if not path.is_file():
        print(f'missing, not added: {path}')
        return
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        raise SystemExit(f'refusing to add excluded suffix: {path}')
    if any(part in path.name.lower() for part in EXCLUDED_NAME_PARTS):
        raise SystemExit(f'refusing to add credential-like file: {path}')
    files.append((path, arcname))


def collect():
    files = []
    report = Path.home() / 'Desktop' / 'Minecraft-Agent-Final-Improvement-Report.md'
    add_file(files, report, 'report/Minecraft-Agent-Final-Improvement-Report.md')
    for doc in ('FINAL_SPRINT_PLAN.md', 'FINAL_SPRINT_REPRODUCIBILITY_ADDENDUM.md'):
        add_file(files, ROOT / 'docs/agent_collaboration' / doc, f'docs/{doc}')
    for path in sorted((ROOT / 'configs/final_sprint').glob('*.json')):
        add_file(files, path, f'configs/final_sprint/{path.name}')
    for name in ('run_final_sprint_run.py', 'final_sprint_eval_new.py',
                 'final_sprint_failure_analysis.py', 'final_sprint_failure_analysis16.py',
                 'final_sprint_16step_analysis.py',
                 'final_sprint_reproducibility.py', 'final_sprint_statistics.py',
                 'build_final_sprint_manifest.py', 'check_final_sprint_eval.py',
                 'evaluate_rl.py', 'train_rl.py'):
        add_file(files, ROOT / 'scripts' / name, f'scripts/{name}')
    for path in sorted((ROOT / 'runs/final_sprint/analysis').glob('*.json')):
        add_file(files, path, f'runs/final_sprint/analysis/{path.name}')
    for path in sorted((ROOT / 'runs/final_sprint/logs').glob('*.log')):
        add_file(files, path, f'runs/final_sprint/logs/{path.name}')
    for eval_root in ('eval16', 'eval16_repeat', 'eval12', 'eval12_repeat'):
        base = ROOT / 'runs/final_sprint' / eval_root
        for directory in sorted(base.glob('*_evaluation')) if base.is_dir() else []:
            for name in ('evaluation.json', 'run_context.json'):
                add_file(files, directory / name,
                         f'runs/final_sprint/{eval_root}/{directory.name}/{name}')
    for directory in ('2026-12-12_025237_evaluation', '2026-12-12_040230_evaluation',
                      '2026-12-12_050819_evaluation'):
        base = ROOT / 'outputs/rl_evaluation' / directory
        for name in ('evaluation.json', 'run_context.json'):
            add_file(files, base / name, f'original_evaluations/{directory}/{name}')
    for label in ('A_seed_123', 'B_seed_123', 'A_seed_456', 'B_seed_456'):
        outroot = ROOT / 'runs/final_sprint' / label
        for name in ('control.json', 'postcheck.json'):
            add_file(files, outroot / name, f'runs/final_sprint/{label}/{name}')
        if not outroot.is_dir():
            continue
        run_dirs = sorted(p for p in outroot.iterdir() if p.is_dir())
        if len(run_dirs) != 1:
            print(f'{label}: expected one run dir, found {len(run_dirs)}')
            continue
        train = run_dirs[0]
        for name in ('run_complete.json', 'run_context.json', 'config.json',
                     'metrics.jsonl', 'train.log'):
            add_file(files, train / name, f'runs/final_sprint/{label}/{train.name}/{name}')
        for cp in sorted(train.glob('*')):
            if cp.is_dir():
                for name in ('checkpoint_manifest.json', 'adapter_config.json'):
                    add_file(files, cp / name,
                             f'runs/final_sprint/{label}/{train.name}/{cp.name}/{name}')
    for smoke in ('smoke_A', 'smoke_B'):
        outroot = ROOT / 'runs/final_sprint' / smoke
        for name in ('control.json',):
            add_file(files, outroot / name, f'runs/final_sprint/{smoke}/{name}')
        run_dirs = sorted(p for p in outroot.iterdir() if p.is_dir()) \
            if outroot.is_dir() else []
        for train in run_dirs:
            for name in ('run_complete.json', 'metrics.jsonl', 'train.log'):
                add_file(files, train / name,
                         f'runs/final_sprint/{smoke}/{train.name}/{name}')
            manifest = train / 'checkpoint_2' / 'checkpoint_manifest.json'
            add_file(files, manifest,
                     f'runs/final_sprint/{smoke}/{train.name}/checkpoint_2/checkpoint_manifest.json')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(Path.home() / 'Desktop' /
                                             'Minecraft-Agent-Final-Improvement-Evidence.zip'))
    args = parser.parse_args()
    files = collect()
    git_info = []
    for command in (['rev-parse', 'HEAD'], ['branch', '--show-current'],
                    ['log', '--oneline', '-8'], ['status', '--porcelain']):
        result = subprocess.run(['git', *command], cwd=ROOT, text=True,
                                encoding='utf-8', capture_output=True)
        git_info.append(f'$ git {" ".join(command)}\n{result.stdout}')
    git_text = '\n'.join(git_info)
    lines = ['Final-sprint evidence bundle', f'root: {ROOT}',
             f'files: {len(files)}', '', 'SHA256  size  path']
    for path, arcname in files:
        lines.append(f'{sha256(path)}  {path.stat().st_size}  {arcname}')
    manifest_text = '\n'.join(lines) + '\n\n' + git_text

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path, arcname in files:
            archive.write(path, arcname)
        archive.writestr('MANIFEST.txt', manifest_text)
        archive.writestr('git_info.txt', git_text)
    print(f'wrote {out} ({out.stat().st_size / 1024 ** 2:.1f} MiB, {len(files)} files)')
    print('zip_sha256', sha256(out))
    print('report_sha256', sha256(Path.home() / 'Desktop' /
                                  'Minecraft-Agent-Final-Improvement-Report.md'))


if __name__ == '__main__':
    main()
