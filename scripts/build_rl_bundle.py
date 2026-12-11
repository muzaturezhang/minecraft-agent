#!/usr/bin/env python3
"""Package only RL code/config/frozen data for transfer to the training server."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = [ROOT / 'configs' / n for n in
             ('rl_rloo.json', 'requirements_rl.txt', 'remote_rl.example.env', 'recipe_catalog.json',
              'pretrained_baselines.json', 'rl_full_train.json', 'rl_recovery.json', 'rl_stepwise.json', 'rl_recovery_local.json', 'rl_stepwise_control.json', 'rl_curriculum.json', 'rl_evaluate.json', 'multistep_v1.json', 'rl_handoff.json', 'rl_handoff_curriculum.json')]
    files += [ROOT / 'data/datasets/recovery_v1/pool.json']
    files += [ROOT / 'data/datasets/rl_curriculum_v1/pool.json']
    for version in ('recovery_v2', 'rl_curriculum_v2'):
        files += [ROOT / 'data/datasets' / version / name for name in ('pool.json', 'manifest.json')]
    files += sorted((ROOT / 'data/datasets/multistep_v1').glob('*.json'))
    files += sorted((ROOT / 'data/datasets/multistep_v1').glob('*.jsonl'))
    files += sorted((ROOT / 'src/rl').glob('*.py'))
    files += [ROOT / 'src/pretrained_baselines.py']
    files += [ROOT / 'src/dataset' / n for n in ('__init__.py', 'world_model.py', 'scenario_generator.py')]
    files += [ROOT / 'scripts' / n for n in
              ('preflight_rl.py', 'warmup_rl.py', 'train_rl.py', 'evaluate_rl.py', 'run_rl.sh',
               'prepare_pretrained.py', 'evaluate_pretrained.py', 'build_recovery_pool.py', 'build_rl_bundle.py', 'benchmark_rl_batching.py', 'build_rl_curriculum.py', 'derive_isolated_pools.py', 'audit_isolated_pools.py', 'run_rl_stage.py', 'check_rl_early.py')]
    files += [ROOT / 'tests/test_rl_environment.py', ROOT / 'tests/test_pretrained_baselines.py', ROOT / 'tests/test_recovery_training.py', ROOT / 'tests/test_stepwise_training.py', ROOT / 'tests/test_batched_scoring.py', ROOT / 'tests/test_conditional_recovery.py',
              ROOT / 'tests/test_adaptive_curriculum.py', ROOT / 'tests/test_early_validation.py',
              ROOT / 'tests/test_composition_isolation.py', ROOT / 'docs/rl_training.md', ROOT / 'docs/training_handoff.md']
    run = ROOT / 'outputs/rl_bundle' / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H%M%S')
    run.mkdir(parents=True, exist_ok=False)
    archive = run / 'minecraft_agent_rl.zip'
    hashes = {}
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=6) as zipped:
        for file in files:
            if not file.is_file() or file.is_symlink():
                raise ValueError(f'Not a regular source file: {file}')
            rel = file.relative_to(ROOT).as_posix()
            data = file.read_bytes()
            hashes[rel] = hashlib.sha256(data).hexdigest()
            zipped.writestr('minecraft_agent_rl/' + rel, data)
        readme = ('# Minecraft Agent RL training bundle\n\n'
                  'Contains frozen task data, the interactive rule environment, Qwen/LoRA RLOO code, '
                  'pinned Qwen3-4B/xLAM pretrained evaluation and tests. '
                  'No installed dependencies, model weights, private notes or game server are included.\n\n'
                  'Extract on the designated GPU server and enter minecraft_agent_rl/. '
                  'Use Python 3.10–3.12 and a compatible CUDA PyTorch installation. '
                  'Read docs/rl_training.md for environment checks and exact commands.\n\n'
                  'CPU checks: python3 -m unittest discover -s tests -p test_rl_environment.py -v\n\n'
                  'Baseline interface checks: python3 -m unittest discover -s tests -p test_pretrained_baselines.py -v\n\n'
                  'Install: python3 -m pip install -r configs/requirements_rl.txt\n\n'
                  'Set MC_REMOTE_HOSTNAME after verifying hostname, then run: bash scripts/run_rl.sh preflight\n\n'
                  'Use the resulting resolved_config.json with run_rl.sh smoke, baseline and train. '
                  'Do not use the unresolved source config for model training.\n\n'
                  'This is a scoped training bundle. Legacy data-building exports in dataset/__init__.py '
                  'are not included or needed. No GPU experiment has been run by packaging it.\n')
        zipped.writestr('minecraft_agent_rl/README.md', readme)
        zipped.writestr('minecraft_agent_rl/BUNDLE_MANIFEST.json', json.dumps(hashes, indent=2))
    with ZipFile(archive) as zipped:
        if zipped.testzip():
            raise ValueError('Archive integrity check failed')
    print(json.dumps({'archive': str(archive), 'source_files': len(files),
                      'bytes': archive.stat().st_size,
                      'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
