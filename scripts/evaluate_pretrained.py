#!/usr/bin/env python3
"""Evaluate frozen pretrained policies using the same interactive rule environment."""
import argparse
import hashlib
import json
import random
import re
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.core import create_run, require_remote, run_context, stratified_subset
from rl.environment import ToolEnvironment, load_scenarios
from pretrained_baselines import PretrainedPolicy, summarize


def configuration(path, candidate):
    all_cfg = json.loads(Path(path).read_text())
    cfg = {**all_cfg['protocol'], **all_cfg['models'][candidate]}
    if not re.fullmatch(r'[a-f0-9]{40}', cfg['model_revision']):
        raise ValueError('A full immutable model revision is required')
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pretrained_baselines.json')
    parser.add_argument('--candidate', required=True, choices=['qwen3_4b', 'xlam2_3b'])
    parser.add_argument('--interface', choices=['plain_json', 'native_tools'], default='plain_json')
    parser.add_argument('--split', choices=['valid', 'test'], default='valid')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--instruction-variant', type=int, choices=[0, 1, 2], default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=1, help='Independent scenes evaluated together')
    parser.add_argument('--final-test', action='store_true')
    parser.add_argument('--check-config', action='store_true', help='Software-only input validation')
    parser.add_argument('--smoke', action='store_true', help='One-call integration probe saved under project tmp/')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('limit must be nonnegative')
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.split == 'test' and not args.final_test:
        parser.error('Final test requires explicit --final-test')
    cfg = configuration(args.config, args.candidate)
    if args.smoke:
        if args.split != 'valid':
            parser.error('Smoke probes use validation only')
        cfg = {**cfg, 'output_root': 'tmp/pretrained_smoke', 'max_steps': 1}
        args.limit = args.limit or 1
    scenes = stratified_subset(load_scenarios(ROOT / cfg['tasks_path'], args.split),
                              args.limit, random.Random(cfg['seed'] + 1))
    if args.check_config:
        print(json.dumps({'config': cfg, 'interface': args.interface, 'scenarios': len(scenes),
                          'scenario_ids': [s['task_id'] for s in scenes]}, ensure_ascii=False))
        return
    require_remote()
    import torch
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    run = create_run(cfg, args.candidate + '_' + args.interface)
    sources = [Path(__file__), ROOT / 'src/pretrained_baselines.py', ROOT / 'src/rl/environment.py',
               ROOT / 'src/dataset/world_model.py', ROOT / 'src/rl/core.py', ROOT / args.config,
               ROOT / cfg['tasks_path'], ROOT / cfg['recipes_path']]
    context = run_context(cfg)
    context.update(arguments=vars(args), scenario_ids=[s['task_id'] for s in scenes])
    context['sha256'].update({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (run / 'run_context.json').write_text(json.dumps(context, ensure_ascii=False, indent=2))
    (run / 'config.json').write_text(json.dumps(cfg, indent=2))
    (run / 'run_record.md').write_text(
        f'# {args.candidate}: {"integration smoke" if args.smoke else "pretrained baseline evaluation"}\n\n'
        f'Model: {cfg["model_name"]}\n\nRevision: {cfg["model_revision"]}\n\n'
        f'Seed: {cfg["seed"]}; interface: {args.interface}; split: {args.split}; scenarios: {len(scenes)}.\n\n'
        f'Command: `{shlex.join([sys.executable, *sys.argv])}`\n\n'
        'Configuration: config.json; provenance: run_context.json; raw calls: calls.jsonl; '
        'episodes: episodes.jsonl; summary: evaluation.json; execution state: status.json.\n')
    records, started = [], time.time()
    try:
        policy = PretrainedPolicy(cfg, args.interface, args.device, run / 'calls.jsonl')
        import platform, socket, importlib.metadata
        context.update(hostname=socket.gethostname(), cwd=str(Path.cwd()), python=sys.executable,
                       platform=platform.platform(), resolved_revision=policy.resolved_revision,
                       gpu=torch.cuda.get_device_name(args.device), device=args.device,
                       versions={k: importlib.metadata.version(k) for k in ['torch', 'transformers', 'huggingface_hub']})
        (run / 'run_context.json').write_text(json.dumps(context, ensure_ascii=False, indent=2))
        catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
        print(f'RUN_DIR={run}', flush=True)
        for offset in range(0, len(scenes), args.batch_size):
            group = scenes[offset:offset + args.batch_size]
            envs = [ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards']) for _ in group]
            observations = [env.reset(scene, [scene['instruction'], *scene['language_variants']][args.instruction_variant])
                            for scene, env in zip(group, envs)]
            infos = [[] for _ in group]
            while any(not env.done for env in envs):
                active = [i for i, env in enumerate(envs) if not env.done]
                turns = policy.sample_batch([observations[i] for i in active], [group[i]['task_id'] for i in active])
                for i, turn in zip(active, turns):
                    observations[i], _, _, info = envs[i].step(turn['raw'], turn['truncated'])
                    infos[i].append(info)
            for scene, env, trace in zip(group, envs, infos):
                record = {'task_id': scene['task_id'], 'difficulty': scene['metadata']['difficulty'],
                          'test_partition': scene['metadata']['test_partition'], 'reward': env.total_reward,
                          'success': env.success, 'steps': len(trace), 'infos': trace, 'history': env.history}
                records.append(record)
                with (run / 'episodes.jsonl').open('a') as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                print(json.dumps({'completed': len(records), 'total': len(scenes),
                                  'task_id': scene['task_id'], 'success': env.success}), flush=True)
        metrics = summarize(records)
        (run / 'evaluation.json').write_text(json.dumps({'metrics': metrics, 'episodes': records},
                                                       ensure_ascii=False, indent=2))
        (run / 'status.json').write_text(json.dumps({'status': 'completed', 'seconds': time.time() - started,
            'peak_cuda_bytes': torch.cuda.max_memory_allocated(args.device)}))
        print(json.dumps({'run_dir': str(run), **metrics}, ensure_ascii=False), flush=True)
    except Exception as exc:
        (run / 'status.json').write_text(json.dumps({'status': 'failed', 'error': str(exc),
                                                   'seconds': time.time() - started}))
        raise


if __name__ == '__main__':
    main()
