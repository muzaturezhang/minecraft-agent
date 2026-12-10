#!/usr/bin/env python3
"""Greedy model rollouts on a fixed validation/test scenario split (remote only)."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import ROOT, create_run, load_config, require_remote, run_context, stratified_subset
from rl.environment import load_scenarios
from rl.training import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/rl_rloo.json')
    actor = parser.add_mutually_exclusive_group()
    actor.add_argument('--adapter', help='Evaluate a specific adapter instead of the configured actor')
    actor.add_argument('--base-model', action='store_true', help='Evaluate the base model + zero-initialized LoRA')
    parser.add_argument('--split', choices=['valid', 'test'], default='valid')
    parser.add_argument('--limit', type=int, default=0, help='0 means the full split')
    parser.add_argument('--ablation', choices=['none', 'no_state', 'no_history'], default='none')
    parser.add_argument('--instruction-variant', type=int, choices=[0, 1, 2])
    parser.add_argument('--final-test', action='store_true', help='Explicitly unlock frozen test evaluation')
    args = parser.parse_args()
    if args.split == 'test' and not args.final_test:
        parser.error('Use validation for development; --final-test unlocks final frozen test evaluation')
    require_remote()
    from rl.policy import Policy
    cfg = load_config(args.config)
    if not cfg.get('model_revision'):
        parser.error('Use resolved_config.json from remote preflight to pin model weights')
    import torch
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    scenes = stratified_subset(load_scenarios(ROOT / cfg['tasks_path'], args.split),
                               args.limit, random.Random(cfg['seed'] + 1))
    policy_cfg = cfg
    if args.base_model:
        policy_cfg = {**cfg, 'actor_adapter': None, 'reference_adapter': None,
                      'actor_adapter_sha256': None, 'reference_adapter_sha256': None}
    policy = Policy(policy_cfg, trainable=False, adapter=args.adapter)
    variant = args.instruction_variant
    if variant is None:
        variant = cfg['validation'].get('instruction_variant', 0)
    catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
    run = create_run(cfg, 'evaluation')
    context = run_context(cfg)
    model = policy.info()
    context.update({'model': model, 'adapter': model['actor'].get('adapter_path'), 'split': args.split,
                    'instruction_variant': variant,
                    'ablation': args.ablation, 'scenario_ids': [s['task_id'] for s in scenes]})
    (run / 'run_context.json').write_text(json.dumps(context, ensure_ascii=False, indent=2))
    summary, records = evaluate(policy, scenes, catalog, cfg, args.ablation, variant)
    (run / 'evaluation.json').write_text(json.dumps({'metrics': summary, 'episodes': records},
                                                    ensure_ascii=False, indent=2))
    print(json.dumps({'run_dir': str(run), **summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
