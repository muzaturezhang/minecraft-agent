"""Optional train-only interface warm start; kept separate from RL metrics."""
from __future__ import annotations

import copy
import json
import random

from .core import ROOT, create_run, load_config, require_remote, run_context, stratified_subset
from .environment import ToolEnvironment, load_scenarios, messages


def warmup(cfg, updates=160, accumulation=4, learning_rate=2e-4):
    require_remote()
    if updates < 1 or accumulation < 1 or learning_rate <= 0:
        raise ValueError('Warmup steps, accumulation and learning rate must be positive')
    if not cfg.get('model_revision'):
        raise ValueError('Use the revision-locked preflight configuration')
    import torch
    from .policy import Policy
    rng = random.Random(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    scenes = stratified_subset(load_scenarios(ROOT / cfg['tasks_path'], 'train'),
                               cfg['train_scene_limit'], random.Random(cfg['seed']))
    # Reference steps are read only here, from training scenes, for SFT warmup.
    originals = {s['task_id']: s for s in json.loads((ROOT / cfg['tasks_path']).read_text())
                 if s['split'] == 'train'}
    catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
    policy = Policy({**cfg, 'actor_adapter': None, 'reference_adapter': None,
                     'actor_adapter_sha256': None, 'reference_adapter_sha256': None})
    examples = []
    for scene in scenes:
        for instruction in [scene['instruction'], *scene['language_variants']]:
            env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
            observation = env.reset(scene, instruction)
            for step in originals[scene['task_id']]['steps']:
                call = {'name': step['tool'], 'arguments': step['args']}
                raw = json.dumps(call, ensure_ascii=False, separators=(',', ':'))
                target = policy.tokenizer.encode(raw, add_special_tokens=False) + [policy.tokenizer.eos_token_id]
                examples.append({'prompt_ids': policy.encode(messages(observation)), 'completion_ids': target})
                observation, _, _, info = env.step(raw)
                if not info['execution_valid']:
                    raise ValueError('Reference failed in the actual training environment')
    params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
    run = create_run({**cfg, 'output_root': 'outputs/rl_warmup'})
    context = run_context(cfg)
    context.update({'stage': 'SFT interface warm start, separate from RLOO',
                    'updates': updates, 'gradient_accumulation': accumulation,
                    'learning_rate': learning_rate, 'weight_decay': 0.01, 'example_count': len(examples),
                    'training_scenario_ids': [s['task_id'] for s in scenes], 'model': policy.info()})
    (run / 'run_context.json').write_text(json.dumps(context, ensure_ascii=False, indent=2))
    print('RUN_DIR=' + str(run), flush=True)
    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(accumulation):
            example = rng.choice(examples)
            loss = -policy.log_prob_sum(example, grad=True) / (len(example['completion_ids']) * accumulation)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite warm-start loss')
            loss.backward()
            loss_value += loss.item()
        norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm'], error_if_nonfinite=True))
        optimizer.step()
        metric = {'update': update, 'target_token_cross_entropy': loss_value, 'gradient_norm': norm,
                  'peak_cuda_bytes': torch.cuda.max_memory_allocated()}
        with (run / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(metric) + '\n')
        if update == 1 or update % 10 == 0:
            print(json.dumps(metric), flush=True)
        if update % 40 == 0 or update == updates:
            policy.save(run / f'adapter_{update}')
    rl_cfg = copy.deepcopy(cfg)
    adapter = str(run / f'adapter_{updates}')
    rl_cfg.update(actor_adapter=adapter, reference_adapter=adapter,
                  actor_adapter_sha256=None, reference_adapter_sha256=None)
    (run / 'rl_config.json').write_text(json.dumps(rl_cfg, indent=2))
    print('RL_CONFIG=' + str(run / 'rl_config.json'), flush=True)
    return run
