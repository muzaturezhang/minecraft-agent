#!/usr/bin/env python3
"""Static preparation locally; tokenizer/GPU/gradient smoke checks remotely."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import ROOT, create_run, digest, load_config, require_remote, run_context
from rl.environment import ToolEnvironment, compact, load_scenarios, messages


def static_checks(cfg):
    catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
    tasks = json.loads((ROOT / cfg['tasks_path']).read_text())
    directory = (ROOT / cfg['tasks_path']).parent
    manifest = json.loads((directory / 'manifest.json').read_text())
    for filename, expected in manifest['sha256'].items():
        if digest(directory / filename) != expected:
            raise ValueError(f'Frozen dataset hash mismatch: {filename}')
    counts, ids, groups, replayed = {}, {}, {}, 0
    for scene in tasks:
        split = scene['split']
        counts[split] = counts.get(split, 0) + 1
        if scene['task_id'] in ids:
            raise ValueError('Duplicate task id')
        ids[scene['task_id']] = split
        group = scene['scenario_group']
        if group in groups and groups[group] != split:
            raise ValueError('Scenario group leaks across splits')
        groups[group] = split
        env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
        observation = env.reset(scene)
        if set(observation) != {'instruction', 'state', 'history', 'recipe_knowledge'}:
            raise ValueError('Observation whitelist mismatch')
        for step in scene['steps']:
            call = {'name': step['tool'], 'arguments': step['args']}
            _, _, _, info = env.step(compact(call))
            if not info['execution_valid']:
                raise ValueError(f"Reference failed in {scene['task_id']}: {info['error']}")
        if not env.success:
            raise ValueError('Reference did not finish')
        replayed += 1
    if counts != {'train': 1000, 'valid': 150, 'test': 250}:
        raise ValueError(f'Unexpected frozen dataset: {counts}')
    for stage in cfg['curriculum']:
        if not any(s['split'] == 'train' and s['metadata']['difficulty'] in stage['difficulties'] for s in tasks):
            raise ValueError('Empty curriculum stage')
    return {'scenario_counts': counts, 'reference_replays_passed': replayed,
            'max_steps': cfg['max_steps'], 'frozen_data_changed': False,
            'frozen_files_hash_verified': len(manifest['sha256']),
            'scope': 'software/rule checks only; no model is loaded or evaluated'}


def remote_checks(cfg, model_smoke=False):
    require_remote()
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError('Use Python 3.10–3.12 for the pinned dependency stack')
    for line in (ROOT / 'configs/requirements_rl.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        package, wanted = line.split('==')
        found = importlib.metadata.version(package)
        if found.split('+')[0] != wanted:
            raise RuntimeError(f'{package} is {found}, expected {wanted}; use a separate environment')
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Remote CUDA GPU unavailable')
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    tok = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg.get('model_revision'),
                                       trust_remote_code=False)
    revision = tok.init_kwargs.get('_commit_hash')
    if not revision:
        from transformers import AutoConfig
        revision = AutoConfig.from_pretrained(cfg['model_name'], revision=cfg.get('model_revision'),
                                              trust_remote_code=False)._commit_hash
    catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
    lengths, checked = [], 0
    # Keep test locked. Audit both canonical histories and maximal-error histories
    # in train/valid without exposing any reference action to the policy.
    tasks = json.loads((ROOT / cfg['tasks_path']).read_text())
    for scene in tasks:
        if scene['split'] not in {'train', 'valid'}:
            continue
        env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
        observations = [env.reset(scene)]
        for step in scene['steps'][:-1]:
            observation, _, _, _ = env.step(compact({'name': step['tool'], 'arguments': step['args']}))
            observations.append(observation)
        env.reset(scene)
        for _ in range(cfg['max_steps'] - 1):
            last, _, _, _ = env.step('x' * 512)
        observations.append(last)
        for instruction in [scene['instruction'], *scene['language_variants']]:
            for observation in observations:
                observation = copy.deepcopy(observation)
                observation['instruction'] = instruction
                length = len(tok.apply_chat_template(messages(observation), tokenize=True,
                                                     add_generation_prompt=True, enable_thinking=False))
                lengths.append(length)
                checked += 1
    lengths.sort()
    if lengths[-1] > cfg['generation']['max_prompt_tokens']:
        raise RuntimeError(f'Max audited prompt={lengths[-1]} exceeds configured limit. '
                           'Increase the limit and rerun, without silently truncating observations.')
    report = {'gpu': torch.cuda.get_device_name(), 'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory,
              'bf16_supported': torch.cuda.is_bf16_supported(), 'resolved_revision': revision,
              'tokenizer_prompt_checks': checked,
              'prompt_tokens': {'min': lengths[0], 'median': lengths[len(lengths)//2],
                                'p95': lengths[int((len(lengths)-1)*.95)], 'max': lengths[-1]}}
    if model_smoke:
        from rl.policy import Policy
        locked = {**cfg, 'model_revision': revision}
        policy = Policy(locked)
        # HF >=4.50 can override values equal to generic defaults with the
        # model's temperature/top_p. The actor explicitly disables that fallback.
        generation = copy.deepcopy(policy.model.generation_config)
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 0
        effective, _ = policy.model._prepare_generation_config(generation, use_model_defaults=False,
                                                               temperature=1.0, top_p=1.0, top_k=0)
        if (effective.temperature, effective.top_p, effective.top_k) != (1.0, 1.0, 0):
            raise RuntimeError('Effective sampler differs from the scored on-policy distribution')
        report['sampling'] = {'temperature': effective.temperature, 'top_p': effective.top_p,
                               'top_k': effective.top_k, 'use_model_defaults': False}
        scene = next(s for s in load_scenarios(ROOT / cfg['tasks_path'], 'train') if s['metadata']['difficulty'] == 'L0')
        env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
        turn = policy.sample(messages(env.reset(scene)))
        sample_lp = policy.log_prob_sum(turn).item()
        grad_lp = policy.log_prob_sum(turn, grad=True)
        agreement = abs(grad_lp.item() - sample_lp)
        if agreement > .05:
            raise RuntimeError(f'Train/eval scoring mismatch: {agreement}')
        (-grad_lp / cfg['loss_normalizer']).backward()
        parameters = [p for p in policy.model.parameters() if p.requires_grad]
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'], error_if_nonfinite=True))
        if not math.isfinite(norm) or norm == 0:
            raise RuntimeError('Gradient smoke has no finite nonzero LoRA gradient')
        optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'])
        previous = [p.detach().clone() for p in parameters]
        fixed_reference = {name: p.detach().clone() for name, p in policy.model.named_parameters()
                           if '.reference.' in name}
        optimizer.step()
        if not any(not torch.equal(p, old) for p, old in zip(parameters, previous)):
            raise RuntimeError('Optimizer did not change LoRA parameters')
        if any(not torch.equal(dict(policy.model.named_parameters())[name], old)
               for name, old in fixed_reference.items()):
            raise RuntimeError('The fixed initial-policy adapter was modified')
        if cfg.get('initial_adapter') and not fixed_reference:
            raise RuntimeError('Missing fixed initial-policy adapter')
        # Exercise reference switching as well as actor backward/scoring.
        reference_logprob = policy.log_prob_sum(turn, reference=True).item()
        if not math.isfinite(reference_logprob):
            raise RuntimeError('Nonfinite reference-policy score')
        report['gradient_smoke'] = {'nonzero_finite_gradient': True, 'optimizer_changed_parameters': True,
                                    'fixed_reference_unchanged': True,
                                    'reference_logprob_finite': True,
                                    'train_eval_logprob_difference': agreement, 'raw_output': turn['raw'],
                                    'note': 'Configuration smoke only, not a trained model score'}
        report['model'] = policy.info()
        report['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/rl_rloo.json')
    parser.add_argument('--remote', action='store_true')
    parser.add_argument('--model-smoke', action='store_true', help='Remote only: weights, backward, optimizer check')
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = {'static': static_checks(cfg), 'context': run_context(cfg)}
    if args.remote or args.model_smoke:
        result['remote'] = remote_checks(cfg, args.model_smoke)
        cfg = {**cfg, 'model_revision': result['remote']['resolved_revision']}
    cfg = {**cfg, 'output_root': 'outputs/rl_preflight'}
    run = create_run(cfg)
    (run / 'preflight.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    resolved = load_config(args.config)
    if 'remote' in result:
        resolved['model_revision'] = result['remote']['resolved_revision']
    (run / 'resolved_config.json').write_text(json.dumps(resolved, indent=2))
    print(json.dumps({'run_dir': str(run), 'static': result['static'],
                      'remote': result.get('remote'),
                      'resolved_config': str(run / 'resolved_config.json')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
