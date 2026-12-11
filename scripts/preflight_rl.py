#!/usr/bin/env python3
"""Static preparation locally; tokenizer/GPU/gradient smoke checks remotely."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import ROOT, adapter_identities, create_run, digest, load_config, require_remote, run_context
from rl.environment import ToolEnvironment, compact, load_scenarios, messages, parse_call
from rl.curriculum import AdaptiveCurriculum
from rl.pool_artifacts import isolation_for
from rl.recovery import RecoveryPool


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
    pools = {}
    if cfg.get('recovery_pool_path') or cfg.get('adaptive_curriculum_path'):
        train = [scene for scene in tasks if scene['split'] == 'train']
        isolation = isolation_for(cfg)
        if cfg.get('recovery_pool_path'):
            recovery = RecoveryPool(cfg['recovery_pool_path'], train, catalog, cfg, isolation)
            pools['recovery'] = {**recovery.manifest,
                                 'prefix_replays_passed': sum(map(len, recovery.records.values()))}
        if cfg.get('adaptive_curriculum_path'):
            curriculum = AdaptiveCurriculum(train, catalog, cfg, isolation=isolation)
            pools['curriculum'] = {**curriculum.manifest,
                                   'error_replays_passed': sum(map(len, curriculum.errors.values())),
                                   'bridge_replays_passed': sum(map(len, curriculum.bridges.values()))}
        for pool in pools.values():
            pool['isolation_verified'] = {'all': 0, 'success': 0}
            # Detailed rejected records belong to the build manifest, not console output.
            pool['summary'] = {key: value for key, value in pool['summary'].items() if key != 'rejections'}
    return {'scenario_counts': counts, 'reference_replays_passed': replayed, 'pools': pools,
            'max_steps': cfg['max_steps'], 'frozen_data_changed': False,
            'frozen_files_hash_verified': len(manifest['sha256']),
            'scope': 'software/rule checks only; no model is loaded or evaluated'}


def mounted_adapter_sha256(policy, role, name, verify_source=False):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load

    state = get_peft_model_state_dict(policy.model, adapter_name=name, save_embedding_layers=False)
    state = {key: value.detach().cpu().contiguous() for key, value in state.items()}
    if not state:
        raise RuntimeError(f'Missing mounted {role} adapter tensors')
    source = policy.adapters[role]
    if verify_source and source:
        weights = Path(source['adapter_path']) / 'adapter_model.safetensors'
        payload = weights.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source['adapter_sha256']:
            raise RuntimeError(f'{role} adapter file changed during preflight: {weights}')
        saved = load(payload)
        if state.keys() != saved.keys():
            raise RuntimeError(f'Mounted {role} adapter keys differ from {weights}')
        # PEFT 0.15.2 copies the second adapter through the base layer's BF16
        # dtype before upcasting it. Compare exact values after that conversion.
        torch = policy.torch
        bf16_reference = role == 'reference' and policy.model.get_input_embeddings().weight.dtype == torch.bfloat16
        for key, tensor in state.items():
            expected = saved[key]
            if torch.equal(tensor, expected):
                continue
            if bf16_reference and torch.equal(tensor, expected.to(torch.bfloat16)):
                continue
            raise RuntimeError(f'Mounted {role} adapter tensor {key} differs from {weights}')
    checksum = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        checksum.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        checksum.update(tensor.reshape(-1).view(policy.torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def check_model(policy, cfg, catalog, variant):
    torch = policy.torch
    if policy.model.active_adapter != 'default':
        raise RuntimeError('Actor must be active before generation')
    actor_before = mounted_adapter_sha256(policy, 'actor', 'default', verify_source=True)
    reference_before = None
    if policy.reference_adapter:
        reference_before = mounted_adapter_sha256(policy, 'reference', policy.reference_adapter, verify_source=True)

    # HF >=4.50 can override generic sampler defaults unless explicitly disabled.
    generation = copy.deepcopy(policy.model.generation_config)
    generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 0
    effective, _ = policy.model._prepare_generation_config(
        generation, use_model_defaults=False, temperature=1.0, top_p=1.0, top_k=0)
    if (effective.temperature, effective.top_p, effective.top_k) != (1.0, 1.0, 0):
        raise RuntimeError('Effective sampler differs from the scored on-policy distribution')
    scene = next(s for s in load_scenarios(ROOT / cfg['tasks_path'], 'train') if s['metadata']['difficulty'] == 'L0')
    instruction = [scene['instruction'], *scene['language_variants']][variant]
    env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
    turn = policy.sample(messages(env.reset(scene, instruction)))
    if not turn['completion_ids']:
        raise RuntimeError('Actor produced no completion tokens')
    if policy.adapters['actor'] and policy.adapters['actor']['expected_adapter_sha256']:
        if turn['truncated']:
            raise RuntimeError('Actor tool call did not end within the generation limit')
        parse_call(turn['raw'])

    reference_logprob = policy.log_prob_sum(turn, reference=True).item()
    if not math.isfinite(reference_logprob):
        raise RuntimeError('Nonfinite reference-policy score')
    if policy.model.active_adapter != 'default':
        raise RuntimeError('Actor was not restored after reference scoring')
    sample_lp = policy.log_prob_sum(turn).item()
    grad_lp = policy.log_prob_sum(turn, grad=True)
    agreement = abs(grad_lp.item() - sample_lp)
    if not math.isfinite(agreement) or agreement > .05:
        raise RuntimeError(f'Train/eval scoring mismatch: {agreement}')

    named_parameters = dict(policy.model.named_parameters())
    trainable = [(name, p) for name, p in named_parameters.items() if p.requires_grad]
    if not trainable or any('.default.' not in name for name, _ in trainable):
        raise RuntimeError('Only the actor adapter may be trainable')
    parameters = [p for _, p in trainable]
    (-grad_lp / cfg['loss_normalizer']).backward()
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'], error_if_nonfinite=True))
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError('Gradient smoke has no finite nonzero actor gradient')
    optimizer = torch.optim.AdamW(parameters, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    optimizer.step()
    if mounted_adapter_sha256(policy, 'actor', 'default') == actor_before:
        raise RuntimeError('Optimizer did not update the actor adapter')
    reference_after = None
    if policy.reference_adapter:
        if any(p.grad is not None or p.requires_grad for name, p in named_parameters.items() if '.reference.' in name):
            raise RuntimeError('The reference adapter must remain frozen and gradient-free')
        reference_after = mounted_adapter_sha256(policy, 'reference', policy.reference_adapter, verify_source=True)
        if reference_before != reference_after:
            raise RuntimeError('The reference adapter changed in memory')
    if policy.model.active_adapter != 'default':
        raise RuntimeError('Actor must remain active after the model smoke check')
    return {
        'sampling': {'temperature': effective.temperature, 'top_p': effective.top_p,
                     'top_k': effective.top_k, 'use_model_defaults': False},
        'gradient_smoke': {
            'nonzero_finite_gradient': True, 'actor_gradient_norm': norm, 'optimizer_changed_parameters': True,
            'actor_active_after_smoke': True, 'raw_output': turn['raw'], 'generated_tokens': len(turn['completion_ids']),
            'train_eval_logprob_difference': agreement, 'reference_logprob': reference_logprob,
            'reference_logprob_finite': True,
            'mounted_actor_matches_source': bool(policy.adapters['actor']),
            'mounted_reference_matches_source': bool(policy.adapters['reference']),
            'fixed_reference_unchanged': True if reference_before is not None else None,
            'reference_gradients_empty': True if reference_before is not None else None,
            'reference_tensor_sha256_before': reference_before,
            'reference_tensor_sha256_after': reference_after,
            'note': 'One in-memory optimizer step; no checkpoint is written',
        },
    }


def remote_checks(cfg, model_smoke=False):
    require_remote()
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError('Use Python 3.10–3.12 for the pinned dependency stack')
    versions = {}
    for line in (ROOT / 'configs/requirements_rl.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        package, wanted = line.split('==')
        found = importlib.metadata.version(package)
        versions[package] = found
        if found.split('+')[0] != wanted:
            raise RuntimeError(f'{package} is {found}, expected {wanted}; use a separate environment')
    import torch
    from rl.policy import Policy, load_tokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Remote CUDA GPU unavailable')
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    variant = cfg['validation'].get('instruction_variant', 0)
    policy = Policy(cfg) if model_smoke else None
    tok, revision = (policy.tokenizer, policy.tokenizer_revision) if policy else load_tokenizer(cfg)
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
    report = {'gpu': torch.cuda.get_device_name(),
              'gpu_total_bytes': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
              'bf16_supported': torch.cuda.is_bf16_supported(), 'resolved_revision': revision,
              'cuda_available': True, 'versions': versions, 'instruction_variant': variant,
              'tokenizer_revision': revision,
              'tokenizer_prompt_checks': checked,
              'prompt_tokens': {'min': lengths[0], 'median': lengths[len(lengths)//2],
                                'p95': lengths[int((len(lengths)-1)*.95)], 'max': lengths[-1]}}
    if policy:
        report.update(check_model(policy, cfg, catalog, variant))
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
    adapters = adapter_identities(cfg)
    result = {'adapters': adapters, 'static': static_checks(cfg), 'context': run_context(cfg)}
    if args.remote or args.model_smoke:
        result['remote'] = remote_checks(cfg, args.model_smoke)
        cfg = {**cfg, 'model_revision': result['remote']['resolved_revision']}
    run = create_run({**cfg, 'output_root': 'outputs/rl_preflight'})
    (run / 'preflight.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (run / 'resolved_config.json').write_text(json.dumps(cfg, indent=2))
    print(json.dumps({'run_dir': str(run), 'adapters': adapters, 'static': result['static'],
                      'remote': result.get('remote'),
                      'resolved_config': str(run / 'resolved_config.json')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
