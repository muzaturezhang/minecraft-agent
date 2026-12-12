"""Fresh on-policy, episode-level RLOO. One optimizer update per sampled group.

This implements REINFORCE with leave-one-out baselines, not TRL's Trainer,
PPO clipping or repeated optimization of stale rollouts. Environment/goal
checks are non-differentiable. Only sampled assistant tokens are rescored.
"""
from __future__ import annotations

import copy
import json
import os
import random
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .core import (ROOT, adapter_identities, advantages, create_run, curriculum_pool,
                   load_config, require_remote, run_context, stratified_subset, training_scene)
from .environment import ToolEnvironment, load_scenarios, messages
from .recovery import RecoveryPool, restore
from .curriculum import AdaptiveCurriculum
from .stepwise import branch_group, credit
from .batching import length_batches, objective_items
from .isolation import rollout_exposure
from .pool_artifacts import isolation_for
from .checkpointing import (ResumeRejected, admit_resume, build_manifest, config_sha256,
                            data_sha256, publish_checkpoint, run_artifact_hashes,
                            verify_checkpoint, write_manifest)


def rollout(policy, scene, catalog, cfg, instruction, greedy=False, ablation='none', recovery_record=None):
    env = ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards'])
    observation = restore(env, scene, instruction, recovery_record)
    turns, infos = [], []
    while not env.done:
        turn = policy.sample(messages(observation, ablation), greedy=greedy)
        observation, reward, _, info = env.step(turn['raw'], turn['truncated'])
        turn['environment_reward'] = reward
        turns.append(turn)
        infos.append(info)
    return {'turns': turns, 'reward': env.total_reward, 'success': env.success,
            'steps': len(turns), 'infos': infos, 'history': env.history,
            'generated_tokens': sum(len(t.get('completion_ids') or []) for t in turns)}


def rollout_group(policy, scene, catalog, cfg, instruction, recovery_record=None):
    if not cfg.get('batch_rollouts', False):
        return [rollout(policy, scene, catalog, cfg, instruction, recovery_record=recovery_record) for _ in range(cfg['group_size'])]
    envs = [ToolEnvironment(catalog, cfg['max_steps'], cfg['rewards']) for _ in range(cfg['group_size'])]
    observations = [restore(env, scene, instruction, recovery_record) for env in envs]
    episodes = [{'turns': [], 'infos': []} for _ in envs]
    while any(not env.done for env in envs):
        active = [i for i, env in enumerate(envs) if not env.done]
        turns = policy.sample_batch([messages(observations[i]) for i in active])
        if len(turns) != len(active):
            raise ValueError('Generation batch does not match active environments')
        for i, turn in zip(active, turns):
            before = copy.deepcopy(envs[i]) if cfg.get('credit_assignment') == 'stepwise_branch' else None
            observations[i], reward, _, info = envs[i].step(turn['raw'], turn['truncated'])
            turn['environment_reward'] = reward
            turn['remaining_steps'] = cfg['max_steps'] - (len(envs[i].history)-1)
            if cfg.get('credit_assignment') == 'recovery_local' and info['error'] and not envs[i].done and len(envs[i].history) <= cfg.get('branch_max_prefix',6):
                turn['_branch_env'] = copy.deepcopy(envs[i])
            if before is not None and info['error'] and len(before.history) <= cfg.get('branch_max_prefix', 6):
                turn['_branch_env'] = before
            episodes[i]['turns'].append(turn)
            episodes[i]['infos'].append(info)
    for episode, env in zip(episodes, envs):
        episode.update(reward=env.total_reward, success=env.success,
                       steps=len(episode['turns']), history=env.history)
    return episodes


def evaluate(policy, scenes, catalog, cfg, ablation='none', variant=0):
    records = []
    for scene in scenes:
        instruction = [scene['instruction'], *scene['language_variants']][variant]
        episode = rollout(policy, scene, catalog, cfg, instruction, greedy=True, ablation=ablation)
        records.append({'task_id': scene['task_id'], 'difficulty': scene['metadata']['difficulty'],
                        'test_partition': scene['metadata']['test_partition'],
                        **{k: v for k, v in episode.items() if k != 'turns'}})
    def summarize(rows):
        infos = [i for row in rows for i in row['infos']]
        return {'scenarios': len(rows), 'success_rate': sum(r['success'] for r in rows) / len(rows),
                'mean_steps': sum(r['steps'] for r in rows) / len(rows),
                'mean_reward': sum(r['reward'] for r in rows) / len(rows),
                'schema_valid_rate': sum(i['schema_valid'] for i in infos) / len(infos),
                'execution_valid_rate': sum(i['execution_valid'] for i in infos) / len(infos)}
    summary = summarize(records)
    summary['by_difficulty'] = {k: summarize([r for r in records if r['difficulty'] == k])
                                for k in sorted({r['difficulty'] for r in records})}
    summary['by_partition'] = {str(k): summarize([r for r in records if r['test_partition'] == k])
                               for k in sorted({r['test_partition'] for r in records}, key=str)}
    return summary, records


def group_epilogue(*, update, total_updates, pause_file, validate, check_stop, pause):
    """Finish a group in a fixed order: validation/best, stop thresholds, pause.

    A pause request must never skip the periodic validation, best-checkpoint
    update or the abort thresholds, and it must never turn a group that should
    stop the run into a resumable pause.
    """
    if validate is not None:
        validate()
    check_stop()
    if pause_file and update < total_updates and Path(pause_file).exists():
        pause()
        return True
    return False


def train(cfg, resume=None, config_path=None):
    require_remote()
    if not cfg.get('model_revision'):
        raise ValueError('Run remote preflight and use its resolved_config.json to pin model weights')
    import torch
    from .policy import Policy

    resume_source = str(resume) if resume else None
    env_run_id = os.environ.get('MC_RUN_ID')
    supervisor_sha256 = os.environ.get('MC_SUPERVISOR_SHA256')
    context = run_context(cfg)
    source_sha256 = context['sha256']
    identities = adapter_identities(cfg)
    actor_sha256 = (identities.get('actor') or {}).get('adapter_sha256')
    reference_sha256 = (identities.get('reference') or {}).get('adapter_sha256')
    data_hash = data_sha256(cfg, source_sha256)
    run_id = env_run_id
    admission = None
    saved = None
    if resume:
        admission = admit_resume(
            resume, cfg=cfg, expected_run_id=env_run_id,
            expected_config_sha256=config_sha256(cfg),
            expected_source_sha256=source_sha256,
            expected_data_sha256=data_hash,
            expected_actor_sha256=actor_sha256,
            expected_reference_sha256=reference_sha256,
            expected_supervisor_sha256=supervisor_sha256,
            create_snapshot=True)
        admission.require()
        saved = admission.state
        run_id = admission.run_id
        actor_sha256 = admission.manifest.get('actor_sha256')
        reference_sha256 = admission.manifest.get('reference_sha256')
        data_hash = admission.manifest.get('data_sha256')
        resume = admission.snapshot_dir
    if not run_id:
        run_id = uuid.uuid4().hex
    context['run_id'] = run_id
    context['supervisor_sha256'] = supervisor_sha256
    context['actor_sha256'] = actor_sha256
    context['reference_sha256'] = reference_sha256
    context['data_sha256'] = data_hash
    rng = random.Random(cfg['seed'])
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    scenes = stratified_subset(load_scenarios(ROOT / cfg['tasks_path'], 'train'),
                               cfg['train_scene_limit'], random.Random(cfg['seed']))
    valid = stratified_subset(load_scenarios(ROOT / cfg['tasks_path'], 'valid'),
                              cfg['validation']['scene_limit'], random.Random(cfg['seed'] + 1))
    catalog = json.loads((ROOT / cfg['recipes_path']).read_text())
    isolation = isolation_for(cfg)
    recovery = RecoveryPool(ROOT / cfg['recovery_pool_path'], scenes, catalog, cfg, isolation) if cfg.get('recovery_pool_path') else None
    start, best_success, zero_signal, no_success = 1, -1.0, 0, 0
    optimizer_steps = 0
    if saved:
        start, best_success = saved['update'] + 1, saved['best_success']
        optimizer_steps = saved['optimizer_steps']
        rng.setstate(saved['python_rng'])
        zero_signal, no_success = saved['zero_signal'], saved['no_success']
    adaptive = AdaptiveCurriculum(scenes, catalog, cfg, saved.get('adaptive_curriculum') if saved else None,
                                  isolation=isolation) if cfg.get('adaptive_curriculum_path') else None
    policy = Policy(cfg, adapter=resume)
    if resume:
        verified = verify_checkpoint(
            resume, cfg=cfg, expected_name=admission.manifest['name'],
            expected_update=admission.info.get('update'), expected_run_id=run_id,
            expected_config_sha256=config_sha256(cfg),
            expected_source_sha256=source_sha256, expected_data_sha256=data_hash,
            expected_actor_sha256=actor_sha256,
            expected_reference_sha256=reference_sha256,
            expected_supervisor_sha256=supervisor_sha256)
        if not verified['valid']:
            raise ResumeRejected('checkpoint changed before model load',
                                 verified['errors'], verified)
        loaded_actor = (policy.adapters.get('actor') or {}).get('adapter_sha256')
        if loaded_actor != verified['adapter_sha256']:
            raise ResumeRejected(
                'loaded adapter differs from verified snapshot',
                [f'loaded={loaded_actor}', f'verified={verified["adapter_sha256"]}'], verified)
    if start > cfg['updates']:
        raise ValueError('The checkpoint already reached the configured update count')
    optimizer = torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],
                                 lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    seen_scenes = set(saved.get('seen_scene_ids', [])) if saved else set()
    run = None
    try:
        run = create_run(cfg)
        context['model'] = policy.info()
        context['execution'] = {'score_batch_size': int(os.environ.get('MC_SCORE_BATCH_SIZE','1')),
                                'gradient_batch_size': int(os.environ.get('MC_GRAD_BATCH_SIZE','1'))}
        context['training_scenario_ids'] = [s['task_id'] for s in scenes]
        context['validation_scenario_ids'] = [s['task_id'] for s in valid]
        if adaptive:
            context['training_scenario_ids'] = sorted(adaptive.scenes)
            context['adaptive_curriculum'] = {'original_scenes': len(scenes), 'eligible_scenes': len(adaptive.scenes),
                                              'group_mix': {'hard': .5, 'bridge': .3, 'uniform': .2}}
        context['resume_from'] = resume_source
        context['resume_snapshot'] = resume if resume_source else None
        if recovery:
            context['recovery_scene_ids'] = sorted(recovery.selected)
        if cfg.get('actor_adapter'):
            from .core import digest
            context['actor_adapter'] = cfg['actor_adapter']
            context['actor_adapter_sha256'] = {p.name: digest(p) for p in sorted(Path(cfg['actor_adapter']).glob('adapter*'))}
        if config_path:
            from .core import digest
            context['config_source_sha256'] = digest(config_path)
        (run / 'run_context.json').write_text(json.dumps(context, ensure_ascii=False, indent=2))
        (run / 'config.json').write_text(json.dumps(cfg, indent=2))

        def checkpoint(name, update):
            def write(directory):
                policy.save(directory)
                torch.save({'optimizer': optimizer.state_dict(), 'update': update,
                            'best_success': best_success, 'config': cfg, 'python_rng': rng.getstate(),
                            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                            'zero_signal': zero_signal, 'no_success': no_success,
                            'seen_scene_ids': sorted(seen_scenes),
                            'adaptive_curriculum': adaptive.snapshot() if adaptive else None,
                            'scheduler': None, 'run_id': run_id,
                            'optimizer_steps': optimizer_steps,
                            'actor_sha256': actor_sha256,
                            'reference_sha256': reference_sha256,
                            'data_sha256': data_hash,
                            'supervisor_sha256': supervisor_sha256,
                            'source_sha256': source_sha256}, directory / 'training_state.pt')
                write_manifest(directory, build_manifest(
                    directory, name, update, cfg, source_sha256, run_id=run_id,
                    actor_sha256=actor_sha256, reference_sha256=reference_sha256,
                    data_sha256=data_hash, supervisor_sha256=supervisor_sha256,
                    optimizer_steps=optimizer_steps))
            publish_checkpoint(run, name, write)

        def run_validation(update):
            nonlocal best_success
            # Isolate validation RNG from subsequent training samples/generation.
            cuda_rng, cpu_rng = torch.cuda.get_rng_state_all(), torch.get_rng_state()
            summary, records = evaluate(policy, valid, catalog, cfg)
            torch.cuda.set_rng_state_all(cuda_rng)
            torch.set_rng_state(cpu_rng)
            (run / f'validation_{update}.json').write_text(json.dumps(
                {'metrics': summary, 'episodes': records}, ensure_ascii=False, indent=2))
            if summary['success_rate'] > best_success:
                best_success = summary['success_rate']
                checkpoint(f'best_{update}', update)

        def check_stop_thresholds():
            if zero_signal >= cfg['abort_after_zero_signal_groups']:
                raise RuntimeError('Repeated identical group returns: no learning signal. '
                                   'Inspect rollouts before increasing the training budget.')
            if no_success >= cfg.get('abort_after_no_success_groups', 40):
                raise RuntimeError('No completed task in recent groups. Inspect formatting/rewards '
                                   'and consider a smaller curriculum or separate SFT warm start.')

        def request_pause(update):
            checkpoint(f'checkpoint_pause_{update}', update)
            try:
                request = json.loads(Path(pause_file).read_text())
            except (OSError, ValueError):
                request = {'reason': 'unreadable pause request'}
            target = run / 'pause_state.json'
            target.with_name(target.name + '.tmp').write_text(json.dumps(
                {'update': update, 'checkpoint': f'checkpoint_pause_{update}', 'request': request},
                ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(target.with_name(target.name + '.tmp'), target)
            print(json.dumps({'event': 'paused_at_group_boundary', 'update': update}), flush=True)

        metrics_written = 0

        print(f'RUN_DIR={run}', flush=True)
        pause_file = os.environ.get('MC_PAUSE_FILE')
        for update in range(start, cfg['updates'] + 1):
            tick = time.monotonic()
            scene, curriculum_record, curriculum_info = adaptive.choose(update, rng) if adaptive else (training_scene(scenes, update, cfg, rng), None, None)
            seen_scenes.add(scene['task_id'])
            instruction = rng.choice([scene['instruction'], *scene['language_variants']])
            # Same scene and same wording for all members of a group.
            recovery_record = curriculum_record if adaptive else (recovery.choose(scene, update) if recovery else None)
            group = rollout_group(policy, scene, catalog, cfg, instruction, recovery_record)
            persistence = adaptive.observe(scene, group, curriculum_info) if adaptive else []
            stepwise = cfg.get('credit_assignment') in {'stepwise_branch','recovery_local'}
            local, anchor = branch_group(policy, group, cfg, rng) if stepwise else ([], None)
            rollout_seconds = time.monotonic() - tick
            score_tick = time.monotonic()
            coefficients, scores, sampled_kl = credit(group, policy, cfg, stepwise)
            adv = advantages(scores)
            local_coefficients, local_scores = [], []
            if local:
                local_coefficients, local_scores, _ = credit(local, policy, cfg, True)
            signal = any(abs(a)>1e-8 for row in coefficients for a in row)
            signal = signal or any(abs(row[0])>1e-8 for row in local_coefficients)
            zero_signal = 0 if signal or all(e['success'] for e in group) else zero_signal + 1
            no_success = 0 if any(e['success'] for e in group) else no_success + 1
            scoring_seconds = time.monotonic() - score_tick
            backward_tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_value, grad_norm = 0.0, 0.0
            items = []
            if signal:
                items = objective_items(group, coefficients, local, local_coefficients,
                                        cfg.get('branch_weight',.5),
                                        shared_local=cfg.get('credit_assignment')=='recovery_local')
                batch_size=int(os.environ.get('MC_GRAD_BATCH_SIZE','1'))
                for chunk in length_batches(items,batch_size,lambda pair:pair[0]):
                    turns=[pair[0] for _,pair in chunk]
                    weights=[pair[1] for _,pair in chunk]
                    if batch_size==1:
                        loss = -weights[0]*policy.log_prob_sum(turns[0],grad=True)
                    else:
                        logp=policy.log_prob_sums(turns,grad=True)
                        loss=-(logp*torch.tensor(weights,device=logp.device,dtype=logp.dtype)).sum()
                    loss=loss/(cfg['group_size']*cfg['loss_normalizer'])
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite policy loss')
                    loss.backward();loss_value+=loss.item()
                parameters = [p for p in policy.model.parameters() if p.requires_grad]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg['max_grad_norm'],
                                                                error_if_nonfinite=True))
                optimizer.step()
                optimizer_steps += 1
            infos = [i for e in group for i in e['infos']]
            metrics = {'update': update, 'task_id': scene['task_id'],
                       'recovery_start': recovery_record is not None,
                       'prefix_steps': len(recovery_record['calls']) if recovery_record else 0,
                       'unique_train_scenes_seen': len(seen_scenes), 'train_scenes': len(adaptive.scenes) if adaptive else len(scenes),
                       'curriculum_sampling': curriculum_info,
                       'difficulty': scene['metadata']['difficulty'], 'loss': loss_value,
                       'gradient_norm': grad_norm, 'signal_group': signal,
                       'success_rate': sum(e['success'] for e in group) / len(group),
                       'mean_reward': sum(e['reward'] for e in group) / len(group),
                       'mean_regularized_return': sum(scores) / len(scores),
                       'mean_sampled_log_ratio': sum(sampled_kl) / len(group),
                       'schema_valid_rate': sum(i['schema_valid'] for i in infos) / len(infos),
                       'execution_valid_rate': sum(i['execution_valid'] for i in infos) / len(infos),
                       'mean_steps': sum(e['steps'] for e in group) / len(group),
                       'seconds': time.monotonic() - tick,
                       'rollout_seconds': rollout_seconds, 'scoring_seconds': scoring_seconds,
                       'backward_seconds': time.monotonic()-backward_tick,
                       'execution': context['execution'],
                       'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
                       'credit_assignment': cfg.get('credit_assignment', 'episode'),
                       'branch_episodes': len(local),
                       'branch_success_rate': sum(e['success'] for e in local)/len(local) if local else None,
                       'sampled_calls': sum(e['steps'] for e in group+local),
                       'branch_anchor': anchor,
                       'branch_first_advantages': [row[0] for row in local_coefficients],
                       'branch_first_rewards': [e['turns'][0]['environment_reward'] for e in local],
                       'conditional_main_turns': sum(t.get('conditional_group_size',0)>1 for e in group for t in e['turns']),
                       'conditional_local_turns': sum(t.get('conditional_group_size',0)>1 for e in local for t in e['turns']),
                       'generated_tokens': sum(len(t['completion_ids']) for e in group+local for t in e['turns']),
                       'turn_credit': [[{'reward': t['environment_reward'], 'kl': t['sampled_log_ratio'],
                                        'return_to_go': t['return_to_go'], 'advantage': a,
                                        'conditional_group_size':t.get('conditional_group_size',0)}
                                       for t,a in zip(e['turns'], row)] for e,row in zip(group,coefficients)]}
            with (run / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + '\n')
            with (run / 'rollouts.jsonl').open('a') as f:
                exposure = rollout_exposure(isolation, group, local, items, persistence)
                f.write(json.dumps({'update': update, 'task_id': scene['task_id'],
                                    'recovery_prefix': recovery_record,
                                    'curriculum_sampling': curriculum_info,
                                    'composition_exposure': exposure,
                                    'instruction': instruction, 'advantages': adv,
                                    'branch_anchor': anchor, 'branch_scores': local_scores,
                                    'branch_episodes': [{k:v for k,v in e.items() if k!='turns'} for e in local],
                                    'episodes': [{k: v for k, v in e.items() if k != 'turns'} for e in group]},
                                   ensure_ascii=False) + '\n')
            metrics_written += 1
            print(json.dumps(metrics), flush=True)
            if update % cfg['checkpoint_every_updates'] == 0 or update == cfg['updates']:
                checkpoint(f'checkpoint_{update}', update)
            paused = group_epilogue(
                update=update, total_updates=cfg['updates'], pause_file=pause_file,
                validate=(lambda u=update: run_validation(u))
                if update % cfg['validation']['every_updates'] == 0 else None,
                check_stop=check_stop_thresholds,
                pause=lambda u=update: request_pause(u))
            if paused:
                return run
        final_name = f'checkpoint_{cfg["updates"]}'
        final_info = verify_checkpoint(
            run / final_name, cfg=cfg, expected_run_id=run_id,
            expected_config_sha256=config_sha256(cfg),
            expected_source_sha256=source_sha256,
            expected_data_sha256=data_hash,
            expected_actor_sha256=actor_sha256,
            expected_reference_sha256=reference_sha256,
            expected_supervisor_sha256=supervisor_sha256)
        if not final_info['valid']:
            raise RuntimeError('final checkpoint failed verification: '
                               + '; '.join(final_info['errors'][:10]))
        complete = {
            'schema_version': 1,
            'completed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'run_id': run_id,
            'updates': cfg['updates'],
            'total_groups': cfg['updates'],
            'completed_groups': list(range(1, cfg['updates'] + 1)),
            'resume_from': resume_source,
            'resume_start_group': start,
            'remaining_groups': cfg['updates'] - start + 1,
            'first_update': start,
            'last_update': cfg['updates'],
            'metrics_rows': metrics_written,
            'rollouts_rows': metrics_written,
            'optimizer_steps': optimizer_steps,
            'config_sha256': config_sha256(cfg),
            'source_sha256': source_sha256,
            'data_hash': data_hash,
            'actor_hash': actor_sha256,
            'reference_hash': reference_sha256,
            'supervisor_hash': supervisor_sha256,
            'final_checkpoint': final_name,
            'final_checkpoint_sha256': final_info['manifest_sha256'],
            'final_adapter_sha256': final_info['adapter_sha256'],
        }
        complete_tmp = run / 'run_complete.json.tmp'
        complete_tmp.write_text(json.dumps(complete, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(complete_tmp, run / 'run_complete.json')
        return run
    except Exception as exc:
        if run is not None:
            (run / 'failure.json').write_text(json.dumps({'type': type(exc).__name__, 'error': str(exc)}))
        raise
    finally:
        if admission is not None and admission.cleanup_root:
            shutil.rmtree(admission.cleanup_root, ignore_errors=True)
