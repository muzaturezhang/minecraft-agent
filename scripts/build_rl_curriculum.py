#!/usr/bin/env python3
"""Construct independent train variants and rule-verified suffix curricula."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dataset.scenario_generator import candidate, fingerprint, instructions, segments, signature
from rl.core import digest
from rl.environment import ToolEnvironment, compact
from rl.isolation import CompositionIsolation
from rl.pool_artifacts import CURRICULUM_VERSION, RECOVERY_VERSION, read_json, read_pool, source_entry, write_pool
from rl.recovery import fingerprint as state_hash, validate_pool_records


def build_extra_scenes(catalog, generation, count, seed, isolation):
    rng = random.Random(seed)
    seen = set(isolation.fingerprints)
    targets = [('B', 'crafting_table'), ('B', 'furnace'), ('D', 'iron_ingot'),
               ('D', 'cooked_beef'), ('C', 'iron_pickaxe'), ('E', 'wooden_pickaxe')]
    extra, attempts = [], 0
    while len(extra) < count:
        attempts += 1
        if attempts > max(10000, count * 3000):
            raise ValueError('Unable to fill isolated train augmentation')
        category, target = targets[len(extra) % len(targets)]
        difficulty = rng.choice(['L1', 'L2'])
        result = candidate({'category': category, 'target': target, 'difficulty': difficulty},
                           rng, generation, catalog)
        if result is None:
            continue
        goal, state, calls, map_id = result
        sig, fp = signature(calls), fingerprint(goal, state)
        if fp in seen or sig not in isolation.train_signatures or segments(sig) & isolation.reserved:
            continue
        if any(c['call']['arguments'].get('count', 1) > 64 for c in calls):
            continue
        seen.add(fp)
        phrases = instructions(goal)
        scene = {'task_id': f'train_curriculum_{category}_{target}_{difficulty}_{len(extra):04d}',
                 'scenario_group': fp, 'split': 'train', 'goal': goal, 'initial_state': state,
                 'instruction': phrases[0], 'language_variants': phrases[1:],
                 'steps': [{'tool': c['call']['name'], 'args': c['call']['arguments']} for c in calls],
                 'metadata': {'category': category, 'difficulty': difficulty, 'test_partition': None,
                              'map_template': map_id, 'semantic_fingerprint': fp,
                              'composition_signature': sig, 'source': 'independent train curriculum seed'}}
        extra.append(scene)
    return extra, attempts


def build(tasks, catalog, generation, metrics, recovery, count=600, seed=20261123):
    isolation = CompositionIsolation(tasks, generation)
    train = [t for t in tasks if t['split'] == 'train']
    extra, attempts = build_extra_scenes(catalog, generation, count, seed, isolation)
    extra_stripped = [{k: v for k, v in s.items() if k != 'steps'} for s in extra]
    isolation.check_extra_scenes(extra_stripped)
    cfg = {'max_steps': 12, 'rewards': {}}
    train_by_id = {s['task_id']: s for s in train}
    if recovery['max_steps'] != cfg['max_steps'] or recovery['catalog_sha256'] != state_hash(catalog):
        raise ValueError('Source recovery rules/budget mismatch')
    recovery_records = validate_pool_records(recovery['records'], train_by_id, catalog, cfg, isolation)
    bridges = {}
    for scene in train + extra:
        env = ToolEnvironment(catalog, 12)
        env.reset(scene)
        route = [{'raw': compact({'name': s['tool'], 'arguments': s['args']}), 'truncated': False}
                 for s in scene['steps']]
        records = []
        for i, call in enumerate(route):
            env.step(call['raw'])
            if env.history[-1]['status'] != 'success':
                raise ValueError('Reference replay failed')
            remaining = len(route) - i - 1
            if not env.done and 1 <= remaining <= 3:
                isolation.check_prefix(scene, 'train_reference_prefix', env.history)
                records.append({'task_id': scene['task_id'], 'kind': 'reference_bridge',
                                'source': 'train_reference_prefix', 'calls': route[:i + 1],
                                'state_sha256': state_hash(env.state), 'history_sha256': state_hash(env.history),
                                'witness_steps': remaining})
        if not env.success:
            raise ValueError('Reference does not complete original goal')
        if records:
            bridges[scene['task_id']] = records
    ids = {s['task_id'] for s in train}
    priors = {}
    for row in metrics:
        if row['task_id'] not in ids:
            raise ValueError('Historical metrics must come from train')
        priors[row['task_id']] = row['success_rate']
    return {'extra_scenes': extra_stripped, 'bridges': bridges, 'historical_success': priors,
            'recovery_records': recovery_records, 'seed': seed, 'max_steps': 12,
            'statistics': {'original_train': len(train), 'extra_train': len(extra),
                           'bridge_scenarios': len(bridges), 'bridge_prefixes': sum(map(len, bridges.values())),
                           'attempts': attempts, 'semantic_duplicates': 0, 'heldout_composition_overlap': 0,
                           'novel_target_leakage': 0}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics', required=True)
    p.add_argument('--count', type=int, default=600)
    p.add_argument('--recovery', default='data/datasets/recovery_v2/pool.json')
    p.add_argument('--output', default='data/datasets/rl_curriculum_v2/pool.json')
    args = p.parse_args()
    tasks_path = ROOT / 'data/datasets/multistep_v1/tasks.json'
    recipes_path = ROOT / 'data/datasets/multistep_v1/recipe_catalog.json'
    recovery_path = ROOT / args.recovery
    recovery, _ = read_pool(recovery_path, RECOVERY_VERSION)
    if recovery['tasks_sha256'] != digest(tasks_path):
        raise ValueError('Source recovery data version mismatch')
    generation = tasks_path.with_name('config.json')
    result = build(read_json(tasks_path), read_json(recipes_path), read_json(generation),
                   [json.loads(s) for s in Path(args.metrics).read_text(encoding='utf-8').splitlines() if s],
                   recovery, args.count)
    result.update(tasks_sha256=digest(tasks_path), recipes_sha256=digest(recipes_path),
                  source_metrics_sha256=digest(args.metrics), source_recovery_sha256=digest(recovery_path),
                  generator_sha256=digest(__file__), generation_config_sha256=digest(generation))
    write_pool(args.output, CURRICULUM_VERSION, result,
               [source_entry(recovery_path), source_entry(tasks_path), source_entry(recipes_path),
                source_entry(generation), source_entry(args.metrics, required=False)],
               {'method': 'rebuild_from_metrics', 'extra_count': args.count, 'seed': result['seed'], 'max_steps': 12},
               result['statistics'])
    print(json.dumps(result['statistics']))


if __name__ == '__main__':
    main()
