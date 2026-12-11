#!/usr/bin/env python3
"""Derive v2 pools by replaying and filtering the published v1 records."""

import argparse
from collections import Counter
from pathlib import Path

from build_rl_curriculum import ROOT, build_extra_scenes
from rl.core import digest
from rl.isolation import CompositionIsolation
from rl.pool_artifacts import CURRICULUM_VERSION, RECOVERY_VERSION, read_json, source_entry, write_pool
from rl.recovery import fingerprint, validate_pool_records

DATA = ROOT / 'data/datasets'


def profile(records, scenes):
    rows = [(tid, record) for tid, group in records.items() for record in group]
    return {'records': len(rows), 'scenes': len(records),
            'by_difficulty': dict(Counter(scenes[tid]['metadata']['difficulty'] for tid, _ in rows)),
            'scene_count_by_difficulty': dict(Counter(scenes[tid]['metadata']['difficulty'] for tid in records)),
            'by_category': dict(Counter(scenes[tid]['metadata']['category'] for tid, _ in rows)),
            'by_source': dict(Counter(record['source'] for _, record in rows)),
            'by_witness_steps': dict(sorted(Counter(record['witness_steps'] for _, record in rows).items()))}


def derive(recovery_output, curriculum_output):
    outputs = [ROOT / path for path in (recovery_output, curriculum_output)]
    if outputs[0].parent.resolve() == outputs[1].parent.resolve():
        raise ValueError('Recovery and Curriculum require separate pool directories')
    for path in outputs:
        if path.exists() or path.with_name('manifest.json').exists():
            raise FileExistsError(f'Choose a fresh pool directory: {path.parent}')

    tasks_path = DATA / 'multistep_v1/tasks.json'
    recipes_path = tasks_path.with_name('recipe_catalog.json')
    generation_path = ROOT / 'configs/multistep_v1.json'
    frozen_config = tasks_path.with_name('config.json')
    recovery_parent = DATA / 'recovery_v1/pool.json'
    curriculum_parent = DATA / 'rl_curriculum_v1/pool.json'
    tasks, catalog, generation = map(read_json, (tasks_path, recipes_path, generation_path))
    recovery, curriculum = map(read_json, (recovery_parent, curriculum_parent))
    isolation = CompositionIsolation(tasks, read_json(frozen_config))
    train = {s['task_id']: s for s in tasks if s['split'] == 'train'}
    if recovery['tasks_sha256'] != digest(tasks_path) or curriculum['tasks_sha256'] != digest(tasks_path):
        raise ValueError('Parent task SHA256 mismatch')
    if (recovery['catalog_sha256'] != fingerprint(catalog) or curriculum['recipes_sha256'] != digest(recipes_path)
            or curriculum['generation_config_sha256'] != digest(generation_path)
            or curriculum['source_recovery_sha256'] != digest(recovery_parent)
            or curriculum['recovery_records'] != recovery['records']
            or recovery['max_steps'] != curriculum['max_steps']):
        raise ValueError('Parent recipe, budget or recovery lineage mismatch')
    cfg = {'max_steps': recovery['max_steps'], 'rewards': {}}

    extras = curriculum['extra_scenes']
    isolation.check_extra_scenes(extras)
    reconstructed, attempts = build_extra_scenes(catalog, generation, len(extras), curriculum['seed'], isolation)
    if [{k: v for k, v in scene.items() if k != 'steps'} for scene in reconstructed] != extras:
        raise ValueError('Could not reproduce parent augmentation from its frozen generator inputs')
    scenes = {**train, **{s['task_id']: s for s in extras}}
    if set(curriculum['historical_success']) - train.keys():
        raise ValueError('Parent curriculum contains a non-training metric')
    rejections = []
    errors = validate_pool_records(recovery['records'], train, catalog, cfg, isolation, rejections=rejections)
    bridge_rejections = []
    bridges = validate_pool_records(curriculum['bridges'], scenes, catalog, cfg, isolation,
                                    bridge=True, rejections=bridge_rejections)

    def summary(before, after, scene_map, rejected):
        return {'before': profile(before, scene_map), 'retained': profile(after, scene_map),
                'replay_passed_before': sum(map(len, before.values())),
                'retained_replay_passed': sum(map(len, after.values())),
                'rejected_count': len(rejected),
                'rejected_by_reason': dict(Counter(row['reason'] for row in rejected))}

    metadata = {'method': 'replayed_and_filtered_published_v1', 'max_steps': cfg['max_steps'],
                'views': ['all', 'success'], 'reject_rule': 'either_view_contains_reserved_contiguous_segment'}
    sources = [source_entry(path) for path in (tasks_path, recipes_path, frozen_config)]
    history = {'source_rollouts_sha256': recovery['source_rollouts_sha256']}
    clean_recovery = {**recovery, 'records': errors}
    clean_recovery['statistics'] = {**recovery['statistics'], 'eligible_scenes': len(errors),
                                    'prefixes': sum(map(len, errors.values())),
                                    'sources': profile(errors, train)['by_source']}
    recovery_summary = {**summary(recovery['records'], errors, train, rejections),
                        'historical_hashes': history, 'rejections': rejections}
    write_pool(recovery_output, RECOVERY_VERSION, clean_recovery, [source_entry(recovery_parent), *sources],
               metadata, recovery_summary)

    clean_curriculum = {**curriculum, 'recovery_records': errors, 'bridges': bridges}
    clean_curriculum['statistics'] = {**curriculum['statistics'], 'bridge_scenarios': len(bridges),
                                      'bridge_prefixes': sum(map(len, bridges.values()))}
    curriculum_summary = {
        'errors': summary(curriculum['recovery_records'], errors, scenes, rejections),
        'bridges': summary(curriculum['bridges'], bridges, scenes, bridge_rejections),
        'extra_scenes_verified': len(extras), 'historical_prior_scenes': len(curriculum['historical_success']),
        'historical_hashes': {**history, 'source_metrics_sha256': curriculum['source_metrics_sha256'],
                              'source_recovery_sha256': curriculum['source_recovery_sha256']},
        'rejections': [{'pool': 'errors', **row} for row in rejections]
                      + [{'pool': 'bridges', **row} for row in bridge_rejections],
    }
    write_pool(curriculum_output, CURRICULUM_VERSION, clean_curriculum,
               [source_entry(curriculum_parent), source_entry(recovery_parent), source_entry(generation_path), *sources],
               {**metadata, 'augmentation_seed': curriculum['seed'], 'augmentation_count': len(extras),
                'reconstructed_attempts': attempts}, curriculum_summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recovery-output', default='data/datasets/recovery_v2/pool.json')
    parser.add_argument('--curriculum-output', default='data/datasets/rl_curriculum_v2/pool.json')
    args = parser.parse_args()
    derive(args.recovery_output, args.curriculum_output)
