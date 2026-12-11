#!/usr/bin/env python3
"""Independently replay and scan the frozen datasets with generator signatures."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from build_rl_curriculum import ROOT, build_extra_scenes
from dataset.scenario_generator import audit, fingerprint, segments, signature
from rl.core import digest, load_config, training_scene
from rl.curriculum import AdaptiveCurriculum
from rl.environment import ToolEnvironment, compact
from rl.isolation import CompositionIsolation
from rl.recovery import fingerprint as replay_hash

DATA = ROOT / 'data/datasets'


def read(path):
    return json.loads(Path(path).read_bytes())


def scan_history(history, reserved):
    """Independent scanner: use segments for membership and slice to count occurrences."""
    views = {}
    for view in ('all', 'success'):
        calls = [{'call': row['tool_call']} for row in history if row['tool_call'] is not None
                 and (view == 'all' or row['status'] == 'success')]
        hits = segments(signature(calls)) & reserved
        counts = Counter()
        if hits:
            lengths = {len(json.loads(sig)) for sig in hits}
            for size in lengths:
                for offset in range(len(calls) - size + 1):
                    candidate = signature(calls[offset:offset + size])
                    if candidate in hits:
                        counts[candidate] += 1
        views[view] = dict(counts)
    return views


def profile(rows, reserved):
    totals = Counter()
    hit_rows = []
    for row in rows:
        scene = row['scene']
        difficulty, category = scene['metadata']['difficulty'], scene['metadata']['category']
        totals.update([(difficulty, category, row['source'], row['error'], row['witness_steps'])])
        counts = scan_history(row['history'], reserved)
        if any(counts.values()):
            hit_rows.append({'task_id': scene['task_id'], 'source': row['source'],
                             'record_index': row['record_index'], 'signatures': counts})
    views = {}
    for view in ('all', 'success'):
        matching = [row for row in hit_rows if row['signatures'][view]]
        by_signature, by_source, occurrences = Counter(), Counter(), Counter()
        for row in matching:
            by_source[row['source']] += 1
            by_signature.update(row['signatures'][view].keys())
            occurrences.update(row['signatures'][view])
        views[view] = {'hit_records': len(matching), 'hit_scenes': len({r['task_id'] for r in matching}),
                       'unique_signatures': len(by_signature), 'records_by_source': dict(by_source),
                       'records_by_signature': dict(by_signature), 'occurrences_by_signature': dict(occurrences)}
    coverage = {}
    unique_scenes = {row['scene']['task_id']: row['scene'] for row in rows}
    for index, name in enumerate(('difficulty', 'task_type', 'source', 'error', 'witness_steps')):
        counts = Counter()
        for key, count in totals.items():
            counts[str(key[index])] += count
        coverage[name] = dict(counts)
    for name, field in [('scenes_by_difficulty', 'difficulty'), ('scenes_by_task_type', 'category')]:
        coverage[name] = dict(Counter(scene['metadata'][field] for scene in unique_scenes.values()))
    return {'records': len(rows), 'scenes': len(unique_scenes), 'replays_passed': len(rows),
            'coverage': coverage, 'views': views, 'hits': hit_rows}


def prefix_rows(records, scenes, catalog, max_steps, *, bridge=False):
    for tid, group in records.items():
        scene = scenes[tid]
        for index, record in enumerate(group):
            assert scene['split'] == 'train' and tid == record['task_id']
            env = ToolEnvironment(catalog, max_steps)
            env.reset(scene)
            for call in record['calls']:
                env.step(call['raw'], call.get('truncated', False))
                assert not env.done, (tid, index)
            assert env.history and len(env.history) + record['witness_steps'] <= max_steps
            assert replay_hash(env.state) == record['state_sha256']
            assert replay_hash(env.history) == record['history_sha256']
            if bridge:
                assert record['kind'] == 'reference_bridge' and record['source'] == 'train_reference_prefix'
                assert 1 <= record['witness_steps'] <= 3 and all(h['status'] == 'success' for h in env.history)
                route = scene['steps']
                spent = len(env.history)
                assert len(route) - spent == record['witness_steps']
                assert all(env.history[i]['tool_call'] == {'name': step['tool'], 'arguments': step['args']}
                           for i, step in enumerate(route[:spent]))
                for step in route[spent:]:
                    _, _, _, info = env.step(compact({'name': step['tool'], 'arguments': step['args']}))
                    assert info['execution_valid']
                assert env.success
                history = env.history[:spent]
            else:
                assert record.get('kind') != 'reference_bridge' and env.history[-1]['status'] == 'error'
                history = env.history
            yield {'scene': scene, 'record_index': index, 'source': record['source'], 'history': history,
                   'witness_steps': record['witness_steps'], 'error': history[-1].get('error')}


def reference_rows(scenes, catalog):
    for scene in scenes:
        env = ToolEnvironment(catalog)
        env.reset(scene)
        for step in scene['steps']:
            _, _, _, info = env.step(compact({'name': step['tool'], 'arguments': step['args']}))
            assert info['execution_valid']
        assert env.success
        assert signature([{'call': row['tool_call']} for row in env.history]) == scene['metadata']['composition_signature']
        yield {'scene': scene, 'record_index': None, 'source': 'reference', 'history': env.history,
               'witness_steps': len(env.history), 'error': None}


def dataset_integrity(tasks, generation, catalog):
    directory = DATA / 'multistep_v1'
    manifest = read(directory / 'manifest.json')
    assert all(digest(directory / path) == value for path, value in manifest['sha256'].items())
    by_id = {task['task_id']: task for task in tasks}
    assert len(by_id) == len(tasks)
    sample_ids = set()
    samples = Counter()
    sample_counts = Counter()
    for split in ('train', 'valid', 'test'):
        with (directory / f'{split}.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                scene = by_id[row['task_id']]
                assert row['split'] == scene['split'] == split
                assert row['scenario_group'] == scene['scenario_group']
                assert row['sample_id'] not in sample_ids
                sample_ids.add(row['sample_id'])
                samples[split] += 1
                sample_counts[scene['task_id']] += 1
    assert all(sample_counts[t['task_id']] == len(t['steps']) * (1 + len(t['language_variants'])) for t in tasks)
    assert dict(samples) == manifest['samples_by_split']
    assert sum(1 for _ in reference_rows(tasks, catalog)) == len(tasks)
    return {'manifest_files_sha256_verified': len(manifest['sha256']), 'sample_rows': dict(samples),
            'reference_replays_passed': len(tasks), **audit(tasks, generation)}


def sample_a(cfg, scenes, records, hits):
    eligible = sorted(records)
    random.Random(cfg['seed'] + 911).shuffle(eligible)
    selected = set(eligible[:min(round(len(scenes) * cfg['recovery_fraction']), len(eligible))])
    sampled = {}
    receipts = []
    rng = random.Random(cfg['seed'])
    for update in range(1, cfg['updates'] + 1):
        scene = training_scene(scenes, update, cfg, rng)
        tid = scene['task_id']
        if tid in selected:
            sampled[tid] = random.Random(cfg['seed'] + update).randrange(len(records[tid]))
            record = records[tid][sampled[tid]]
            receipts.append({'update': update, 'task_id': tid, 'record_index': sampled[tid],
                             'source': record['source'], 'history_sha256': record['history_sha256']})
    return {'candidate_scenes': len(selected), 'prefix_starts': len(sampled), 'prefix_receipts': receipts,
            'candidate_hit_records': {
        view: sum(bool(r['signatures'][view]) and r['task_id'] in selected for r in hits) for view in ('all', 'success')},
        'actual_hit_records': {view: sum(bool(r['signatures'][view]) and sampled.get(r['task_id']) == r['record_index']
                                         for r in hits) for view in ('all', 'success')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    directory = DATA / 'multistep_v1'
    tasks, catalog, generation = map(read, (directory / 'tasks.json', directory / 'recipe_catalog.json',
                                           directory / 'config.json'))
    parents = [DATA / 'recovery_v1/pool.json', DATA / 'rl_curriculum_v1/pool.json']
    baseline = [read(path) for path in parents]
    parent_curriculum = baseline[1]
    reserved = {s['metadata']['composition_signature'] for s in tasks
                if s['split'] == 'test' and s['metadata']['test_partition'] == 'composition'}
    extra, attempts = build_extra_scenes(catalog, generation, len(parent_curriculum['extra_scenes']),
                                          parent_curriculum['seed'], CompositionIsolation(tasks, generation))
    assert [{k: v for k, v in scene.items() if k != 'steps'} for scene in extra] == parent_curriculum['extra_scenes']
    fingerprints = {fingerprint(s['goal'], s['initial_state']) for s in tasks}
    ids = {s['task_id'] for s in tasks}
    targets = generation['heldout_targets']
    train_signatures = {t['metadata']['composition_signature'] for t in tasks if t['split'] == 'train'}
    for s in extra:
        fp = fingerprint(s['goal'], s['initial_state'])
        assert s['split'] == 'train' and s['metadata']['test_partition'] is None
        assert s['task_id'] not in ids and fp not in fingerprints and fp == s['scenario_group']
        assert s['metadata']['difficulty'] in ('L1', 'L2')
        assert not any(f'"{target}"' in json.dumps([s['goal'], s['initial_state'], s['steps']]) for target in targets)
        assert s['metadata']['composition_signature'] in train_signatures
        ids.add(s['task_id'])
        fingerprints.add(fp)

    result = {'dataset': dataset_integrity(tasks, generation, catalog), 'reserved_signatures': len(reserved),
              'augmentation_attempts': attempts, 'pools': {}, 'references': {}, 'sampling': {},
              'historical_online': {'status': 'unavailable_without_original_rollouts', 'records': None}}
    train = [s for s in tasks if s['split'] == 'train']
    scenes = {s['task_id']: s for s in train + extra}
    for label, rows in [('train', train), ('valid', [s for s in tasks if s['split'] == 'valid']), ('augmentation', extra)]:
        result['references'][label] = profile(list(reference_rows(rows, catalog)), reserved)
        assert not result['references'][label]['hits']
    versions = [('v1', parents, baseline)]
    if not args.baseline_only:
        paths = [DATA / 'recovery_v2/pool.json', DATA / 'rl_curriculum_v2/pool.json']
        versions.append(('v2', paths, [read(path) for path in paths]))
    cfg = load_config(ROOT / 'configs/rl_handoff.json')
    for ver, paths, (recovery, curriculum) in versions:
        assert recovery['records'] == curriculum['recovery_records']
        assert curriculum['extra_scenes'] == parent_curriculum['extra_scenes']
        assert curriculum['historical_success'] == parent_curriculum['historical_success']
        assert set(curriculum['historical_success']) <= {s['task_id'] for s in train}
        if ver == 'v2':
            for path, pool in zip(paths, (recovery, curriculum)):
                manifest = read(path.with_name('manifest.json'))
                assert digest(path) == manifest['pool_sha256']
                assert pool['version'] == manifest['version'] and pool['isolation_protocol'] == manifest['isolation_protocol']
                assert all(digest(ROOT / src['path']) == src['sha256'] for src in manifest['sources'])
            assert recovery['source_rollouts_sha256'] == baseline[0]['source_rollouts_sha256']
            for key in ('source_metrics_sha256', 'source_recovery_sha256', 'generation_config_sha256'):
                assert curriculum[key] == parent_curriculum[key]
        for name, records, bridge in [('recovery', recovery['records'], False),
                                      ('curriculum_errors', curriculum['recovery_records'], False),
                                      ('bridges', curriculum['bridges'], True)]:
            row = profile(list(prefix_rows(records, scenes, catalog, recovery['max_steps'], bridge=bridge)), reserved)
            result['pools'][f'{ver}_{name}'] = row
            if ver == 'v2':
                assert not row['hits']
                before = result['pools'][f'v1_{name}']
                dropped = {(r['task_id'], r['record_index']) for r in before['hits']}
                legacy = baseline[0]['records'] if name == 'recovery' else parent_curriculum[
                    'bridges' if bridge else 'recovery_records']
                expected = {tid: [r for i, r in enumerate(group) if (tid, i) not in dropped]
                            for tid, group in legacy.items()}
                assert records == {tid: rs for tid, rs in expected.items() if rs}
        result['sampling'][ver] = sample_a(cfg, train, recovery['records'], result['pools'][f'{ver}_recovery']['hits'])
    if not args.baseline_only:
        b = load_config(ROOT / 'configs/rl_handoff_curriculum.json')
        sampler = AdaptiveCurriculum(train, catalog, b)
        rng = random.Random(b['seed'])
        modes, stages = Counter(), Counter()
        for update in range(1, b['updates'] + 1):
            scene, _, info = sampler.choose(update, rng)
            rng.choice([scene['instruction'], *scene['language_variants']])
            modes[info['mode']] += 1
            if info['mode'] == 'bridge':
                stages[info['stage']] += 1
        result['sampling']['b_fixed_schedule_checked_without_model_feedback'] = {
            'modes': dict(modes), 'bridge_stages': dict(stages), 'actual_adaptive_samples': None}
    result['sampling']['v1_b_stage_1_error_hits'] = {
        view: sum(bool(r['signatures'][view]) and
                  baseline[0]['records'][r['task_id']][r['record_index']]['witness_steps'] <= 1
                  for r in result['pools']['v1_curriculum_errors']['hits']) for view in ('all', 'success')}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
