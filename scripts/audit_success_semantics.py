#!/usr/bin/env python3
"""Replay frozen goals and verify released prefixes under causal success rules."""

import copy
import json
from collections import Counter, defaultdict

from audit_isolated_pools import DATA, read
from build_rl_curriculum import build_extra_scenes
from dataset.scenario_generator import ancestors
from dataset.world_model import Planner, SimulationError, state_delta
from rl.environment import ToolEnvironment, compact
from rl.isolation import CompositionIsolation
from rl.recovery import fingerprint


def tool_call(name, **args):
    return compact({'name': name, 'arguments': args})


def reference_route(scene):
    return [tool_call(s['tool'], **s['args']) for s in scene['steps']]


def causal_evidence(scene, history):
    """Independently follow the latest craft event and the currently held origin.

    Frozen recipes never consume harvesting tools. In that domain only the
    new origin in hand (or the newest available one) can credit a harvest.
    """
    goal = scene['goal']
    tool, resource = goal['item'], goal['use_resource']
    held = 0 if scene['initial_state'].get('equipment', {}).get('hand') == tool else None
    crafted, harvested, latest = 0, 0, None
    links = []
    for index, row in enumerate(history, 1):
        if row['status'] != 'success':
            assert not row['events']
            continue
        for event in row['events']:
            if event['type'] == 'craft' and event['item'] == tool:
                crafted += event['count']
                latest = index
            elif event['type'] == 'equip':
                held = (latest or 0) if event['item'] == tool else None
            elif event['type'] == 'harvest' and event['tool'] == tool and event['item'] == resource:
                origin = held if held is not None else latest
                if origin:
                    assert origin < index
                    harvested += event['count']
                    links.append({'craft_step': origin, 'use_step': index, 'count': event['count']})
    return {'made': crafted, 'used': harvested, 'links': links,
            'complete': crafted >= goal['count'] and harvested >= goal['use_count']}


def episode(catalog, scene, route):
    env = ToolEnvironment(catalog)
    env.reset(scene)
    trace = []
    for action in route:
        before = env.state
        _, reward, done, info = env.step(action)
        trace.append({'action': json.loads(action), 'event_log': env.history[-1], 'done': done,
                      'reward': reward, 'success': info['success'], 'delta': state_delta(before, env.state)})
    return env, trace


def reproduce(catalog, tasks):
    base = next(s for s in tasks if s['task_id'] == 'valid_main_E_stone_pickaxe_L1_000')
    item, resource = base['goal']['item'], base['goal']['use_resource']
    held = copy.deepcopy(base)
    held['initial_state']['inventory'][item] = 1
    held['initial_state']['equipment']['hand'] = item
    collect = tool_call('collect_resource', resource=resource, tool=item, count=base['goal']['use_count'])
    craft = tool_call('craft_item', item=item, count=1)
    equip = tool_call('equip_item', item=item)
    retrieve = tool_call('retrieve_items', item=item, container='supply_chest', count=1)
    outcomes = {}
    for key, scene, route, succeeds in (
            ('old_before_craft', held, [collect, craft], False),
            ('old_after_craft', held, [craft, collect], False),
            ('frozen_chest_case', base, [retrieve, equip, collect, craft], False),
            ('crafted_and_equipped', held, [craft, equip, collect], True)):
        env, trace = episode(catalog, scene, route)
        proof = causal_evidence(scene, env.history)
        assert env.success == succeeds == proof['complete']
        assert trace[-1]['reward'] == (.99 if succeeds else -.01)
        outcomes[key] = {'task_id': scene['task_id'], 'trace': trace, 'independent_evidence': proof}
    return outcomes


def continuations_within(env, scene, limit):
    """Find and verify an alternative witness without the original rollout logs."""
    goal = env.goal
    tool, resource = goal['item'], goal['use_resource']
    proof = causal_evidence(scene, env.history)
    amount = goal['use_count'] - proof['used']
    count = max(goal['count'] - proof['made'], 0)
    seen = set()

    def verified(route):
        if not route or len(route) > limit or tuple(route) in seen:
            return False
        seen.add(tuple(route))
        trial = copy.deepcopy(env)
        for raw in route:
            if trial.done or not trial.step(raw)[3]['execution_valid']:
                return False
        return trial.success and causal_evidence(scene, trial.history)['complete']

    reference = reference_route(scene)
    for offset in range(len(reference)):
        route = reference[offset:]
        if verified(route):
            return route
    suffixes = [[]]
    if amount > 0:
        implicit = tool_call('collect_resource', resource=resource, count=amount)
        forced = tool_call('collect_resource', resource=resource, count=amount, tool=tool)
        suffixes = [[implicit], [forced], [tool_call('equip_item', item=tool), forced]]
    for route in suffixes:
        if verified(route):
            return route
    if count < 1:
        return None
    ingredients = sorted(ancestors(tool, env.catalog))
    for preference in [(), tuple(ingredients), *((ingredient,) for ingredient in ingredients)]:
        for pick in ('wooden_pickaxe', 'stone_pickaxe'):
            try:
                plan = Planner(env.catalog).plan(env.state, {'kind': 'craft', 'item': tool, 'count': count},
                                                 {**dict.fromkeys(preference, True), 'mining_tool': pick})
            except SimulationError:
                continue
            for suffix in suffixes:
                route = [compact(step['call']) for step in plan] + suffix
                if verified(route):
                    return route
    return None


def replay_prefix(catalog, scene, record, max_steps):
    env = ToolEnvironment(catalog, max_steps)
    env.reset(scene)
    assert scene['split'] == 'train' and scene['task_id'] == record['task_id']
    for step in record['calls']:
        env.step(step['raw'], step.get('truncated', False))
        assert not env.done
    assert len(env.history) + record['witness_steps'] <= max_steps
    assert fingerprint(env.state) == record['state_sha256']
    assert fingerprint(env.history) == record['history_sha256']
    return env


def audit_pool(catalog, records, scenes, max_steps, *, bridge=False):
    totals = Counter()
    witnesses = []
    for tid, rows in records.items():
        scene = scenes[tid]
        for index, record in enumerate(rows):
            env = replay_prefix(catalog, scene, record, max_steps)
            totals['records_replayed'] += 1
            if scene['goal']['kind'] == 'craft_and_use':
                assert not causal_evidence(scene, env.history)['complete']
                totals['causal_prefixes'] += 1
            if bridge:
                assert all(row['status'] == 'success' for row in env.history)
                remaining = reference_route(scene)[len(env.history):]
                assert len(remaining) == record['witness_steps']
                for raw in remaining:
                    assert env.step(raw)[3]['execution_valid']
                assert env.success
                if scene['goal']['kind'] == 'craft_and_use':
                    assert causal_evidence(scene, env.history)['complete']
                totals['bridge_witnesses_verified'] += 1
            else:
                assert env.history[-1]['status'] == 'error'
                if scene['goal']['kind'] == 'craft_and_use':
                    witness = continuations_within(env, scene, record['witness_steps'])
                    if witness is None:
                        raise ValueError(f'No compatible continuation found within witness budget for {tid}[{index}]')
                    totals['alternate_causal_witnesses_verified'] += 1
                    witnesses.append({'task_id': tid, 'record_index': index, 'original_witness_steps': record['witness_steps'],
                                      'verified_witness': [json.loads(raw) for raw in witness]})
    return {**totals, 'matching_public_state_and_history_hashes': totals['records_replayed'],
            'scenes': len(records), 'alternative_witnesses': witnesses}


def main():
    frozen = DATA / 'multistep_v1'
    tasks, catalog, generation = (read(frozen / name) for name in ('tasks.json', 'recipe_catalog.json', 'config.json'))
    assert all(not any(scene['initial_state']['progress'].values()) for scene in tasks)
    goal_tools = {t['goal']['item'] for t in tasks if t['goal']['kind'] == 'craft_and_use'}
    assert not any(set(recipe['inputs']) & goal_tools
                   for recipe in catalog['craft_recipes'].values())
    frozen_results = defaultdict(Counter)
    for scene in tasks:
        env, trace = episode(catalog, scene, reference_route(scene))
        assert env.done and env.success and len(trace) == len(scene['steps'])
        for row, step in zip(trace, scene['steps']):
            assert step['events'] == row['event_log']['events']
            assert step['state_delta'] == row['delta']
            assert row['event_log']['status'] == 'success'
        if scene['goal']['kind'] == 'craft_and_use':
            assert causal_evidence(scene, env.history)['complete']
        frozen_results[scene['split']][scene['goal']['kind']] += 1
    recovery = read(DATA / 'recovery_v2/pool.json')
    curriculum = read(DATA / 'rl_curriculum_v2/pool.json')
    extras, _ = build_extra_scenes(catalog, generation, len(curriculum['extra_scenes']), curriculum['seed'],
                                   CompositionIsolation(tasks, generation))
    assert [{k: v for k, v in scene.items() if k != 'steps'} for scene in extras] == curriculum['extra_scenes']
    assert all(not any(scene['initial_state']['progress'].values()) for scene in extras)
    scenes = {scene['task_id']: scene for scene in tasks + extras if scene['split'] == 'train'}
    recovery_audit = audit_pool(catalog, recovery['records'], scenes, recovery['max_steps'])
    inherited = audit_pool(catalog, curriculum['recovery_records'], scenes, curriculum['max_steps'])
    bridges = audit_pool(catalog, curriculum['bridges'], scenes, curriculum['max_steps'], bridge=True)
    print(json.dumps({'reproductions_current': reproduce(catalog, tasks), 'reference_routes_by_split': frozen_results,
                      'recovery': recovery_audit, 'curriculum_recovery': inherited, 'curriculum_bridges': bridges,
                      'reconstructed_extra_scenes': len(extras)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
