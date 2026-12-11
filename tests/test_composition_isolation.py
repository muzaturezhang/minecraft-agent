"""Episode-level and artifact-level regressions for the composition holdout."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from build_rl_curriculum import build
from dataset.scenario_generator import signature
from rl.batching import objective_items
from rl.core import digest, load_config
from rl.curriculum import AdaptiveCurriculum
from rl.environment import ToolEnvironment, compact, load_scenarios
from rl.isolation import CompositionIsolation, IsolationViolation, rollout_exposure
from rl.pool_artifacts import RECOVERY_VERSION, read_json, read_pool
from rl.recovery import RecoveryPool, build_pool, restore, validate_pool_records, validated_record

DATA = ROOT / 'data/datasets'


def call(name, **args):
    return {'name': name, 'arguments': args}


def entry(action, status='success'):
    return {'tool_call': action, 'status': status}


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = DATA / 'multistep_v1'
        cls.tasks = read_json(directory / 'tasks.json')
        cls.train = load_scenarios(directory / 'tasks.json', 'train')
        cls.catalog = read_json(directory / 'recipe_catalog.json')
        cls.generation = read_json(directory / 'config.json')
        cls.isolation = CompositionIsolation(cls.tasks, cls.generation)
        cls.a = load_config(ROOT / 'configs/rl_handoff.json')
        cls.b = load_config(ROOT / 'configs/rl_handoff_curriculum.json')
        cls.legacy = read_json(DATA / 'recovery_v1/pool.json')
        cls.recovery = RecoveryPool(cls.a['recovery_pool_path'], cls.train, cls.catalog, cls.a, cls.isolation)
        cls.curriculum = AdaptiveCurriculum(cls.train, cls.catalog, cls.b, isolation=cls.isolation)
        tid = 'train_main_A_cobblestone_L0_006'
        cls.leaked = cls.legacy['records'][tid][1]
        cls.scene = cls.curriculum.scenes[tid]
        cls.retrieve = call('retrieve_items', container='supply_chest', item='oak_log', count=1)
        cls.craft = call('craft_item', item='oak_planks', count=4)
        cls.unrelated = call('equip_item', item='wooden_pickaxe')

    def signature(self, *calls):
        return signature([{'call': action} for action in calls])

    def test_complete_and_internal_segments_are_both_rejected(self):
        for history in ([entry(self.retrieve), entry(self.craft)],
                        [entry(self.unrelated), entry(self.retrieve), entry(self.craft), entry(self.unrelated)]):
            with self.subTest(history=history), self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
                self.isolation.check_prefix(self.scene, 'fixture', history)

    def test_success_only_joins_around_a_parsed_execution_failure(self):
        history = [entry(self.retrieve), entry(self.unrelated, 'error'), entry(self.craft)]
        with self.assertRaises(IsolationViolation) as raised:
            self.isolation.check_prefix(self.scene, 'fixture', history)
        matches = raised.exception.details['matches']
        self.assertEqual(matches['all'], [])
        self.assertEqual(matches['success'][0]['history_steps'], [1, 3])

    def test_failed_parsed_call_counts_in_all_view_and_unparsed_call_does_not(self):
        history = [entry(self.retrieve), entry(None, 'error'), entry(self.craft, 'error')]
        with self.assertRaises(IsolationViolation) as raised:
            self.isolation.check_prefix(self.scene, 'fixture', history)
        matches = raised.exception.details['matches']
        self.assertEqual(matches['all'][0]['history_steps'], [1, 3])
        self.assertEqual(matches['success'], [])

    def test_non_train_prefix_is_rejected(self):
        scene = {**self.scene, 'split': 'valid'}
        with self.assertRaisesRegex(IsolationViolation, 'non_train'):
            self.isolation.check_prefix(scene, 'fixture', [])
        with self.assertRaisesRegex(IsolationViolation, 'non_train'):
            validated_record(scene, self.catalog, [], [], 12, 'fixture', isolation=self.isolation)

    def test_safe_prefix_retains_state_history_initial_goal_and_budget(self):
        record = next(iter(self.recovery.records.values()))[0]
        scene = self.curriculum.scenes[record['task_id']]
        env = ToolEnvironment(self.catalog)
        observation = restore(env, scene, scene['instruction'], record)
        self.isolation.check_prefix(scene, record['source'], env.history)
        self.assertEqual(observation['history'], env.history)
        self.assertEqual(env.goal, scene['goal'])
        self.assertEqual(env.initial, scene['initial_state'])
        self.assertEqual(env.total_reward, 0)
        for _ in range(env.max_steps - len(env.history)):
            env.step('invalid')
        self.assertTrue(env.done)
        self.assertEqual(len(env.history), env.max_steps)

    def test_reachable_bridge_cannot_bypass_holdout(self):
        record = next(r for group in self.curriculum.bridges.values() for r in group if len(r['calls']) >= 2)
        tid = record['task_id']
        scene = self.curriculum.scenes[tid]
        env = ToolEnvironment(self.catalog)
        restore(env, scene, scene['instruction'], record)
        isolation = copy.copy(self.isolation)
        isolation.reserved = {self.signature(*(row['tool_call'] for row in env.history))}
        isolation.lengths = [len(env.history)]
        with self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
            validate_pool_records({tid: [record]}, {tid: scene}, self.catalog, self.b, isolation, bridge=True)

    def test_curriculum_builder_rechecks_recovery_inheritance(self):
        recovery = {**self.legacy, 'records': {self.leaked['task_id']: [self.leaked]}}
        with self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
            build(self.tasks, self.catalog, self.generation, [], recovery, count=0)

    def fixture_episode(self):
        scene = next(s for s in self.tasks if s['split'] == 'train' and len(s['steps']) == 2)
        actions = [call(step['tool'], **step['args']) for step in scene['steps']]
        invalid = call('equip_item', item='missing_item_for_isolation_fixture')
        env = ToolEnvironment(self.catalog)
        env.reset(scene)
        for action in (actions[0], invalid, actions[1]):
            env.step(compact(action))
        self.assertTrue(env.success)
        self.assertEqual([h['status'] for h in env.history], ['success', 'error', 'success'])
        return scene, {'success': env.success, 'history': env.history}, self.signature(actions[0], invalid)

    def test_builder_filters_leaking_model_prefix_before_insertion(self):
        scene, episode, sig = self.fixture_episode()
        reserved_scene = {**scene, 'task_id': 'test_fixture', 'split': 'test',
                          'metadata': {**scene['metadata'], 'test_partition': 'composition',
                                       'composition_signature': sig}}
        rejected = []
        records, _ = build_pool([scene, reserved_scene], self.catalog,
                                [{'task_id': scene['task_id'], 'episodes': [episode]}], rejections=rejected)
        self.assertTrue(any(row['reason'] == 'reserved_composition' and row['source'] == 'model_success'
                            for row in rejected))
        self.assertTrue(all(row['source'] != 'model_success' for row in records.get(scene['task_id'], [])))

    def test_online_observe_accepts_clean_prefix_and_rejects_leaking_prefix(self):
        scene, episode, sig = self.fixture_episode()
        sampler = copy.copy(self.curriculum)
        sampler.stats, sampler.errors = {}, {}
        event, = sampler.observe(scene, [episode], {'bucket': 'full'})
        self.assertEqual(event['status'], 'accepted')
        self.assertEqual(sampler.errors[scene['task_id']][0]['source'], 'current_policy_success')
        sampler.errors = {}
        sampler.isolation = copy.copy(self.isolation)
        sampler.isolation.reserved = {sig}
        sampler.isolation.lengths = [2]
        event, = sampler.observe(scene, [episode], {'bucket': 'full'})
        self.assertEqual(event['status'], 'rejected')
        self.assertEqual(event['reason'], 'reserved_composition')
        self.assertEqual(event['matches']['all'][0]['history_steps'], [1, 2])
        self.assertFalse(sampler.errors)
        self.assertEqual(sampler.stats[scene['task_id'] + ':full'], [3.0, 4.0])

    def test_saved_online_state_is_rechecked(self):
        saved = {'stats': {}, 'last': {}, 'errors': {self.leaked['task_id']: [self.leaked]}}
        with self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
            AdaptiveCurriculum(self.train, self.catalog, self.b, saved, self.isolation)

    def write_fixture(self, output, source_path, patch_pool=None, patch_manifest=None):
        source = ROOT / source_path
        pool, manifest = read_json(source), read_json(source.with_name('manifest.json'))
        if patch_pool:
            patch_pool(pool)
        output.write_text(json.dumps(pool), encoding='utf-8')
        manifest['pool_sha256'] = digest(output)
        if patch_manifest:
            patch_manifest(manifest)
        output.with_name('manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    def test_loaders_reject_leaks_even_with_matching_declared_hash_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            leak = {self.leaked['task_id']: [self.leaked]}
            self.write_fixture(path, self.a['recovery_pool_path'], lambda pool: pool.update(records=leak))
            cfg = {**self.a, 'recovery_pool_sha256': digest(path)}
            with self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
                RecoveryPool(path, self.train, self.catalog, cfg, self.isolation)
            self.write_fixture(path, self.b['adaptive_curriculum_path'],
                               lambda pool: pool.update(recovery_records=leak))
            cfg = {**self.b, 'adaptive_curriculum_path': str(path), 'adaptive_curriculum_sha256': digest(path)}
            with self.assertRaisesRegex(IsolationViolation, 'reserved_composition'):
                AdaptiveCurriculum(self.train, self.catalog, cfg, isolation=self.isolation)

    def test_version_pool_and_parent_hash_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pool.json'
            source = self.a['recovery_pool_path']
            self.write_fixture(path, source)
            with self.assertRaisesRegex(ValueError, 'Pool SHA256 mismatch'):
                read_pool(path, RECOVERY_VERSION, '0' * 64)
            self.write_fixture(path, source, lambda pool: pool.update(version='recovery_v1'))
            with self.assertRaisesRegex(ValueError, 'version or isolation protocol'):
                read_pool(path, RECOVERY_VERSION)
            self.write_fixture(path, source, patch_manifest=lambda manifest: manifest['sources'][0].update(sha256='bad'))
            with self.assertRaisesRegex(ValueError, 'Pool source SHA256 mismatch'):
                read_pool(path, RECOVERY_VERSION)

    def test_online_objective_audit_distinguishes_main_local_and_persistence(self):
        main_turns = [{'id': 'retrieve'}, {'id': 'craft'}]
        local_turns = [{'id': 'local craft', 'conditional_group_size': 1}]
        history = [entry(self.retrieve), entry(self.craft)]
        main = [{'turns': main_turns, 'history': history}]
        local = [{'turns': local_turns, 'history': history}]
        objective = objective_items(main, [[1, 0]], local, [[4]], .5, shared_local=True)
        persistence = [{'status': 'rejected', 'reason': 'reserved_composition'}]
        report = rollout_exposure(self.isolation, main, local, objective, persistence)
        self.assertEqual(report['main'][0]['objective_steps'], [1, 2])
        self.assertEqual(report['main'][0]['nonzero_objective_steps'], [1])
        self.assertEqual(report['local'][0]['generated_steps'], [2])
        self.assertEqual(report['local'][0]['objective_steps'], [])
        self.assertEqual(report['local'][0]['inherited_steps'], 1)
        self.assertEqual(report['local'][0]['scope'], 'crosses_prefix')
        self.assertEqual(rollout_exposure(self.isolation, main, local, [], [])['main'][0]['objective_steps'], [])
        self.assertEqual(report['persistence'], persistence)
        self.assertEqual(len(objective), 2)


if __name__ == '__main__':
    unittest.main()
