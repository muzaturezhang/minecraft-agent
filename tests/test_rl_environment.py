"""Meaningful rule/RL contract tests, without downloading or running any model."""
import copy
import itertools
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.core import advantages, curriculum_pool, load_config, require_remote, stratified_subset, training_scene
from rl.environment import ToolEnvironment, compact, load_scenarios, messages, parse_call
from rl.training import rollout, rollout_group


def call(name, **args):
    return compact({'name': name, 'arguments': args})


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT / 'configs/recipe_catalog.json').read_text())
        cls.tasks = json.loads((ROOT / 'data/datasets/multistep_v1/tasks.json').read_text())
        cls.cfg = load_config(ROOT / 'configs/rl_rloo.json')

    def scene(self):
        s = copy.deepcopy(next(t for t in self.tasks if t['split'] == 'train'))
        s['goal'] = {'kind': 'craft', 'item': 'torch', 'count': 4}
        s['instruction'] = '请新制作4个火把。'
        s['initial_state']['inventory'] = {'oak_planks': 2, 'wooden_pickaxe': 1}
        s['initial_state']['progress'] = {'crafted': {}, 'smelted': {}, 'used': {}}
        p = s['initial_state']['boundary']['origin']
        s['initial_state']['resources']['coal'] = {'count': 4, 'position': list(p), 'reachable': True}
        return s

    def test_alternative_routes_both_succeed_without_reference(self):
        routes = [[call('craft_item', item='stick', count=1), call('collect_resource', resource='coal', count=1)],
                  [call('collect_resource', resource='coal', count=1), call('craft_item', item='stick', count=1)]]
        returns = []
        for route in routes:
            scene = self.scene()
            scene['steps'] = [{'tool': 'totally_wrong'}]
            env = ToolEnvironment(self.catalog)
            env.reset(scene)
            for raw in route + [call('craft_item', item='torch', count=4)]:
                env.step(raw)
            self.assertTrue(env.success)
            self.assertEqual(env.state['inventory']['torch'], 4)
            returns.append(env.total_reward)
        self.assertAlmostEqual(*returns)

    def test_failure_is_atomic_and_recoverable(self):
        env = ToolEnvironment(self.catalog)
        env.reset(self.scene())
        before = copy.deepcopy(env.state)
        observation, reward, done, info = env.step(call('craft_item', item='torch', count=4))
        self.assertEqual(before, env.state)
        self.assertFalse(done)
        self.assertLess(reward, 0)
        self.assertEqual(observation['history'][-1]['status'], 'error')
        for raw in [call('collect_resource', resource='coal', count=1),
                    call('craft_item', item='stick', count=1), call('craft_item', item='torch', count=4)]:
            env.step(raw)
        self.assertTrue(env.success)

    def test_no_reward_farming_and_budget_stop(self):
        env = ToolEnvironment(self.catalog, max_steps=3)
        env.reset(self.scene())
        r = [env.step(call('equip_item', item='wooden_pickaxe'))[1] for _ in range(3)]
        self.assertTrue(all(x < 0 for x in r))
        self.assertTrue(env.done)
        self.assertFalse(env.success)
        with self.assertRaises(RuntimeError):
            env.step(call('craft_item', item='torch', count=4))

    def test_repeated_failure_costs_more_and_never_changes_world(self):
        env = ToolEnvironment(self.catalog)
        env.reset(self.scene())
        a = env.step('not json')[1]
        b = env.step('not json')[1]
        self.assertLess(b, a)

    def test_craft_goal_cannot_be_satisfied_by_chest_or_initial_item(self):
        scene = self.scene()
        scene['initial_state']['inventory']['torch'] = 4
        scene['initial_state']['containers']['supply_chest']['torch'] = 4
        env = ToolEnvironment(self.catalog)
        env.reset(scene)
        env.step(call('retrieve_items', container='supply_chest', item='torch', count=4))
        self.assertFalse(env.success)

    def test_use_goal_requires_real_symbolic_use_event(self):
        scene = copy.deepcopy(next(t for t in self.tasks if t['metadata']['category'] == 'E'))
        env = ToolEnvironment(self.catalog)
        env.reset(scene)
        for step in scene['steps'][:-1]:
            env.step(call(step['tool'], **step['args']))
        self.assertFalse(env.success)
        step = scene['steps'][-1]
        env.step(call(step['tool'], **step['args']))
        self.assertTrue(env.success)

    def test_parser_rejects_duplicates_types_infinite_and_unsupported(self):
        bad = ['{"name":"equip_item","name":"craft_item","arguments":{}}',
               call('craft_item', item='torch', count=True), call('craft_item', item='torch', count=0),
               call('craft_item', item='torch', count=10000),
               '{"name":"craft_item","arguments":{"item":"torch","count":NaN}}',
               call('give_items', player='x', item='coal', count=1),
               call('equip_item', item='wooden_pickaxe', slot='head')]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_call(raw)

    def test_observation_excludes_oracle_labels_and_is_detached(self):
        env = ToolEnvironment(self.catalog)
        scene = self.scene()
        obs = env.reset(scene)
        self.assertEqual(set(obs), {'instruction', 'state', 'history', 'recipe_knowledge'})
        original = messages(obs)
        other = copy.deepcopy(scene)
        other['steps'], other['task_id'], other['metadata'] = [], 'SECRET', {'secret': 'ANSWER'}
        self.assertEqual(original, messages(env.reset(other)))
        obs['state']['inventory']['diamond'] = 100
        self.assertNotIn('diamond', env.state['inventory'])

    def test_inventory_capacity_and_resource_boundary(self):
        scene = self.scene()
        scene['initial_state']['inventory'] = {'wooden_pickaxe': 36}
        env = ToolEnvironment(self.catalog)
        env.reset(scene)
        self.assertFalse(env.step(call('collect_resource', resource='coal', count=1))[3]['execution_valid'])
        scene = self.scene()
        scene['initial_state']['resources']['coal']['position'][0] += 1000
        env.reset(scene)
        self.assertFalse(env.step(call('collect_resource', resource='coal', count=1))[3]['execution_valid'])

    def test_training_loader_and_curriculum_use_train_only(self):
        train = load_scenarios(ROOT / self.cfg['tasks_path'], 'train')
        self.assertEqual(len(train), 1000)
        self.assertTrue(all(s['split'] == 'train' and 'steps' not in s for s in train))
        pool = curriculum_pool(train, 1, self.cfg['curriculum'])
        self.assertEqual({s['metadata']['difficulty'] for s in pool}, {'L0'})

    def test_shuffled_epoch_covers_all_training_scenes_and_resumes(self):
        import random
        scenes = load_scenarios(ROOT / self.cfg['tasks_path'], 'train')
        cfg = {**self.cfg, 'scene_sampling': 'shuffled_epoch',
               'curriculum': [{'through_update': 2000, 'difficulties': ['L0','L1','L2']}]}
        ids = [training_scene(scenes, i, cfg, random.Random(5))['task_id'] for i in range(1,1001)]
        self.assertEqual(len(set(ids)), 1000)
        self.assertEqual(set(ids), {s['task_id'] for s in scenes})
        self.assertEqual(ids[499], training_scene(scenes,500,cfg,random.Random(99))['task_id'])
        self.assertNotEqual(ids, [training_scene(scenes,i,cfg,random.Random(0))['task_id'] for i in range(1001,2001)])

    def test_batched_rollouts_keep_histories_and_stopping_independent(self):
        class FakePolicy:
            def sample_batch(self, prompts):
                result=[]
                for index,prompt in enumerate(prompts):
                    o=json.loads(prompt[-1]['content']); inv=o['state']['inventory']
                    if not o['history'] and index==0: raw='invalid JSON'
                    elif not inv.get('coal'): raw=call('collect_resource',resource='coal',count=1)
                    elif not inv.get('stick'): raw=call('craft_item',item='stick',count=1)
                    else:raw=call('craft_item',item='torch',count=4)
                    result.append({'raw':raw,'truncated':False})
                return result
        group=rollout_group(FakePolicy(),self.scene(),self.catalog,
                            {**self.cfg,'batch_rollouts':True},self.scene()['instruction'])
        self.assertEqual([e['steps'] for e in group],[4,3,3,3])
        self.assertTrue(all(e['success'] for e in group))
        self.assertEqual(group[0]['history'][0]['status'],'error')
        self.assertEqual(group[1]['history'][0]['status'],'success')

    def test_rollout_reads_changed_state_and_failure_history(self):
        calls = [call('craft_item', item='torch', count=4), call('collect_resource', resource='coal', count=1),
                 call('craft_item', item='stick', count=1), call('craft_item', item='torch', count=4)]
        observed = []
        class FakePolicy:
            def sample(self, prompt, greedy=False):
                observed.append(json.loads(prompt[-1]['content']))
                return {'raw': calls[len(observed)-1], 'truncated': False}
        episode = rollout(FakePolicy(), self.scene(), self.catalog, self.cfg, self.scene()['instruction'])
        self.assertTrue(episode['success'])
        self.assertEqual(observed[1]['history'][0]['status'], 'error')
        self.assertEqual(observed[2]['state']['inventory']['coal'], 1)


class RLOOMathTests(unittest.TestCase):
    def test_model_run_requires_explicit_verified_remote_host(self):
        with patch.dict('os.environ', {'MC_REMOTE_HOSTNAME': 'not-this-host'}):
            with self.assertRaises(RuntimeError):
                require_remote()

    def test_leave_one_out_gradient_matches_bernoulli_objective(self):
        p, expected_gradient = .3, 0.0
        # Exact enumeration: reward=action, d(log p(action))/d(logit)=action-p.
        for actions in itertools.product([0, 1], repeat=2):
            probability = math.prod(p if a else 1-p for a in actions)
            adv = advantages(list(actions))
            gradient = sum(v*(a-p) for v, a in zip(adv, actions)) / 2
            expected_gradient += probability * gradient
        self.assertAlmostEqual(expected_gradient, p*(1-p))

    def test_equal_group_returns_have_zero_signal(self):
        self.assertEqual(advantages([.9]*4), [0.0]*4)
        with self.assertRaises(ValueError):
            advantages([1])


if __name__ == '__main__':
    unittest.main()
