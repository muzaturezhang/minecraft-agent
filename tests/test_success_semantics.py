"""Task success is decided by the origin of the tool that actually harvested."""

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dataset.multistep import DatasetValidationError, build_dataset
from dataset.world_model import execute, is_complete, state_delta
from rl.core import load_config
from rl.curriculum import AdaptiveCurriculum
from rl.environment import ToolEnvironment, compact, load_scenarios
from rl.recovery import history_calls, restore, validated_record

PICK = 'stone_pickaxe'
RESOURCE = 'raw_iron'


def call(name, **kwargs):
    return {'name': name, 'arguments': kwargs}


def craft(count=1):
    return call('craft_item', item=PICK, count=count)


def equip():
    return call('equip_item', item=PICK)


def harvest(count=1, explicit=True):
    args = {'resource': RESOURCE, 'count': count}
    if explicit:
        args['tool'] = PICK
    return call('collect_resource', **args)


def step(env, action):
    return env.step(compact(action))


class SuccessSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / 'configs/rl_handoff_curriculum.json')
        cls.catalog = json.loads((ROOT / cls.cfg['recipes_path']).read_bytes())
        cls.tasks = json.loads((ROOT / cls.cfg['tasks_path']).read_bytes())
        cls.fixture = next(task for task in cls.tasks if task['task_id'] == 'valid_main_E_stone_pickaxe_L1_000')

    def scene(self, *, old=True, count=1, use_count=1):
        scene = copy.deepcopy(self.fixture)
        scene['split'] = 'train'
        scene['goal'] = {'kind': 'craft_and_use', 'item': PICK, 'count': count,
                         'use_resource': RESOURCE, 'use_count': use_count}
        state = scene['initial_state']
        state['inventory'] = {'stick': 16, 'cobblestone': 24}
        state['equipment'] = {'hand': PICK} if old else {}
        if old:
            state['inventory'][PICK] = 1
        return scene

    def env(self, scene=None, **kwargs):
        env = ToolEnvironment(self.catalog, **kwargs)
        env.reset(scene or self.scene())
        return env

    def test_use_old_before_craft_does_not_end_episode_or_award_bonus(self):
        env = self.env()
        step(env, harvest())
        _, reward, done, info = step(env, craft())
        self.assertFalse(info['success'])
        self.assertFalse(done)
        self.assertAlmostEqual(reward, -.01)
        self.assertEqual(env.state['progress']['used'][f'{PICK}:{RESOURCE}'], 1)
        self.assertEqual(env.provenance.crafted_harvest_count(PICK, RESOURCE), 0)

    def test_craft_then_use_old_still_fails_even_with_correct_order(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                env = self.env()
                held = env.provenance.hand
                step(env, craft())
                step(env, harvest(explicit=explicit))
                self.assertEqual(env.provenance.hand, held)
                self.assertEqual(env.provenance.harvested[held, RESOURCE], 1)
                self.assertFalse(env.success)

    def test_reequip_selects_crafted_unit_with_old_unit_in_inventory(self):
        env = self.env()
        old = env.provenance.hand
        step(env, craft())
        step(env, equip())
        self.assertNotEqual(env.provenance.hand, old)
        self.assertEqual(env.provenance.crafted[env.provenance.hand], PICK)
        self.assertEqual(env.state['inventory'][PICK], 2)
        _, reward, done, info = step(env, harvest())
        self.assertTrue(done and info['success'])
        self.assertAlmostEqual(reward, .99)

    def test_craft_and_harvest_with_no_initial_tool(self):
        env = self.env(self.scene(old=False))
        step(env, craft())
        step(env, equip())
        self.assertTrue(step(env, harvest())[3]['success'])

    def test_craft_without_using_cannot_satisfy_goal(self):
        env = self.env(self.scene(old=False))
        step(env, craft())
        step(env, equip())
        self.assertFalse(env.success)
        self.assertFalse(env.done)

    def test_failed_craft_then_successful_old_harvest_cannot_complete(self):
        scene = self.scene()
        scene['initial_state']['inventory'].pop('stick')
        env = self.env(scene)
        self.assertFalse(step(env, craft())[3]['execution_valid'])
        self.assertEqual(env.history[-1]['events'], [])
        self.assertTrue(step(env, harvest())[3]['execution_valid'])
        self.assertFalse(env.provenance.crafted)
        self.assertFalse(env.success)

    def test_acquiring_old_from_chest_does_not_replace_held_new_unit(self):
        env = self.env()
        step(env, craft())
        step(env, equip())
        held = env.provenance.hand
        _, _, _, info = step(env, call('retrieve_items', container='supply_chest', item=PICK, count=1))
        self.assertTrue(info['execution_valid'])
        self.assertEqual(len(env.provenance.owned[PICK]), 3)
        self.assertEqual(env.provenance.crafted_count(PICK), 1)
        self.assertEqual(env.provenance.hand, held)
        self.assertTrue(step(env, harvest())[3]['success'])

    def test_production_count_and_harvest_amount_are_independent(self):
        env = self.env(self.scene(old=False, count=2, use_count=3))
        step(env, craft())
        step(env, equip())
        step(env, harvest(2))
        self.assertFalse(env.success)
        step(env, craft())
        self.assertFalse(env.success)
        step(env, harvest())
        self.assertTrue(env.success)
        self.assertEqual(env.provenance.crafted_count(PICK), 2)
        self.assertEqual(len(env.provenance.harvested), 1)

    def test_repeated_real_harvest_accumulates_units_from_same_instance(self):
        env = self.env(self.scene(use_count=3))
        step(env, craft())
        step(env, equip())
        step(env, harvest())
        self.assertFalse(env.success)
        step(env, harvest())
        self.assertFalse(env.success)
        step(env, harvest())
        self.assertTrue(env.success)
        self.assertEqual(env.provenance.harvested[env.provenance.hand, RESOURCE], 3)

    def test_larger_craft_call_creates_distinct_units_and_partial_use_is_counted(self):
        env = self.env(self.scene(old=False, count=2, use_count=2))
        step(env, craft(2))
        self.assertEqual(len(set(env.provenance.owned[PICK])), 2)
        self.assertEqual(env.provenance.crafted_count(PICK), 2)
        step(env, equip())
        step(env, harvest())
        self.assertFalse(env.success)
        step(env, harvest())
        self.assertTrue(env.success)
        self.assertEqual(len(env.provenance.harvested), 1)

    def test_failed_use_or_capacity_rejection_cannot_emit_success_event(self):
        env = self.env(self.scene(use_count=2))
        step(env, craft())
        step(env, equip())
        self.assertFalse(step(env, harvest(64))[3]['execution_valid'])
        self.assertEqual(env.history[-1]['events'], [])
        self.assertFalse(env.provenance.harvested)
        step(env, harvest())
        self.assertFalse(env.success)

        scene = self.scene(old=False)
        scene['initial_state']['inventory'].update({f'fixture_fill_{i}': 1 for i in range(34)})
        env = self.env(scene)
        before = copy.deepcopy(env.state)
        _, _, _, info = step(env, craft())
        self.assertEqual(info['error'], 'Inventory capacity exceeded')
        self.assertEqual(env.history[-1]['events'], [])
        self.assertEqual(env.state, before)
        self.assertFalse(env.provenance.crafted)

    def test_duplicate_history_and_legacy_counters_do_not_create_causal_evidence(self):
        scene = self.scene()
        scene['initial_state']['progress']['crafted'][PICK] = 8
        scene['initial_state']['progress']['used'][f'{PICK}:{RESOURCE}'] = 8
        env = self.env(scene)
        step(env, harvest())
        env.history.append(copy.deepcopy(env.history[-1]))
        self.assertFalse(is_complete(env.goal, env.initial, env.state, provenance=env.provenance))
        step(env, craft())
        self.assertFalse(env.success)
        self.assertEqual(env.provenance.crafted_harvest_count(PICK, RESOURCE), 0)

    def test_recovery_replays_causal_state_once_and_preserves_budget(self):
        scene = self.scene(use_count=2)
        uninterrupted = self.env(scene)
        for action in (craft(), equip(), harvest()):
            step(uninterrupted, action)
        uninterrupted.step('not json')
        calls = history_calls(uninterrupted.history)
        record = validated_record(scene, self.catalog, calls, [{'raw': compact(harvest())}], 12,
                                  'fixture', uninterrupted.history)
        resumed = ToolEnvironment(self.catalog)
        for _ in range(2):
            restore(resumed, scene, scene['instruction'], record)
            self.assertEqual(resumed.provenance, uninterrupted.provenance)
            self.assertEqual(len(resumed.history), 4)
            self.assertEqual(resumed.total_reward, 0)
            self.assertFalse(resumed.done)
        self.assertTrue(step(resumed, harvest())[3]['success'])
        self.assertEqual(resumed.provenance.crafted_harvest_count(PICK, RESOURCE), 2)

    def test_checkpoint_snapshot_resume_does_not_double_count_harvest(self):
        train = load_scenarios(ROOT / self.cfg['tasks_path'], 'train')
        sampler = AdaptiveCurriculum(train, self.catalog, self.cfg)
        task = next(s for s in self.tasks if s['split'] == 'train' and s['goal']['kind'] == 'craft_and_use'
                    and s['goal']['use_count'] == 2 and len(s['steps']) <= 4)
        scene = sampler.scenes[task['task_id']]
        env = self.env(scene)
        for action in task['steps'][:-1]:
            step(env, call(action['tool'], **action['args']))
        final = {**task['steps'][-1]['args'], 'count': 1}
        step(env, call('collect_resource', **final))
        env.step('unique checkpoint invalid fixture')
        step(env, call('collect_resource', **final))
        self.assertTrue(env.success)
        events = sampler.observe(scene, [{'success': env.success, 'history': env.history}], {'bucket': 'full'})
        self.assertEqual([event['status'] for event in events], ['accepted'])
        saved = json.loads(json.dumps(sampler.snapshot()))
        resumed = AdaptiveCurriculum(train, self.catalog, self.cfg, saved)
        record = resumed.errors[scene['task_id']][-1]
        env = ToolEnvironment(self.catalog)
        restore(env, scene, scene['instruction'], record)
        goal = scene['goal']
        self.assertEqual(env.provenance.crafted_harvest_count(goal['item'], goal['use_resource']), 1)
        self.assertFalse(env.success)
        self.assertTrue(step(env, call('collect_resource', **final))[3]['success'])
        with self.assertRaises(RuntimeError):
            step(env, call('collect_resource', **final))

    def test_ordinary_craft_requires_no_use_and_excludes_inherited_progress(self):
        scene = self.scene()
        scene['goal'] = {'kind': 'craft', 'item': PICK, 'count': 2}
        scene['initial_state']['progress']['crafted'][PICK] = 4
        env = self.env(scene)
        self.assertFalse(step(env, craft())[3]['success'])
        self.assertTrue(step(env, craft())[3]['success'])
        self.assertFalse(env.provenance.harvested)

    def test_ordinary_obtain_uses_net_inventory_and_accepts_retrieval(self):
        scene = self.scene()
        scene['goal'] = {'kind': 'obtain', 'item': RESOURCE, 'count': 2}
        scene['initial_state']['inventory'][RESOURCE] = 4
        scene['initial_state']['containers']['supply_chest'][RESOURCE] = 1
        env = self.env(scene)
        self.assertFalse(step(env, harvest())[3]['success'])
        self.assertTrue(step(env, call('retrieve_items', item=RESOURCE, container='supply_chest', count=1))[3]['success'])

    def test_ordinary_smelt_requires_actual_new_output(self):
        scene = self.scene()
        scene['goal'] = {'kind': 'smelt', 'item': 'iron_ingot', 'count': 2}
        scene['initial_state']['inventory'].update({'raw_iron': 2, 'iron_ingot': 4, 'coal': 2})
        scene['initial_state']['progress']['smelted']['iron_ingot'] = 4
        env = self.env(scene)
        self.assertFalse(step(env, call('smelt_item', input='raw_iron', count=3))[3]['execution_valid'])
        self.assertFalse(step(env, call('smelt_item', input='raw_iron', count=1))[3]['success'])
        self.assertTrue(step(env, call('smelt_item', input='raw_iron', count=1))[3]['success'])

    def test_budget_and_single_terminal_reward(self):
        sequence = (craft(), equip(), harvest())
        env = self.env(self.scene(), max_steps=2)
        step(env, sequence[0])
        self.assertEqual(step(env, sequence[1])[3]['reason'], 'budget')
        self.assertFalse(env.success)
        env = self.env(self.scene(), max_steps=3)
        rewards = [step(env, action)[1] for action in sequence]
        self.assertAlmostEqual(rewards[-1], .99)
        self.assertTrue(env.success)
        with self.assertRaises(RuntimeError):
            step(env, harvest())

    def test_dataset_builder_rejects_forged_causal_join_for_real_legacy_deltas(self):
        task = self.scene()
        task['steps'] = []
        state = task['initial_state']
        for action in (harvest(), craft()):
            after, events = execute(state, action, self.catalog)
            task['steps'].append({'tool': action['name'], 'args': action['arguments'],
                                  'state_delta': state_delta(state, after), 'events': events})
            state = after
        with self.assertRaisesRegex(DatasetValidationError, task['task_id']):
            build_dataset([task], recipe_catalog=self.catalog)


if __name__ == '__main__':
    unittest.main()
