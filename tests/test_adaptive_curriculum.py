"""Curriculum isolation, reachable starts, progressive budget and exact resume."""
import copy
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dataset.scenario_generator import fingerprint, segments
from rl.core import load_config
from rl.curriculum import AdaptiveCurriculum
from rl.environment import ToolEnvironment, load_scenarios
from rl.recovery import restore


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / 'configs/rl_curriculum.json')
        cls.catalog = json.loads((ROOT / cls.cfg['recipes_path']).read_text())
        cls.tasks = json.loads((ROOT / cls.cfg['tasks_path']).read_text())
        cls.data = json.loads((ROOT / cls.cfg['adaptive_curriculum_path']).read_text())
        cls.sampler = AdaptiveCurriculum(load_scenarios(ROOT / cls.cfg['tasks_path'], 'train'), cls.catalog, cls.cfg)

    def test_train_isolation_and_augmentation_disjointness(self):
        seen = {fingerprint(s['goal'], s['initial_state']) for s in self.tasks}
        reserved = {s['metadata']['composition_signature'] for s in self.tasks if s['metadata']['test_partition'] == 'composition'}
        heldout = set(json.loads((ROOT / 'configs/multistep_v1.json').read_text())['heldout_targets'])
        extra = self.data['extra_scenes']
        for s in extra:
            self.assertEqual(s['split'], 'train')
            fp = fingerprint(s['goal'], s['initial_state'])
            self.assertNotIn(fp, seen)
            seen.add(fp)
            self.assertFalse(segments(s['metadata']['composition_signature']) & reserved)
            self.assertNotIn(s['goal']['item'], heldout)
            self.assertNotIn('steps', s)
        self.assertEqual(len(self.sampler.scenes), 1000 + len(extra))

    def test_bridge_preserves_initial_goal_history_and_total_budget(self):
        tid = next(k for k, v in self.data['bridges'].items() if any(r['witness_steps'] == 1 for r in v))
        scene = self.sampler.scenes[tid]
        record = next(r for r in self.data['bridges'][tid] if r['witness_steps'] == 1)
        env = ToolEnvironment(self.catalog, self.cfg['max_steps'])
        o = restore(env, scene, scene['instruction'], record)
        self.assertEqual(env.goal, scene['goal'])
        self.assertEqual(env.initial, scene['initial_state'])
        self.assertEqual(len(o['history']), len(record['calls']))
        self.assertEqual(env.total_reward, 0)
        self.assertNotIn('witness', o)
        for _ in range(self.cfg['max_steps'] - len(record['calls'])):
            env.step('invalid')
        self.assertTrue(env.done)
        self.assertEqual(len(env.history), self.cfg['max_steps'])

    def test_fixed_mix_and_progressive_suffix_length(self):
        sampler = copy.deepcopy(self.sampler)
        rng = random.Random(42)
        modes = [sampler.choose(i, rng)[2]['mode'] for i in range(1, 11)]
        self.assertEqual({k: modes.count(k) for k in set(modes)}, {'hard': 5, 'bridge': 3, 'uniform': 2})
        for update, stage in [(2, 1), (302, 2), (602, 3)]:
            scene, record, info = sampler.choose(update, rng)
            self.assertEqual(info['stage'], stage)
            self.assertLessEqual(record['witness_steps'], stage)
            self.assertEqual(scene['task_id'], record['task_id'])

    def test_statistics_and_rng_resume_exactly(self):
        sampler = copy.deepcopy(self.sampler)
        rng = random.Random(42)
        scene, _, info = sampler.choose(1, rng)
        sampler.observe(scene, [{'success': False, 'history': []}] * 4, info)
        saved, state = copy.deepcopy(sampler.snapshot()), rng.getstate()
        restored = copy.deepcopy(self.sampler)
        restored.stats, restored.last, restored.errors = saved['stats'], saved['last'], saved['errors']
        rng2 = random.Random()
        rng2.setstate(state)
        for i in range(2, 30):
            self.assertEqual(sampler.choose(i, rng), restored.choose(i, rng2))

    def test_original_and_bridge_statistics_are_separate(self):
        sampler = copy.deepcopy(self.sampler)
        scene, _, info = sampler.choose(2, random.Random(42))
        before = sampler.probability(scene['task_id'])
        sampler.observe(scene, [{'success': False, 'history': []}] * 4, info)
        self.assertEqual(sampler.probability(scene['task_id']), before)
        self.assertLess(sampler.probability(scene['task_id'], info['bucket']), .5)

    def test_prefix_tampering_and_validation_usage_rejected(self):
        tid, rows = next(iter(self.data['bridges'].items()))
        scene, record = copy.deepcopy(self.sampler.scenes[tid]), copy.deepcopy(rows[0])
        scene['split'] = 'valid'
        with self.assertRaises(ValueError):
            restore(ToolEnvironment(self.catalog), scene, scene['instruction'], record)
        scene['split'] = 'train'
        record['state_sha256'] = 'invalid'
        with self.assertRaises(ValueError):
            restore(ToolEnvironment(self.catalog), scene, scene['instruction'], record)


if __name__ == '__main__':
    unittest.main()
