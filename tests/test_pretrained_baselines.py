"""Model-free checks of baseline protocol boundaries and environment equivalence."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pretrained_baselines import baseline_messages, environment_input, normalize_call, summarize
from rl.environment import ToolEnvironment, messages
from rl.training import evaluate


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT / 'configs/recipe_catalog.json').read_text())
        cls.tasks = json.loads((ROOT / 'data/datasets/multistep_v1/tasks.json').read_text())

    def scene(self):
        scene = copy.deepcopy(next(s for s in self.tasks if s['split'] == 'train'))
        scene['goal'] = {'kind': 'craft', 'item': 'torch', 'count': 4}
        scene['instruction'] = '请新制作4个火把。'
        scene['initial_state']['inventory'] = {'coal': 1, 'stick': 1}
        scene['initial_state']['progress'] = {'crafted': {}, 'smelted': {}, 'used': {}}
        return scene

    def test_native_wrappers_preserve_exact_action(self):
        call = {'name': 'craft_item', 'arguments': {'item': 'torch', 'count': 4}}
        outputs = [json.dumps(call), json.dumps([call]), '<tool_call>' + json.dumps(call) + '</tool_call>',
                   json.dumps({'tool_calls': [{'id': 'one', 'type': 'function',
                       'function': {'name': 'craft_item', 'arguments': json.dumps(call['arguments'])}}]})]
        for raw in outputs:
            self.assertEqual(json.loads(normalize_call(raw, 'native_tools')), call)

    def test_multiple_calls_are_not_silently_dropped(self):
        raw = '[{"name":"equip_item","arguments":{"item":"stone_pickaxe"}},' \
              '{"name":"collect_resource","arguments":{"resource":"coal","count":1}}]'
        with self.assertRaises(ValueError):
            normalize_call(raw, 'native_tools')

    def test_argument_errors_are_not_repaired(self):
        for args in [{'item': 'torch', 'count': '4'}, {'item': 'torch', 'count': True},
                     {'item': 'torch', 'count': 65}, {'item': 'torch', 'count': 4, 'extra': 1}]:
            with self.assertRaises(ValueError):
                normalize_call(json.dumps({'name': 'craft_item', 'arguments': args}), 'native_tools')

    def test_duplicate_keys_and_nonfinite_values_rejected(self):
        for raw in ['{"name":"craft_item","name":"equip_item","arguments":{"item":"torch"}}',
                    '{"name":"craft_item","arguments":{"item":"torch","count":NaN}}']:
            with self.assertRaises(ValueError):
                normalize_call(raw, 'native_tools')

    def test_plain_json_uses_existing_strict_contract(self):
        with self.assertRaises(ValueError):
            normalize_call('<tool_call>{"name":"equip_item","arguments":{"item":"stone_pickaxe"}}</tool_call>', 'plain_json')

    def test_native_and_plain_share_observation_without_hidden_goal(self):
        env = ToolEnvironment(self.catalog)
        observation = env.reset(self.scene())
        original = copy.deepcopy(observation)
        native = baseline_messages(observation, 'native_tools')
        plain = baseline_messages(observation, 'plain_json')
        self.assertEqual(plain, messages(observation))
        self.assertEqual(json.loads(native[1]['content']), json.loads(plain[1]['content']))
        self.assertEqual(set(json.loads(native[1]['content'])), {'state', 'history', 'recipe_knowledge', 'instruction'})
        self.assertEqual(observation, original)

    def test_native_call_executes_in_the_same_environment(self):
        env = ToolEnvironment(self.catalog)
        env.reset(self.scene())
        raw = '<tool_call>{"name":"craft_item","arguments":{"item":"torch","count":4}}</tool_call>'
        _, _, done, info = env.step(normalize_call(raw, 'native_tools'))
        self.assertTrue(done)
        self.assertTrue(info['success'])
        self.assertEqual(env.state['inventory']['torch'], 4)

    def test_summary_matches_existing_evaluator(self):
        class Policy:
            def sample(self, turns, greedy=False):
                return {'raw': '{"name":"craft_item","arguments":{"item":"torch","count":4}}', 'truncated': False}
        old, rows = evaluate(Policy(), [self.scene()], self.catalog, {'max_steps': 12, 'rewards': {}})
        self.assertEqual(summarize(rows), old)

    def test_plain_json_preserves_failure_feedback_and_next_observation(self):
        original, baseline = ToolEnvironment(self.catalog), ToolEnvironment(self.catalog)
        original.reset(self.scene()); baseline.reset(self.scene())
        for raw in ['{"name":"equip_item","arguments":{"item":"torch","count":1}}',
                    '{"name":"craft_item","arguments":{"item":"torch","count":"4"}}',
                    'not JSON', '{"name":"craft_item","arguments":{"item":"torch","count":4}}']:
            adapted, error = environment_input(raw, 'plain_json')
            self.assertIsNone(error)
            self.assertEqual(original.step(raw), baseline.step(adapted))


if __name__ == '__main__':
    unittest.main(verbosity=2)
