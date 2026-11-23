"""Early validation must detect regressions and use the same scenario set."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('early_validation', Path(__file__).resolve().parents[1] / 'scripts/check_rl_early.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EarlyValidationTests(unittest.TestCase):
    def test_paired_gains_do_not_hide_regressions(self):
        a = [{'task_id': str(i), 'success': ok, 'difficulty': 'L1'} for i, ok in enumerate([True, False, False])]
        b = [{'task_id': str(i), 'success': ok, 'difficulty': 'L1'} for i, ok in enumerate([False, True, True])]
        result = module.compare(a, list(reversed(b)))
        self.assertEqual(result['gains'], ['1', '2'])
        self.assertEqual(result['regressions'], ['0'])
        self.assertEqual(result['net_gain'], 1)

    def test_changed_or_duplicate_scenarios_are_rejected(self):
        a = [{'task_id': 'a', 'success': True, 'difficulty': 'L0'}]
        b = [{'task_id': 'b', 'success': True, 'difficulty': 'L0'}]
        with self.assertRaises(ValueError):
            module.compare(a, b)
        with self.assertRaises(ValueError):
            module.compare(a + a, a)


if __name__ == '__main__':
    unittest.main()
