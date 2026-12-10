import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from rl.core import adapter_identities, digest, load_config
from rl.policy import Policy
from scripts import evaluate_rl, preflight_rl


class Parameter:
    def __init__(self):
        self.requires_grad = False
        self.grad = None

    def requires_grad_(self, enabled):
        self.requires_grad = enabled

    def numel(self):
        return 1


class MockPeftModel:
    """Replicate the requires_grad changes made by PEFT 0.15.2 set_adapter."""

    def __init__(self):
        self.actor = Parameter()
        self.reference = Parameter()
        self.config = SimpleNamespace()
        self.load_adapter = Mock()

    def modules(self):
        return []

    def named_parameters(self):
        return [('lora_A.default.weight', self.actor), ('lora_A.reference.weight', self.reference)]

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def requires_grad_(self, enabled):
        for p in self.parameters():
            p.requires_grad_(enabled)

    def set_adapter(self, name):
        self.active_adapter = name
        self.actor.requires_grad_(name == 'default')
        self.reference.requires_grad_(name == 'reference')

    def get_input_embeddings(self):
        return SimpleNamespace(weight=SimpleNamespace(device='cuda:0', dtype='bf16'))


class PreflightActorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.cfg = load_config(ROOT / 'configs/rl_handoff.json')
        self.cfg['gradient_checkpointing'] = False
        self.actor_path = self.make_adapter('next-actor')
        self.reference_path = self.make_adapter('fixed-reference')
        for role, path in [('actor', self.actor_path), ('reference', self.reference_path)]:
            self.cfg[f'{role}_adapter'] = str(path)
            self.cfg[f'{role}_adapter_sha256'] = digest(path / 'adapter_model.safetensors')

    def make_adapter(self, name):
        directory = self.directory / name
        directory.mkdir()
        (directory / 'adapter_model.safetensors').write_bytes(name.encode())
        (directory / 'adapter_config.json').write_text(json.dumps({
            'base_model_name_or_path': self.cfg['model_name'],
        }))
        return directory

    def mock_model_dependencies(self):
        tokenizer = Mock()
        tokenizer.pad_token_id = 1
        tokenizer.apply_chat_template.return_value = [1, 2]
        base = Mock()
        base.to.return_value = base
        base.config.model_type = 'qwen3'
        base.config.name_or_path = self.cfg['model_name']
        base.config._commit_hash = self.cfg['model_revision']
        model = MockPeftModel()
        self.peft_load = Mock(return_value=model)
        self.torch = SimpleNamespace(
            bfloat16='bf16', float32='fp32', manual_seed=Mock(),
            nn=SimpleNamespace(Dropout=type('Dropout', (), {})),
            cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                                 current_device=lambda: 0, manual_seed_all=Mock(),
                                 get_device_name=lambda *_: 'mock GPU',
                                 get_device_properties=lambda *_: SimpleNamespace(total_memory=1),
                                 max_memory_allocated=lambda: 1),
        )
        modules = {
            'torch': self.torch,
            'peft': SimpleNamespace(LoraConfig=Mock(), PeftModel=SimpleNamespace(from_pretrained=self.peft_load),
                                   get_peft_model=Mock(return_value=model)),
            'transformers': SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=base))),
        }
        return model, patch.dict(sys.modules, modules), patch(
            'rl.policy.load_tokenizer', return_value=(tokenizer, self.cfg['model_revision']))

    def run_cli(self, *flags, mock_setup=None):
        config = self.directory / 'test_config.json'
        config.write_text(json.dumps(self.cfg), encoding='utf-8')
        if mock_setup is None:
            cmd = [sys.executable, '-X', 'utf8', 'scripts/preflight_rl.py']
        else:
            cmd = [sys.executable, '-X', 'utf8', '-c', mock_setup]
        return subprocess.run([*cmd, '--config', str(config), *flags], cwd=ROOT,
                              capture_output=True, text=True, encoding='utf-8', check=False)

    def test_both_handoffs_verify_actual_files_against_release_hashes(self):
        released = json.loads((ROOT / 'models/manifest.json').read_text())
        for config in ('rl_handoff.json', 'rl_handoff_curriculum.json'):
            with self.subTest(config=config):
                cfg = load_config(ROOT / 'configs' / config)
                identities = adapter_identities(cfg)
                for role, directory in [('actor', 'rl_78'), ('reference', 'sft_warmup')]:
                    self.assertEqual(Path(identities[role]['adapter_path']), ROOT / 'models' / directory)
                    self.assertEqual(identities[role]['adapter_sha256'],
                                     released[directory]['sha256']['adapter_model.safetensors'])

    def test_reference_only_config_cannot_fall_back_to_sft_actor(self):
        cfg = {**self.cfg, 'actor_adapter': None, 'actor_adapter_sha256': None}
        cfg['initial_adapter'] = cfg.pop('reference_adapter')
        with self.assertRaisesRegex(ValueError, 'Set actor_adapter explicitly'):
            Policy(cfg)

    def test_swapped_roles_fail_the_configured_pins(self):
        cfg = {**self.cfg, 'actor_adapter': str(self.reference_path), 'reference_adapter': str(self.actor_path)}
        with self.assertRaisesRegex(ValueError, 'actor adapter SHA256 mismatch'):
            adapter_identities(cfg)

    def test_legacy_reference_key_does_not_override_explicit_reference(self):
        cfg = {**self.cfg, 'initial_adapter': 'unused-reference'}
        self.assertEqual(Path(adapter_identities(cfg)['reference']['adapter_path']), self.reference_path)
        del cfg['reference_adapter']
        cfg['initial_adapter'] = str(self.reference_path)
        self.assertEqual(Path(adapter_identities(cfg)['reference']['adapter_path']), self.reference_path)

    def test_remote_preflight_mounts_actor_and_reference_from_current_config(self):
        scene = next(s for s in json.loads((ROOT / self.cfg['tasks_path']).read_text(encoding='utf-8'))
                     if s['split'] == 'train' and s['metadata']['difficulty'] == 'L0')
        tasks = self.directory / 'tasks.json'
        tasks.write_text(json.dumps([scene]), encoding='utf-8')
        self.cfg['tasks_path'] = str(tasks)
        self.cfg['validation']['instruction_variant'] = 2
        versions = dict(line.split('==') for line in (ROOT / 'configs/requirements_rl.txt').read_text().splitlines()
                        if line and not line.startswith('#'))
        model, modules, tokenizer = self.mock_model_dependencies()
        with (modules, tokenizer, patch.object(preflight_rl, 'require_remote'),
              patch('importlib.metadata.version', side_effect=versions.__getitem__),
              patch.object(preflight_rl, 'check_model', return_value={}) as smoke):
            report = preflight_rl.remote_checks(self.cfg, model_smoke=True)
        self.assertEqual(self.peft_load.call_args.args[1], str(self.actor_path))
        model.load_adapter.assert_called_once_with(str(self.reference_path), adapter_name='reference', is_trainable=False)
        policy = smoke.call_args.args[0]
        self.assertEqual(policy.model.active_adapter, 'default')
        self.assertEqual(report['instruction_variant'], 2)
        for role, path in [('actor', self.actor_path), ('reference', self.reference_path)]:
            self.assertEqual(report['model'][role]['adapter_path'], str(path))
            self.assertEqual(report['model'][role]['adapter_sha256'], digest(path / 'adapter_model.safetensors'))
        self.assertEqual(report['model']['actor']['tokenizer_revision'], self.cfg['model_revision'])

    def test_actor_sha256_mismatch_fails_before_cuda(self):
        (self.actor_path / 'adapter_model.safetensors').write_bytes(b'wrong actor')
        result = self.run_cli('--model-smoke')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('actor adapter SHA256 mismatch', result.stderr)

    def test_reference_sha256_mismatch_fails_before_cuda(self):
        (self.reference_path / 'adapter_model.safetensors').write_bytes(b'wrong reference')
        result = self.run_cli('--model-smoke')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('reference adapter SHA256 mismatch', result.stderr)

    def test_model_initialization_failure_exits_preflight_nonzero(self):
        setup = """
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
from scripts import preflight_rl

torch = SimpleNamespace(manual_seed=Mock(), cuda=SimpleNamespace(is_available=lambda: True, manual_seed_all=Mock()))
versions = dict(line.split('==') for line in (preflight_rl.ROOT / 'configs/requirements_rl.txt').read_text().splitlines()
                if line and not line.startswith('#'))
with (patch.dict(sys.modules, {'torch': torch}), patch.object(preflight_rl, 'require_remote'),
      patch.object(preflight_rl, 'static_checks'), patch.object(preflight_rl, 'run_context'),
      patch('importlib.metadata.version', side_effect=versions.__getitem__),
      patch('rl.policy.Policy', side_effect=RuntimeError('mock adapter mount failed'))):
    preflight_rl.main()
"""
        result = self.run_cli('--remote', '--model-smoke', mock_setup=setup)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('RuntimeError: mock adapter mount failed', result.stderr)

    def test_reference_remains_frozen_inside_switch_and_on_exception(self):
        model, modules, tokenizer = self.mock_model_dependencies()
        with modules, tokenizer:
            policy = Policy(self.cfg)
        self.assertTrue(model.actor.requires_grad)
        self.assertFalse(model.reference.requires_grad)
        with self.assertRaisesRegex(RuntimeError, 'mock scoring failed'):
            with policy.reference_context():
                self.assertEqual(model.active_adapter, 'reference')
                self.assertFalse(model.reference.requires_grad)
                self.assertFalse(model.actor.requires_grad)
                raise RuntimeError('mock scoring failed')
        self.assertEqual(model.active_adapter, 'default')
        self.assertTrue(model.actor.requires_grad)
        self.assertFalse(model.reference.requires_grad)
        self.assertIsNone(model.reference.grad)

    def test_inference_actor_remains_frozen_after_reference_switch(self):
        model, modules, tokenizer = self.mock_model_dependencies()
        with modules, tokenizer:
            policy = Policy(self.cfg, trainable=False)
        with policy.reference_context():
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertEqual(model.active_adapter, 'default')
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        for score in (policy.log_prob_sum, policy.log_prob_sums):
            with self.assertRaisesRegex(ValueError, 'Reference scoring cannot request gradients'):
                score(None, reference=True, grad=True)

    def test_bf16_source_comparison_accepts_only_the_exact_reference_conversion(self):
        mounted, stored = Mock(dtype='float32', shape=[1]), Mock()
        mounted.detach.return_value.cpu.return_value.contiguous.return_value = mounted
        mounted.reshape.return_value.view.return_value.numpy.return_value.tobytes.return_value = b'mounted'
        rounded = stored.to.return_value
        torch = SimpleNamespace(bfloat16='bf16', uint8='uint8',
                                equal=Mock(side_effect=lambda actual, expected: actual is mounted and expected is rounded))
        policy = SimpleNamespace(model=MockPeftModel(), adapters=adapter_identities(self.cfg), torch=torch)
        modules = {
            'peft': SimpleNamespace(get_peft_model_state_dict=Mock(return_value={'tensor': mounted})),
            'safetensors.torch': SimpleNamespace(load=Mock(return_value={'tensor': stored})),
        }
        with patch.dict(sys.modules, modules):
            preflight_rl.mounted_adapter_sha256(policy, 'reference', 'reference', verify_source=True)
            stored.to.assert_called_once_with(torch.bfloat16)
            with self.assertRaisesRegex(RuntimeError, 'Mounted actor adapter tensor'):
                preflight_rl.mounted_adapter_sha256(policy, 'actor', 'default', verify_source=True)
            torch.equal.side_effect = None
            torch.equal.return_value = False
            with self.assertRaisesRegex(RuntimeError, 'Mounted reference adapter tensor'):
                preflight_rl.mounted_adapter_sha256(policy, 'reference', 'reference', verify_source=True)

    def test_actor_override_uses_its_own_file_without_changing_reference(self):
        checkpoint = self.make_adapter('checkpoint-4')
        identities = adapter_identities(self.cfg, checkpoint)
        self.assertEqual(Path(identities['actor']['adapter_path']), checkpoint)
        self.assertEqual(identities['actor']['adapter_sha256'], digest(checkpoint / 'adapter_model.safetensors'))
        self.assertIsNone(identities['actor']['expected_adapter_sha256'])
        self.assertEqual(Path(identities['reference']['adapter_path']), self.reference_path)
        self.assertEqual(adapter_identities(self.cfg, self.actor_path), adapter_identities(self.cfg))

    def test_evaluation_uses_configured_actor_and_explicit_base_baseline(self):
        for flags, expected in (([], str(self.actor_path)), (['--base-model'], None)):
            with self.subTest(flags=flags):
                model, modules, tokenizer = self.mock_model_dependencies()
                cfg_path = self.directory / 'evaluation_config.json'
                cfg_path.write_text(json.dumps(self.cfg))
                versions = dict.fromkeys(('torch', 'transformers', 'peft', 'accelerate'), 'mock')
                with (modules, tokenizer, redirect_stdout(StringIO()),
                      patch('importlib.metadata.version', side_effect=versions.__getitem__),
                      patch.object(evaluate_rl, 'require_remote'), patch.object(evaluate_rl, 'load_scenarios', return_value=[]),
                      patch.object(evaluate_rl, 'evaluate', return_value=({}, [])), patch.object(evaluate_rl, 'run_context', return_value={}),
                      patch.object(evaluate_rl, 'create_run', return_value=self.directory),
                      patch.object(sys, 'argv', ['evaluate_rl.py', '--config', str(cfg_path), *flags])):
                    evaluate_rl.main()
                context = json.loads((self.directory / 'run_context.json').read_text())
                self.assertEqual(context['adapter'], expected)
                self.assertEqual(model.load_adapter.called, bool(expected))


if __name__ == '__main__':
    unittest.main()
