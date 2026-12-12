"""Regression tests for supervisor reliability fixes (Codex review B1-B6)."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from safetensors.torch import save_file

import train_supervisor as sup
from rl.checkpointing import (MANIFEST_NAME, build_manifest, config_sha256,
                              publish_checkpoint, verify_checkpoint, verify_unchanged,
                              write_manifest)
from rl.training import group_epilogue

import analyze_experiment as ana


def make_checkpoint(directory, name='checkpoint_1', update=1, cfg=None, source='source-hash',
                    drop=(), overrides=None, with_manifest=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({'lora_A.weight': torch.zeros(2, 2)}, str(directory / 'adapter_model.safetensors'))
    (directory / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'lora_alpha': 16, 'target_modules': ['q']}))
    rng = random.Random(0)
    state = {
        'optimizer': {'state': {0: {'step': torch.tensor(1.0), 'exp_avg': torch.zeros(2)}},
                      'param_groups': [{'lr': 1e-5, 'weight_decay': 0.0}]},
        'update': update, 'best_success': -1.0, 'config': cfg if cfg is not None else {},
        'python_rng': rng.getstate(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': [],
        'zero_signal': 0, 'no_success': 0, 'seen_scene_ids': [], 'adaptive_curriculum': None,
        'source_sha256': source,
    }
    state.update(overrides or {})
    for key in drop:
        state.pop(key, None)
    torch.save(state, directory / 'training_state.pt')
    if with_manifest:
        write_manifest(directory, build_manifest(directory, name, state['update'],
                                                 state['config'], state['source_sha256']))
    return directory


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def make_run_dir(base, target=3, cfg=None, complete=True):
    run = Path(base) / 'run'
    run.mkdir(parents=True)
    fixture = make_checkpoint(run / f'checkpoint_{target}', name=f'checkpoint_{target}',
                              update=target, cfg=cfg)
    write_jsonl(run / 'metrics.jsonl',
                [{'update': u, 'signal_group': True, 'loss': 0.1, 'seconds': 1.0}
                 for u in range(1, target + 1)])
    write_jsonl(run / 'rollouts.jsonl', [{'update': u} for u in range(1, target + 1)])
    (run / 'config.json').write_text(json.dumps(cfg or {}))
    (run / 'run_context.json').write_text(json.dumps({'sha256': 'source-hash'}))
    if complete:
        (run / 'run_complete.json').write_text(json.dumps({
            'updates': target, 'first_update': 1, 'last_update': target,
            'final_checkpoint': f'checkpoint_{target}',
            'config_sha256': config_sha256(cfg or {}),
            'source_sha256': 'source-hash', 'metrics_rows': target}))
    return run


class MetricsTailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'metrics.jsonl'
        self.tail = sup.MetricsTail(self.path)

    def test_half_written_line_is_not_consumed_until_completed(self):
        row = {'update': 1, 'task_id': 'valid_main_A_wood_L0_001', 'loss': 0.25}
        text = json.dumps(row, ensure_ascii=False).encode('utf-8')
        self.path.write_bytes(text[:15])
        rows, errors = self.tail.read()
        self.assertEqual(rows, [])
        self.assertEqual(errors, [])
        self.assertEqual(self.tail.offset, 0)
        self.path.write_bytes(text)
        rows, _ = self.tail.read()
        self.assertEqual(rows, [])
        self.assertEqual(self.tail.offset, 0)
        with self.path.open('ab') as handle:
            handle.write(b'\r\n')
        rows, errors = self.tail.read()
        self.assertEqual(rows, [row])
        self.assertEqual(errors, [])
        self.assertEqual(self.tail.offset, self.path.stat().st_size)
        self.assertEqual(self.tail.read(), ([], []))

    def test_multibyte_split_and_blank_lines(self):
        row = {'update': 2, 'task_id': '铁镐合成任务'}
        text = json.dumps(row, ensure_ascii=False).encode('utf-8')
        cut = text.index('铁'.encode('utf-8')) + 1  # inside the multi-byte character
        self.path.write_bytes(b'\n' + text[:cut])
        rows, errors = self.tail.read()
        self.assertEqual(rows, [])
        self.assertEqual(errors, [])
        with self.path.open('ab') as handle:
            handle.write(text[cut:] + b'\n')
        rows, errors = self.tail.read()
        self.assertEqual(rows, [row])
        self.assertEqual(errors, [])

    def test_complete_bad_line_is_reported_once(self):
        self.path.write_bytes(b'not json\n{"update": 1}\n')
        rows, errors = self.tail.read()
        self.assertEqual(rows, [{'update': 1}])
        self.assertEqual([e['event'] for e in errors], ['metric_line_invalid'])
        self.assertEqual(self.tail.read(), ([], []))

    def test_truncated_file_resets_offset_and_rereads(self):
        self.path.write_bytes(b'{"update": 1}\n{"update": 2}\n')
        rows, _ = self.tail.read()
        self.assertEqual([r['update'] for r in rows], [1, 2])
        self.path.write_bytes(b'{"update": 1}\n')
        rows, errors = self.tail.read()
        self.assertEqual([e['event'] for e in errors], ['metrics_truncated'])
        self.assertEqual([r['update'] for r in rows], [1])


class CheckpointLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_staging_directory_is_not_a_candidate(self):
        run = self.base / 'run'
        run.mkdir()
        (run / '.checkpoint_10.writing-123').mkdir()
        seen = set()
        self.assertEqual(sup.list_new_checkpoints(run, seen), [])
        self.assertEqual(seen, set())
        make_checkpoint(run / 'checkpoint_10', name='checkpoint_10', update=10)
        found = sup.list_new_checkpoints(run, seen)
        self.assertEqual([p.name for p in found], ['checkpoint_10'])
        self.assertEqual(sup.list_new_checkpoints(run, seen), [])

    def test_interrupted_publish_leaves_no_final_checkpoint(self):
        run = self.base / 'run'
        run.mkdir()

        def writer(directory):
            save_file({'w': torch.zeros(1)}, str(directory / 'adapter_model.safetensors'))
            raise RuntimeError('disk full')

        with self.assertRaises(RuntimeError):
            publish_checkpoint(run, 'checkpoint_5', writer)
        self.assertFalse((run / 'checkpoint_5').exists())
        self.assertEqual([p.name for p in run.iterdir()], [])

    def test_publish_makes_complete_checkpoint_visible(self):
        run = self.base / 'run'
        run.mkdir()

        def writer(directory):
            save_file({'w': torch.zeros(1)}, str(directory / 'adapter_model.safetensors'))
            (directory / 'adapter_config.json').write_text(json.dumps({'r': 4}))
            torch.save({'update': 5}, directory / 'training_state.pt')

        publish_checkpoint(run, 'checkpoint_5', writer)
        self.assertTrue((run / 'checkpoint_5').is_dir())
        self.assertEqual([p.name for p in run.iterdir()], ['checkpoint_5'])

    def test_tampered_adapter_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1')
        with (checkpoint / 'adapter_model.safetensors').open('ab') as handle:
            handle.write(b'x')
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('sha256' in e or 'unreadable' in e for e in info['errors']))


class CheckpointVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_valid_checkpoint_is_accepted(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', update=1)
        info = verify_checkpoint(checkpoint)
        self.assertTrue(info['valid'], info['errors'])
        self.assertEqual(info['update'], 1)
        self.assertGreater(info['adapter_tensors'], 0)
        self.assertGreater(info['optimizer_state_tensors'], 0)
        self.assertEqual(info['scheduler'], 'not_configured')

    def test_missing_adapter_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1')
        (checkpoint / 'adapter_model.safetensors').unlink()
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('adapter_model' in e for e in info['errors']))

    def test_missing_manifest_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1')
        (checkpoint / MANIFEST_NAME).unlink()
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('manifest' in e for e in info['errors']))

    def test_missing_optimizer_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', drop=('optimizer',))
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('optimizer' in e for e in info['errors']))

    def test_missing_rng_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', drop=('python_rng',))
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('RNG' in e for e in info['errors']))

    def test_training_state_update_mismatch_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_10', name='checkpoint_10', update=9)
        info = verify_checkpoint(checkpoint)
        self.assertFalse(info['valid'])
        self.assertTrue(any('update' in e for e in info['errors']))

    def test_config_hash_mismatch_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', cfg={'weight_decay': 0.0})
        info = verify_checkpoint(checkpoint, cfg={'weight_decay': 0.01})
        self.assertFalse(info['valid'])
        self.assertTrue(any('config' in e for e in info['errors']))

    def test_scheduler_state_is_checked(self):
        good = make_checkpoint(self.base / 'checkpoint_1',
                               overrides={'scheduler': {'state': {}, 'param_groups': [{}]}})
        self.assertTrue(verify_checkpoint(good)['valid'])
        bad = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2,
                              overrides={'scheduler': {}})
        info = verify_checkpoint(bad)
        self.assertFalse(info['valid'])
        self.assertTrue(any('scheduler' in e for e in info['errors']))

    def test_changed_after_verification_detected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1')
        recorded = verify_checkpoint(checkpoint)
        self.assertTrue(recorded['valid'])
        state = checkpoint / 'training_state.pt'
        state.write_bytes(state.read_bytes() + b'x')
        info = verify_unchanged(checkpoint, recorded)
        self.assertFalse(info['valid'])
        self.assertTrue(any('changed after verification' in e for e in info['errors']))

    def test_restart_scan_reobserves_committed_checkpoint(self):
        run = self.base / 'run'
        run.mkdir()
        make_checkpoint(run / 'checkpoint_3', name='checkpoint_3', update=3)
        first = sup.list_new_checkpoints(run, set())
        second = sup.list_new_checkpoints(run, set())
        self.assertEqual([p.name for p in first], ['checkpoint_3'])
        self.assertEqual([p.name for p in second], ['checkpoint_3'])
        info = verify_checkpoint(first[0])
        self.assertTrue(info['valid'])


class ExitSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_completion_requires_final_checkpoint(self):
        run = make_run_dir(self.base, target=3)
        ok, details, errors = sup.validate_completion(run, 3, {}, {1, 2, 3})
        self.assertTrue(ok, errors)
        self.assertEqual(details['metrics_last_update'] if 'metrics_last_update' in details else 3, 3)
        (run / 'checkpoint_3' / 'adapter_model.safetensors').unlink()
        ok, _, errors = sup.validate_completion(run, 3, {}, {1, 2, 3})
        self.assertFalse(ok)
        self.assertTrue(any('adapter_model' in e for e in errors))

    def test_completion_requires_flushed_metrics_and_run_complete(self):
        run = make_run_dir(self.base, target=2)
        ok, _, errors = sup.validate_completion(run, 2, {}, {1, 2})
        self.assertTrue(ok, errors)
        (run / 'run_complete.json').unlink()
        ok, _, errors = sup.validate_completion(run, 2, {}, {1, 2})
        self.assertFalse(ok)
        self.assertTrue(any('run_complete' in e for e in errors))
        run2 = make_run_dir(self.base / 'second', target=2)
        metrics = run2 / 'metrics.jsonl'
        metrics.write_bytes(metrics.read_bytes().rstrip(b'\n'))
        ok, _, errors = sup.validate_completion(run2, 2, {}, {1, 2})
        self.assertFalse(ok)
        self.assertTrue(any('not flushed' in e for e in errors))

    def test_pause_requires_exit_zero_and_valid_state(self):
        run = make_run_dir(self.base, target=3, complete=False)
        make_checkpoint(run / 'checkpoint_pause_2', name='checkpoint_pause_2', update=2)
        write_jsonl(run / 'metrics.jsonl', [{'update': u} for u in range(1, 3)])
        (run / 'pause_state.json').write_text(json.dumps(
            {'update': 2, 'checkpoint': 'checkpoint_pause_2'}))
        ok, details, errors = sup.validate_pause_state(run, {})
        self.assertTrue(ok, errors)
        self.assertEqual(sup.classify_exit(code=0, pause_ok=True, complete_ok=False,
                                           failure_present=False, attempts_left=True,
                                           resume_available=True), 'PAUSED')
        self.assertEqual(sup.classify_exit(code=1, pause_ok=True, complete_ok=False,
                                           failure_present=False, attempts_left=True,
                                           resume_available=True), 'RECOVER')
        self.assertEqual(sup.classify_exit(code=1, pause_ok=True, complete_ok=False,
                                           failure_present=False, attempts_left=False,
                                           resume_available=True), 'FAILED')
        (run / 'pause_state.json').write_text('')
        ok, _, errors = sup.validate_pause_state(run, {})
        self.assertFalse(ok)
        self.assertEqual(sup.classify_exit(code=0, pause_ok=False, complete_ok=False,
                                           failure_present=False, attempts_left=True,
                                           resume_available=True), 'INCOMPLETE')

    def test_completion_vs_failure_classification(self):
        self.assertEqual(sup.classify_exit(code=0, pause_ok=False, complete_ok=True,
                                           failure_present=False, attempts_left=True,
                                           resume_available=False), 'COMPLETED')
        self.assertEqual(sup.classify_exit(code=1, pause_ok=False, complete_ok=False,
                                           failure_present=True, attempts_left=True,
                                           resume_available=True), 'FAILED')
        self.assertEqual(sup.classify_exit(code=1, pause_ok=False, complete_ok=False,
                                           failure_present=False, attempts_left=True,
                                           resume_available=True), 'RECOVER')
        self.assertEqual(sup.classify_exit(code=1, pause_ok=False, complete_ok=False,
                                           failure_present=False, attempts_left=False,
                                           resume_available=False), 'FAILED')
        self.assertEqual(sup.classify_exit(code=2, pause_ok=False, complete_ok=False,
                                           failure_present=False, attempts_left=True,
                                           resume_available=False), 'FAILED')


class GroupEpilogueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pause_file = Path(self.tmp.name) / 'pause.request'
        self.pause_file.write_text('{"reason": "test"}')

    def test_validation_runs_before_pause(self):
        calls = []
        paused = group_epilogue(update=50, total_updates=100, pause_file=str(self.pause_file),
                                validate=lambda: calls.append('validate'),
                                check_stop=lambda: calls.append('stop'),
                                pause=lambda: calls.append('pause'))
        self.assertTrue(paused)
        self.assertEqual(calls, ['validate', 'stop', 'pause'])

    def test_stop_threshold_wins_over_pause(self):
        calls = []

        def stop():
            calls.append('stop')
            raise RuntimeError('stop threshold reached')

        with self.assertRaises(RuntimeError):
            group_epilogue(update=50, total_updates=100, pause_file=str(self.pause_file),
                           validate=lambda: calls.append('validate'),
                           check_stop=stop,
                           pause=lambda: calls.append('pause'))
        self.assertEqual(calls, ['validate', 'stop'])

    def test_pause_is_ignored_on_final_update(self):
        calls = []
        paused = group_epilogue(update=100, total_updates=100, pause_file=str(self.pause_file),
                                validate=None, check_stop=lambda: calls.append('stop'),
                                pause=lambda: calls.append('pause'))
        self.assertFalse(paused)
        self.assertEqual(calls, ['stop'])


class AnalyzerLineageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_rollback_supersedes_recomputed_rows(self):
        run = self.base / 'attempt'
        run.mkdir()
        write_jsonl(run / 'metrics.jsonl', [
            {'update': 1, 'loss': 1.0, 'signal_group': True, 'seconds': 10, 'generated_tokens': 100},
            {'update': 2, 'loss': 2.0, 'signal_group': True, 'seconds': 11, 'generated_tokens': 100},
            {'update': 3, 'loss': 1000.0, 'signal_group': True, 'seconds': 12, 'generated_tokens': 100},
            {'update': 3, 'loss': 3.0, 'signal_group': True, 'seconds': 13, 'generated_tokens': 100},
            {'update': 4, 'loss': 4.0, 'signal_group': True, 'seconds': 14, 'generated_tokens': None},
        ])
        summary = ana.training_summary([str(run)])
        self.assertEqual(summary['updates'], 4)
        self.assertEqual(summary['mean_loss'], 2.5)
        self.assertEqual(summary['superseded_rows'], 1)
        self.assertEqual(summary['superseded_seconds'], 12)
        self.assertIsNone(summary['generated_tokens'])
        self.assertEqual(summary['generated_tokens_missing_rows'], 1)

    def test_empty_run_is_explicit(self):
        empty = self.base / 'empty'
        empty.mkdir()
        summary = ana.training_summary([str(empty)])
        self.assertEqual(summary['status'], 'empty')

    def test_evaluation_missing_tokens_is_not_zero(self):
        eval_path = self.base / 'eval.json'
        eval_path.write_text(json.dumps({
            'metrics': {'scenarios': 1, 'success_rate': 1.0, 'mean_reward': 1.0, 'mean_steps': 2,
                        'schema_valid_rate': 1.0, 'execution_valid_rate': 1.0,
                        'by_difficulty': {'L0': {'scenarios': 1, 'success_rate': 1.0}}},
            'episodes': [{'task_id': 't', 'difficulty': 'L0', 'success': True,
                          'steps': 2, 'reward': 1.0}]}))
        row = ana.evaluation_summary(eval_path)
        self.assertIsNone(row['total_generated_tokens'])
        self.assertEqual(row['generated_tokens_missing_episodes'], 1)

    def test_out_refuses_overwrite_without_flag(self):
        eval_path = self.base / 'eval.json'
        eval_path.write_text(json.dumps({
            'metrics': {'scenarios': 1, 'success_rate': 1.0, 'mean_reward': 1.0, 'mean_steps': 2,
                        'schema_valid_rate': 1.0, 'execution_valid_rate': 1.0,
                        'by_difficulty': {'L0': {'scenarios': 1, 'success_rate': 1.0}}},
            'episodes': [{'task_id': 't', 'difficulty': 'L0', 'success': True,
                          'steps': 2, 'reward': 1.0, 'generated_tokens': 7}]}))
        out = self.base / 'result.json'
        command = [sys.executable, str(ROOT / 'scripts/analyze_experiment.py'),
                   '--eval', f'test={eval_path}', '--out', str(out)]
        first = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        second = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn('refusing to overwrite', second.stderr)
        third = subprocess.run(command + ['--overwrite'], capture_output=True, text=True)
        self.assertEqual(third.returncode, 0, third.stderr)


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'repo'
        (self.root / 'configs').mkdir(parents=True)
        (self.root / 'configs' / 'run.json').write_text('{"updates": 1}')
        (self.root / 'tracked.txt').write_text('one\n')
        subprocess.run(['git', 'init', '-q'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=t@e',
                        'add', '-A'], cwd=self.root, check=True)
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=t@e',
                        'commit', '-qm', 'init'], cwd=self.root, check=True)
        self.control = Path(self.tmp.name) / 'control'
        self.control.mkdir()
        (self.control / 'config_used.json').write_text('{"updates": 1}')

    def test_dirty_workspace_records_patch_and_hash(self):
        (self.root / 'tracked.txt').write_text('one\ntwo\n')
        (self.root / 'untracked.txt').write_text('x')
        identity = sup.write_supervisor_identity(self.control, self.root, 'configs/run.json')
        self.assertTrue(identity['git_available'])
        self.assertTrue(identity['git_dirty'])
        self.assertRegex(identity['git_head'], r'^[0-9a-f]{40}$')
        self.assertTrue((self.control / 'workspace_changes.patch').is_file())
        self.assertIn('two', (self.control / 'workspace_changes.patch').read_text())
        self.assertEqual(identity['workspace_patch_sha256'],
                         sup.sha256(self.control / 'workspace_changes.patch'))
        self.assertIn('untracked.txt', identity['untracked_files'])
        self.assertEqual(identity['supervisor_sha256'],
                         sup.sha256(Path(sup.__file__).resolve()))

    def test_clean_workspace_has_no_patch(self):
        identity = sup.write_supervisor_identity(self.control, self.root, 'configs/run.json')
        self.assertFalse(identity['git_dirty'])
        self.assertIsNone(identity['workspace_patch_sha256'])
        self.assertFalse((self.control / 'workspace_changes.patch').exists())


if __name__ == '__main__':
    unittest.main()
