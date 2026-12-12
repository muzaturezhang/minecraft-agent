"""Regression tests for supervisor reliability fixes (Codex review B1-B6)."""
from __future__ import annotations

import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from safetensors.torch import save_file

import train_supervisor as sup
from rl.checkpointing import (MANIFEST_NAME, admit_resume, build_manifest, config_sha256,
                              publish_checkpoint, sha256_file, verify_checkpoint,
                              verify_unchanged, write_manifest)
from rl.training import group_epilogue

import analyze_experiment as ana

FIXTURE_CFG = {}
FIXTURE_SOURCE = {'data/tasks.json': 'source-a', 'data/recipes.json': 'source-b'}
FIXTURE_DATA = 'data-version-a'
FIXTURE_RUN = 'run-fixture-0001'
FIXTURE_ACTOR = 'actor-sha-a'
FIXTURE_REFERENCE = 'reference-sha-a'
FIXTURE_SUPERVISOR = 'supervisor-sha-a'


def make_checkpoint(directory, name='checkpoint_1', update=1, cfg=None,
                    source=None, data=FIXTURE_DATA, run_id=FIXTURE_RUN,
                    actor=FIXTURE_ACTOR, reference=FIXTURE_REFERENCE,
                    supervisor=FIXTURE_SUPERVISOR, optimizer_steps=1,
                    drop=(), overrides=None, with_manifest=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({'lora_A.weight': torch.zeros(2, 2)}, str(directory / 'adapter_model.safetensors'))
    (directory / 'adapter_config.json').write_text(
        json.dumps({'r': 8, 'lora_alpha': 16, 'target_modules': ['q']}))
    rng = random.Random(0)
    state = {
        'optimizer': {'state': {0: {'step': torch.tensor(float(optimizer_steps)),
                                    'exp_avg': torch.zeros(2)}},
                      'param_groups': [{'lr': 1e-5, 'weight_decay': 0.0}]},
        'update': update, 'best_success': -1.0, 'config': cfg if cfg is not None else {},
        'python_rng': rng.getstate(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': [],
        'zero_signal': 0, 'no_success': 0, 'seen_scene_ids': [], 'adaptive_curriculum': None,
        'source_sha256': source if source is not None else dict(FIXTURE_SOURCE),
        'scheduler': None, 'run_id': run_id, 'optimizer_steps': optimizer_steps,
        'actor_sha256': actor, 'reference_sha256': reference, 'data_sha256': data,
        'supervisor_sha256': supervisor,
    }
    state.update(overrides or {})
    for key in drop:
        state.pop(key, None)
    torch.save(state, directory / 'training_state.pt')
    if with_manifest:
        write_manifest(directory, build_manifest(
            directory, name, state['update'], state['config'], state['source_sha256'],
            run_id=state['run_id'], actor_sha256=state['actor_sha256'],
            reference_sha256=state['reference_sha256'], data_sha256=state['data_sha256'],
            supervisor_sha256=state['supervisor_sha256'],
            optimizer_steps=state['optimizer_steps']))
    return directory


def resign_checkpoint(checkpoint, *, transform=None, cfg=None):
    """Rewrite state and manifest together: a self-consistent but wrong checkpoint."""
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=True)
    if transform is not None:
        transform(state)
    if cfg is not None:
        state['config'] = cfg
    torch.save(state, checkpoint / 'training_state.pt')
    write_manifest(checkpoint, build_manifest(
        checkpoint, checkpoint.name, state['update'], state['config'], state['source_sha256'],
        run_id=state['run_id'], actor_sha256=state['actor_sha256'],
        reference_sha256=state['reference_sha256'], data_sha256=state['data_sha256'],
        supervisor_sha256=state['supervisor_sha256'],
        optimizer_steps=state['optimizer_steps']))
    return checkpoint


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def make_run_dir(base, target=3, cfg=None, complete=True, resume_update=None,
                 rows_updates=None, run_id=FIXTURE_RUN):
    run = Path(base) / 'run'
    run.mkdir(parents=True)
    start = resume_update + 1 if isinstance(resume_update, int) else 1
    if rows_updates is None:
        rows_updates = list(range(start, target + 1))
    fixture = make_checkpoint(run / f'checkpoint_{target}', name=f'checkpoint_{target}',
                              update=target, cfg=cfg, run_id=run_id,
                              optimizer_steps=target)
    write_jsonl(run / 'metrics.jsonl',
                [{'update': u, 'signal_group': True, 'loss': 0.1, 'seconds': 1.0}
                 for u in rows_updates])
    write_jsonl(run / 'rollouts.jsonl', [{'update': u} for u in rows_updates])
    (run / 'config.json').write_text(json.dumps(cfg or {}))
    (run / 'run_context.json').write_text(json.dumps(
        {'sha256': dict(FIXTURE_SOURCE), 'resume_from': None}))
    if complete:
        info = verify_checkpoint(fixture, cfg=cfg, expected_run_id=run_id)
        assert info['valid'], info['errors']
        (run / 'run_complete.json').write_text(json.dumps({
            'schema_version': 1,
            'completed_at': '2026-12-12T00:00:00+00:00',
            'run_id': run_id,
            'updates': target,
            'total_groups': target,
            'completed_groups': list(range(1, target + 1)),
            'resume_from': 'checkpoint-fixture' if resume_update is not None else None,
            'resume_start_group': start,
            'remaining_groups': target - start + 1,
            'first_update': start,
            'last_update': target,
            'metrics_rows': len(rows_updates),
            'rollouts_rows': len(rows_updates),
            'optimizer_steps': target,
            'config_sha256': config_sha256(cfg or {}),
            'source_sha256': dict(FIXTURE_SOURCE),
            'data_hash': FIXTURE_DATA,
            'actor_hash': FIXTURE_ACTOR,
            'reference_hash': FIXTURE_REFERENCE,
            'supervisor_hash': FIXTURE_SUPERVISOR,
            'final_checkpoint': f'checkpoint_{target}',
            'final_checkpoint_sha256': info['manifest_sha256'],
            'final_adapter_sha256': info['adapter_sha256'],
        }))
    return run


def strict_completion(run, target, *, resume_update=None, coverage=None, updates_seen=None):
    if coverage is None:
        coverage = set(range(1, target + 1))
    if updates_seen is None:
        updates_seen = set(range(resume_update + 1, target + 1)) if resume_update else set(range(1, target + 1))
    return sup.validate_completion(
        run, target, FIXTURE_CFG, updates_seen, coverage=coverage,
        resume_update=resume_update, run_id=FIXTURE_RUN,
        supervisor_sha256=FIXTURE_SUPERVISOR,
        expected_source_sha256=dict(FIXTURE_SOURCE),
        expected_config_sha256=config_sha256(FIXTURE_CFG),
        expected_data_sha256=FIXTURE_DATA,
        expected_actor_sha256=FIXTURE_ACTOR,
        expected_reference_sha256=FIXTURE_REFERENCE,
        expected_supervisor_sha256=FIXTURE_SUPERVISOR)


def make_fake_supervisor(base, target=3):
    fake = object.__new__(sup.Supervisor)
    fake.control = Path(base) / 'control'
    fake.control.mkdir(parents=True)
    (fake.control / 'config_used.json').write_text(json.dumps(FIXTURE_CFG))
    fake.root = ROOT
    fake.cfg = FIXTURE_CFG
    fake.target_updates = target
    fake.args = SimpleNamespace(score_batch=1, grad_batch=1)
    fake.identity = {'supervisor_sha256': FIXTURE_SUPERVISOR}
    fake.expected_context_error = None
    fake.expected_source_sha256 = dict(FIXTURE_SOURCE)
    fake.expected_config_sha256 = config_sha256(FIXTURE_CFG)
    fake.expected_data_sha256 = FIXTURE_DATA
    fake.expected_actor_sha256 = FIXTURE_ACTOR
    fake.expected_reference_sha256 = FIXTURE_REFERENCE
    fake.run_id = FIXTURE_RUN
    fake.attempt = 0
    fake.attempts = []
    fake.historical_prefix = 0
    fake.state = 'READY'
    fake.recovery_rejected = False
    fake.final_status = None
    fake.events = io.StringIO()
    fake.log = lambda message: None
    return fake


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
            write_manifest(directory, build_manifest(
                directory, 'checkpoint_5', 5, {}, {'source': 'a'}, run_id='run-publish',
                data_sha256='data', optimizer_steps=0))

        publish_checkpoint(run, 'checkpoint_5', writer)
        self.assertTrue((run / 'checkpoint_5').is_dir())
        self.assertEqual([p.name for p in run.iterdir()], ['checkpoint_5'])

    def test_publish_without_manifest_is_rejected(self):
        run = self.base / 'run'
        run.mkdir()

        def writer(directory):
            save_file({'w': torch.zeros(1)}, str(directory / 'adapter_model.safetensors'))
            (directory / 'adapter_config.json').write_text(json.dumps({'r': 4}))
            torch.save({'update': 5}, directory / 'training_state.pt')

        with self.assertRaises(ValueError):
            publish_checkpoint(run, 'checkpoint_5', writer)
        self.assertFalse((run / 'checkpoint_5').exists())
        self.assertEqual([p.name for p in run.iterdir()], [])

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

    def test_legitimate_zero_step_optimizer_state_is_accepted(self):
        checkpoint = make_checkpoint(
            self.base / 'checkpoint_1', optimizer_steps=0,
            overrides={'optimizer': {'state': {},
                                     'param_groups': [{'lr': 1e-5, 'weight_decay': 0.0}]}})
        info = verify_checkpoint(checkpoint)
        self.assertTrue(info['valid'], info['errors'])
        self.assertEqual(info['optimizer_steps'], 0)
        self.assertEqual(info['optimizer_state_tensors'], 0)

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


class RecoveryAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.snapshots = self.base / 'snapshots'

    def admit(self, checkpoint, **overrides):
        expected = {
            'expected_run_id': FIXTURE_RUN,
            'expected_config_sha256': config_sha256(FIXTURE_CFG),
            'expected_source_sha256': dict(FIXTURE_SOURCE),
            'expected_data_sha256': FIXTURE_DATA,
            'expected_actor_sha256': FIXTURE_ACTOR,
            'expected_reference_sha256': FIXTURE_REFERENCE,
            'expected_supervisor_sha256': FIXTURE_SUPERVISOR,
        }
        expected.update(overrides)
        return admit_resume(checkpoint, cfg=FIXTURE_CFG, create_snapshot=True,
                            snapshot_parent=self.snapshots, **expected)

    def assert_rejected(self, checkpoint, needle=None, **overrides):
        admission = self.admit(checkpoint, **overrides)
        self.assertFalse(admission.ok)
        self.assertTrue(admission.errors)
        if needle:
            self.assertTrue(any(needle in error for error in admission.errors),
                            admission.errors)
        return admission

    def test_a1_replaced_adapter_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        with (checkpoint / 'adapter_model.safetensors').open('ab') as handle:
            handle.write(b'x')
        self.assert_rejected(checkpoint, 'adapter_model')

    def test_a2_missing_adapter_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        (checkpoint / 'adapter_model.safetensors').unlink()
        self.assert_rejected(checkpoint, 'adapter_model')

    def test_a3_corrupt_optimizer_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        resign_checkpoint(checkpoint, transform=lambda state: state.update(
            {'optimizer': {'state': {}, 'param_groups': [{'lr': 1e-5}]}}))
        self.assert_rejected(checkpoint, 'optimizer state missing')

    def test_a4_missing_scheduler_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2',
                                     update=2, drop=('scheduler',))
        self.assert_rejected(checkpoint, 'scheduler')

    def test_a5_missing_rng_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2',
                                     update=2, drop=('python_rng',))
        self.assert_rejected(checkpoint, 'RNG')

    def test_a6_config_hash_mismatch_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        resign_checkpoint(checkpoint, cfg={'unexpected': True})
        self.assert_rejected(checkpoint, 'config')

    def test_a7_data_hash_mismatch_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        resign_checkpoint(checkpoint, transform=lambda state: state.update(
            {'data_sha256': 'other-data'}))
        self.assert_rejected(checkpoint, 'data version')

    def test_a8_supervisor_hash_mismatch_rejected(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        resign_checkpoint(checkpoint, transform=lambda state: state.update(
            {'supervisor_sha256': 'other-supervisor'}))
        self.assert_rejected(checkpoint, 'supervisor hash differs')

    def test_a9_verified_snapshot_is_immutable(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_2', name='checkpoint_2', update=2)
        admission = self.admit(checkpoint)
        self.assertTrue(admission.ok, admission.errors)
        self.assertTrue(Path(admission.snapshot_dir).is_dir())
        with (checkpoint / 'adapter_model.safetensors').open('ab') as handle:
            handle.write(b'changed-after-verification')
        common = {
            'cfg': FIXTURE_CFG, 'expected_name': 'checkpoint_2', 'expected_update': 2,
            'expected_run_id': FIXTURE_RUN,
            'expected_config_sha256': config_sha256(FIXTURE_CFG),
            'expected_source_sha256': dict(FIXTURE_SOURCE),
            'expected_data_sha256': FIXTURE_DATA,
            'expected_actor_sha256': FIXTURE_ACTOR,
            'expected_reference_sha256': FIXTURE_REFERENCE,
            'expected_supervisor_sha256': FIXTURE_SUPERVISOR,
        }
        source_info = verify_unchanged(checkpoint, admission.info, **common)
        self.assertFalse(source_info['valid'])
        snapshot_info = verify_unchanged(admission.snapshot_dir, admission.info, **common)
        self.assertTrue(snapshot_info['valid'], snapshot_info['errors'])
        self.assertEqual(snapshot_info['adapter_sha256'], admission.info['adapter_sha256'])
        self.assertEqual(
            sha256_file(Path(admission.snapshot_dir) / 'adapter_model.safetensors'),
            admission.info['adapter_sha256'])

    def test_a10_manual_resume_corrupt_checkpoint_never_spawns(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', name='checkpoint_1', update=1)
        with (checkpoint / 'adapter_model.safetensors').open('ab') as handle:
            handle.write(b'x')
        fake = make_fake_supervisor(self.base)
        with mock.patch.object(sup.subprocess, 'Popen',
                               side_effect=AssertionError('Popen must not run')) as popen:
            started = sup.Supervisor.spawn_child(
                fake, str(checkpoint), authorization='cli')
        self.assertFalse(started)
        self.assertEqual(popen.call_count, 0)
        self.assertTrue(fake.recovery_rejected)
        self.assertEqual(fake.state, 'FAILED')
        self.assertEqual(sup.supervisor_exit_code(fake.state, fake.recovery_rejected), 4)
        self.assertTrue(fake.final_status['recovery_rejected']['errors'])

    def test_valid_manual_resume_verifies_before_spawn_and_uses_snapshot(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', name='checkpoint_1', update=1)
        fake = make_fake_supervisor(self.base)
        process = SimpleNamespace(pid=12345, poll=lambda: None)
        with mock.patch.object(sup.subprocess, 'Popen', return_value=process) as popen:
            started = sup.Supervisor.spawn_child(
                fake, str(checkpoint), authorization='cli')
        self.assertTrue(started)
        self.assertEqual(popen.call_count, 1)
        cmd = popen.call_args.args[0]
        env = popen.call_args.kwargs['env']
        resume_arg = cmd[cmd.index('--resume') + 1]
        self.assertIn('snapshot-checkpoint_1', resume_arg)
        self.assertNotEqual(Path(resume_arg).resolve(), checkpoint.resolve())
        self.assertEqual(env['MC_RUN_ID'], FIXTURE_RUN)
        self.assertEqual(env['MC_SUPERVISOR_SHA256'], FIXTURE_SUPERVISOR)
        self.assertEqual(fake.state, 'RUNNING')
        self.assertEqual(fake.attempts[0]['start_group'], 2)
        self.assertEqual(fake.historical_prefix, 1)


class TerminalStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def assert_terminal_rejected(self, run, target, needle=None, **kwargs):
        ok, _, errors = strict_completion(run, target, **kwargs)
        self.assertFalse(ok)
        if needle:
            self.assertTrue(any(needle in error for error in errors), errors)
        return errors

    def test_b11_resume_from_group_two_completes_plan(self):
        run = make_run_dir(self.base, target=4, resume_update=2)
        ok, details, errors = strict_completion(
            run, 4, resume_update=2, coverage={1, 2, 3, 4},
            updates_seen={3, 4})
        self.assertTrue(ok, errors)
        self.assertEqual(details['verified_coverage'], [1, 2, 3, 4])

    def test_b12_resume_from_group_three_completes_remaining(self):
        run = make_run_dir(self.base / 'second', target=4, resume_update=3)
        ok, _, errors = strict_completion(
            run, 4, resume_update=3, coverage={1, 2, 3, 4}, updates_seen={4})
        self.assertTrue(ok, errors)

    def exit_fake(self, run, target, *, resume_update=None, observed=None):
        fake = make_fake_supervisor(self.base / 'fake', target=target)
        fake.args.auto_resume_attempts = 0
        fake.run_dir = run
        fake.state = 'RUNNING'
        fake.attempt = 1
        fake.attempts = [{'attempt': 1, 'resume_update': resume_update,
                          'observed': set(observed or ())}]
        fake.historical_prefix = resume_update or 0
        fake.updates_seen = set(observed or range((resume_update or 0) + 1, target + 1))
        fake.child = SimpleNamespace(poll=lambda: 0)
        self.assertTrue(fake.check_exit())
        return fake

    def test_b11b_check_exit_marks_resumed_plan_completed(self):
        run = make_run_dir(self.base, target=4, resume_update=2)
        fake = self.exit_fake(run, 4, resume_update=2, observed={3, 4})
        self.assertEqual(fake.state, 'COMPLETED')
        self.assertEqual(fake.final_status['completion']['verified_coverage'], [1, 2, 3, 4])
        self.assertEqual(sup.supervisor_exit_code(fake.state, fake.recovery_rejected), 0)

    def test_b17b_check_exit_forged_manifest_is_incomplete(self):
        run = make_run_dir(self.base, target=3)
        (run / 'run_complete.json').write_text('[]')
        fake = self.exit_fake(run, 3)
        self.assertEqual(fake.state, 'INCOMPLETE')
        self.assertIn('completion_errors', fake.final_status)
        self.assertEqual(sup.supervisor_exit_code(fake.state, fake.recovery_rejected), 3)

    def test_b13_current_process_only_coverage_is_not_completion(self):
        run = make_run_dir(self.base, target=4, resume_update=2)
        self.assert_terminal_rejected(
            run, 4, 'verified coverage', resume_update=2, coverage={3, 4},
            updates_seen={3, 4})

    def test_b14_intermediate_group_missing_rejected(self):
        run = make_run_dir(self.base, target=4, resume_update=2, rows_updates=[4])
        self.assert_terminal_rejected(
            run, 4, 'metrics updates', resume_update=2, coverage={1, 2, 3, 4},
            updates_seen={4})

    def test_b15_final_checkpoint_missing_rejected(self):
        run = make_run_dir(self.base, target=3)
        shutil.rmtree(run / 'checkpoint_3')
        self.assert_terminal_rejected(run, 3, 'final checkpoint')

    def test_b16_final_checkpoint_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        with (run / 'checkpoint_3' / 'adapter_model.safetensors').open('ab') as handle:
            handle.write(b'x')
        self.assert_terminal_rejected(run, 3, 'adapter_model')

    def test_b17_run_complete_array_rejected(self):
        run = make_run_dir(self.base, target=3)
        (run / 'run_complete.json').write_text('[]')
        self.assert_terminal_rejected(run, 3, 'root must be a JSON object')

    def test_b18_run_complete_null_rejected(self):
        run = make_run_dir(self.base, target=3)
        (run / 'run_complete.json').write_text('null')
        self.assert_terminal_rejected(run, 3, 'root must be a JSON object')

    def test_b19_run_complete_missing_field_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data.pop('final_checkpoint_sha256')
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'missing final_checkpoint_sha256')

    def test_b20_run_id_mismatch_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['run_id'] = 'forged-run'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'run_id')

    def test_b21_total_groups_mismatch_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['total_groups'] = 4
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'total_groups')

    def test_b22_completed_groups_incomplete_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['completed_groups'] = [1, 2]
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'completed_groups')

    def test_b23_actor_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['actor_hash'] = 'forged-actor'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'actor hash')

    def test_b24_reference_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['reference_hash'] = 'forged-reference'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'reference hash')

    def test_b25_config_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['config_sha256'] = 'forged-config'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'config hash')

    def test_b26_data_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['data_hash'] = 'forged-data'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'data hash')

    def test_b27_supervisor_hash_wrong_rejected(self):
        run = make_run_dir(self.base, target=3)
        data = json.loads((run / 'run_complete.json').read_text())
        data['supervisor_hash'] = 'forged-supervisor'
        (run / 'run_complete.json').write_text(json.dumps(data))
        self.assert_terminal_rejected(run, 3, 'supervisor hash')

    def test_corrupt_terminal_manifest_is_never_completed(self):
        run = make_run_dir(self.base, target=3)
        (run / 'run_complete.json').write_text('[]')
        ok, _, _ = strict_completion(run, 3)
        self.assertFalse(ok)
        self.assertEqual(sup.classify_exit(code=0, pause_ok=False, complete_ok=ok,
                                           failure_present=False, attempts_left=True,
                                           resume_available=True), 'INCOMPLETE')


class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_recovery_verification_failure_never_enters_recovery_ready(self):
        checkpoint = make_checkpoint(self.base / 'checkpoint_1', name='checkpoint_1', update=1)
        (checkpoint / 'training_state.pt').unlink()
        fake = make_fake_supervisor(self.base)
        with mock.patch.object(sup.subprocess, 'Popen',
                               side_effect=AssertionError('must not spawn')):
            self.assertFalse(sup.Supervisor.spawn_child(
                fake, str(checkpoint), authorization='cli'))
        events = [json.loads(line) for line in fake.events.getvalue().splitlines()]
        states = [event['to_state'] for event in events if event['event'] == 'state_transition']
        self.assertIn('CHECKPOINT_VERIFYING', states)
        self.assertNotIn('RECOVERY_READY', states)
        self.assertEqual(states[-1], 'FAILED')

    def test_unauthorized_paused_cannot_enter_running(self):
        fake = make_fake_supervisor(self.base)
        fake.state = 'PAUSED'
        with self.assertRaises(sup.StateTransitionError):
            fake.set_state('RUNNING', 'automatic resume')
        fake.set_state('RUNNING', 'user authorized resume', manual_authorization=True)
        self.assertEqual(fake.state, 'RUNNING')

    def test_every_transition_is_audited(self):
        fake = make_fake_supervisor(self.base)
        fake.set_state('CHECKPOINT_VERIFYING', 'manual resume request')
        event = json.loads(fake.events.getvalue().splitlines()[-1])
        self.assertEqual(event['event'], 'state_transition')
        self.assertEqual(event['from_state'], 'READY')
        self.assertEqual(event['to_state'], 'CHECKPOINT_VERIFYING')
        self.assertEqual(event['reason'], 'manual resume request')

    def test_rejected_supervisor_exit_code_is_explicit(self):
        self.assertEqual(sup.supervisor_exit_code('FAILED', recovery_rejected=True), 4)
        self.assertEqual(sup.supervisor_exit_code('COMPLETED'), 0)
        self.assertEqual(sup.supervisor_exit_code('PAUSED'), 2)
        self.assertEqual(sup.supervisor_exit_code('INCOMPLETE'), 3)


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

    def test_zero_row_resume_rolls_back_unverified_tail(self):
        parent = self.base / 'parent'
        parent.mkdir()
        checkpoint = make_checkpoint(parent / 'checkpoint_3', name='checkpoint_3', update=3)
        (parent / 'run_context.json').write_text(json.dumps({'resume_from': None}))
        write_jsonl(parent / 'metrics.jsonl', [
            {'update': u, 'loss': float(u), 'signal_group': True,
             'seconds': u, 'generated_tokens': 10} for u in range(1, 5)])
        child = self.base / 'child'
        child.mkdir()
        (child / 'run_context.json').write_text(json.dumps({'resume_from': str(checkpoint)}))
        summary = ana.training_summary([str(parent), str(child)])
        self.assertEqual(summary['updates'], 3)
        self.assertEqual(summary['last_update'], 3)
        self.assertEqual(summary['superseded_rows'], 1)
        self.assertEqual(summary['superseded_seconds'], 4)
        self.assertEqual(summary['attempts'][1]['resume_update'], 3)
        self.assertEqual(summary['attempts'][1]['rolled_back_rows'], 1)
        self.assertEqual(summary['attempts'][1]['status'], 'empty')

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

    def test_untracked_only_dirty_survives_showuntracked_config(self):
        subprocess.run(['git', 'config', 'status.showUntrackedFiles', 'no'],
                       cwd=self.root, check=True)
        (self.root / 'untracked-only.txt').write_text('x')
        identity = sup.write_supervisor_identity(self.control, self.root, 'configs/run.json')
        self.assertTrue(identity['git_dirty'])
        self.assertEqual(identity['git_status_show_untracked_config'], 'no')
        self.assertIn('untracked-only.txt', identity['untracked_files'])
        self.assertIn('untracked-only.txt', identity['git_status_porcelain'])


if __name__ == '__main__':
    unittest.main()
