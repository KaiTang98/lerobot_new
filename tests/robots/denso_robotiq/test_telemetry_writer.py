"""Offline sidecar tests: temporary files only, no robot/framework imports."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[3]/'src/lerobot/robots/denso_robotiq/telemetry_writer.py'
spec = importlib.util.spec_from_file_location('_offline_telemetry_writer', SOURCE)
writer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writer)


def record(i=1):
    raw = {'r_state_A': list(range(25)), 'r_state_B': list(range(-25, 0)),
           'r_action_A': list(range(24)), 'r_action_B': list(range(-24, 0)),
           'timestamp': 1794830000.125, 'unknown': {'nested': [True, None, 2**60+3]}}
    return {'schema_version': 1,
            'observation': {'observation_id': i, 'transport': {'raw_packet': raw,
                'received_ns': 2**60+i, 'sequence': 1, 'age_s': .01,
                'telemetry': {'telemetry_valid': False, 'telemetry_error': 'optional absent'}}},
            'action': {'observation_id': i, 'sequence': i, 'action': {'x': 1},
                       'packet': {'sm_A': {'action': [1, 2, 3, 0, 0, 0]}},
                       'tcp_sent': True, 'controller_adoption_known': False}}


def buffer(size=1, ep=0):
    return {'episode_index': ep, 'size': size, 'frame_index': list(range(size)),
            'timestamp': [i/30 for i in range(size)]}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def read_complete(path):
    manifest = json.loads(path.with_name('completion.json').read_text(encoding='utf-8'))
    data = path.read_bytes()
    if (not manifest['telemetry_complete'] or manifest['log_sha256'] != hashlib.sha256(data).hexdigest()
            or manifest['log_bytes'] != len(data) or not data.endswith(b'\n')):
        raise ValueError('Incomplete/corrupt telemetry')
    parsed = rows(path)
    if parsed[-1]['event'] != 'run_end' or parsed[-1]['status'] != 'complete':
        raise ValueError('No successful run end')
    if sum(r['event']=='frame' for r in parsed) != manifest['frame_records']:
        raise ValueError('Frame count mismatch')
    return parsed


class BrokenFile:
    def __init__(self, stream, operation, short=False):
        self.stream, self.operation, self.short = stream, operation, short
        self.write_calls = 0

    def write(self, data):
        self.write_calls += 1
        if self.operation == 'write':
            if self.short:
                return self.stream.write(data)-1
            raise OSError('injected disk write error')
        return self.stream.write(data)

    def flush(self):
        if self.operation == 'flush':
            raise OSError('injected disk flush error')
        return self.stream.flush()

    def close(self):
        self.stream.close()
        if self.operation == 'close':
            raise OSError('injected disk close error')


class TelemetryWriterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='telemetry-writer-test-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.writers = []
        self.addCleanup(self.close_all)
        for name in ('socket', 'create_connection'):
            p = patch.object(socket, name, side_effect=AssertionError('No real network'))
            p.start(); self.addCleanup(p.stop)

    def close_all(self):
        for w in self.writers:
            if not w.closed:
                w.finish(error=RuntimeError('test teardown'))

    def new(self):
        w = writer.TelemetryWriter(self.root, 'offline/test', 30)
        self.writers.append(w)
        return w

    def frame(self, w, i=0, ep=0, telemetry=None):
        w.frame_added(buffer(i+1, ep), record(i+1) if telemetry is None else telemetry,
                      {'action': [10., 20., 30., 1.]}, {'x': 5.})

    def save(self, w, count=1, ep=0):
        w.check_episode_buffer(buffer(count, ep)); w.episode_saved()

    def test_round_trip_full_packet_precision_and_distinct_actions(self):
        w = self.new(); w.begin_episode(0)
        original = record()
        self.frame(w, telemetry=original); self.save(w); w.finish()
        parsed = read_complete(w.path)
        frame = next(r for r in parsed if r['event']=='frame')
        self.assertEqual(frame['telemetry'], original)
        self.assertEqual(frame['telemetry']['observation']['transport']['received_ns'], 2**60+1)
        self.assertEqual(frame['dataset_action'], {'action': [10.,20.,30.,1.]})
        self.assertEqual(frame['sent_action'], {'x': 5.})
        self.assertEqual(frame['frame_index'], 0)
        self.assertEqual(frame['dataset_timestamp_s'], 0.)
        self.assertEqual(original, record())

    def test_repeated_receive_sequence_is_valid_with_new_observation_ids(self):
        w = self.new(); w.begin_episode(0)
        for i in range(3): self.frame(w, i)
        self.save(w, 3); w.finish()
        self.assertEqual(len([r for r in read_complete(w.path) if r['event']=='frame']), 3)

    def test_rerecord_keeps_discarded_attempt_separate(self):
        w = self.new(); w.begin_episode(0); self.frame(w); w.discard_episode()
        w.begin_episode(0); self.frame(w); self.save(w); w.finish()
        parsed = read_complete(w.path)
        attempts = [r['episode_attempt_id'] for r in parsed if r['event']=='episode_start']
        self.assertEqual(len(set(attempts)), 2)
        saved = next(r for r in parsed if r['event']=='episode_saved')
        discarded = next(r for r in parsed if r['event']=='episode_discarded')
        self.assertNotEqual(saved['episode_attempt_id'], discarded['episode_attempt_id'])
        self.assertEqual(saved['episode_index'], discarded['episode_index'])

    def test_multiple_episodes_and_phase_events_have_no_phantom_frames(self):
        w = self.new(); w.phase('warmup', 'start'); w.phase('warmup', 'end')
        for ep in [7,8]:
            w.begin_episode(ep); self.frame(w, ep=ep); self.save(w, ep=ep)
        w.finish()
        parsed = read_complete(w.path)
        self.assertEqual([r['episode_index'] for r in parsed if r['event']=='episode_saved'], [7,8])
        self.assertTrue(all('frame_index' not in r for r in parsed if r['event'].startswith('phase_')))

    def test_new_session_never_overwrites_previous_log(self):
        a = self.new(); a.finish(); old = a.path.read_bytes()
        b = self.new(); b.finish()
        self.assertNotEqual(a.path, b.path)
        self.assertEqual(a.path.read_bytes(), old)

    def test_startup_path_failure_raises_and_preserves_existing_file(self):
        obstruction = self.root/'telemetry'; obstruction.write_text('keep me')
        with self.assertRaises(OSError): self.new()
        self.assertEqual(obstruction.read_text(), 'keep me')

    def test_mismatched_pair_or_frame_rejected_only_as_recording_failure(self):
        for kind in ['pair', 'duplicate', 'frame_index', 'episode', 'missing']:
            with self.subTest(kind=kind):
                w = self.new(); w.begin_episode(0); self.frame(w)
                t = record(2); b = buffer(2)
                if kind=='pair': t['action']['observation_id'] = 999
                if kind=='duplicate': t = record(1)
                if kind=='frame_index': b['frame_index'][-1] = 42
                if kind=='episode': b['episode_index'] = 5
                if kind=='missing': t['action'] = None
                w.frame_added(b, t, {}, {})
                self.assertFalse(w.enabled)
                with self.assertRaises(writer.TelemetryRecordingError): w.finish()
                self.assertFalse(w.path.with_name('completion.json').exists())

    def test_write_failure_latches_and_does_not_retry_or_raise_midrun(self):
        w = self.new(); w.begin_episode(0)
        bad = BrokenFile(w._file, 'write'); w._file = bad
        with self.assertLogs(level='ERROR') as logs:
            self.frame(w)
            self.frame(w, 1)
            w.phase('reset', 'start')
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(bad.write_calls, 1)
        with self.assertRaises(writer.TelemetryRecordingError): w.finish()
        self.assertFalse(w.path.with_name('completion.json').exists())

    def test_short_write_detected(self):
        w = self.new(); w.begin_episode(0)
        w._file = BrokenFile(w._file, 'write', short=True)
        self.frame(w)
        self.assertIn('Short telemetry write', w.failure)
        with self.assertRaises(writer.TelemetryRecordingError): w.finish()

    def test_flush_failure_and_close_failure_never_produce_completion(self):
        for op in ['flush','close']:
            with self.subTest(op=op):
                w = self.new(); w.begin_episode(0); self.frame(w)
                w._file = BrokenFile(w._file, op)
                self.save(w)
                with self.assertRaises(writer.TelemetryRecordingError): w.finish()
                self.assertFalse(w.path.with_name('completion.json').exists())

    def test_completion_marker_failure_reported(self):
        w = self.new(); w.finish(error=RuntimeError('aborted'))
        self.assertFalse(w.path.with_name('completion.json').exists())
        w = self.new()
        with patch.object(writer.os, 'replace', side_effect=OSError('rename failed')):
            with self.assertRaises(writer.TelemetryRecordingError): w.finish()
        self.assertFalse(w.path.with_name('completion.json').exists())

    def test_serialization_failure_not_silently_stringified_or_zeroed(self):
        for value in [float('nan'), object()]:
            w = self.new(); w.begin_episode(0)
            t = record(); t['extra'] = value
            self.frame(w, telemetry=t)
            self.assertFalse(w.enabled)
            with self.assertRaises(writer.TelemetryRecordingError): w.finish()

    def test_original_exception_not_replaced_by_log_failure(self):
        w = self.new(); w.begin_episode(0)
        w._file = BrokenFile(w._file, 'close')
        original = RuntimeError('original control failure')
        try:
            try: raise original
            finally: w.finish(error=original)
        except RuntimeError as got:
            self.assertIs(got, original)
        self.assertFalse(w.path.with_name('completion.json').exists())

    def test_unresolved_or_wrong_size_episode_cannot_be_complete(self):
        for wrong_size in [False, True]:
            w = self.new(); w.begin_episode(0); self.frame(w)
            if wrong_size: w.check_episode_buffer(buffer(2))
            with self.assertRaises(writer.TelemetryRecordingError): w.finish()
            self.assertFalse(w.path.with_name('completion.json').exists())

    def test_truncated_or_appended_log_detected_by_independent_reader(self):
        for corrupt in [lambda b:b[:-4], lambda b:b+b'{"incomplete":']:
            w = self.new(); w.finish()
            w.path.write_bytes(corrupt(w.path.read_bytes()))
            with self.assertRaises(ValueError): read_complete(w.path)

    def test_add_frame_is_not_episode_saved(self):
        w = self.new(); w.begin_episode(0); self.frame(w)
        w.finish(error=ValueError('dataset.save_episode failed'))
        parsed = rows(w.path)
        self.assertEqual(sum(r['event']=='frame' for r in parsed), 1)
        self.assertFalse(any(r['event']=='episode_saved' for r in parsed))
        self.assertEqual(parsed[-1]['event'], 'run_aborted')


if __name__ == '__main__':
    unittest.main(verbosity=2)
