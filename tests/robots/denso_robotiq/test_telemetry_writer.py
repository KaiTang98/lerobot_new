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


def record(i=1, observation_ns=None):
    raw = {'r_state_A': list(range(25)), 'r_state_B': list(range(-25, 0)),
           'r_action_A': list(range(24)), 'r_action_B': list(range(-24, 0)),
           'timestamp': 1794830000.125, 'unknown': {'nested': [True, None, 2**60+3]}}
    return {'schema_version': 1,
            'observation': {'observation_id': i,
                'read_end_ns': 2**60+i*33_333_333 if observation_ns is None else observation_ns,
                'transport': {'raw_packet': raw,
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

    def test_time_contract_describes_existing_boundaries(self):
        w = self.new(); w.finish()
        contract = read_complete(w.path)[0]['time_contract']
        self.assertEqual(contract['version'], 1)
        self.assertEqual(contract['clock'], 'Ubuntu time.monotonic_ns')
        self.assertIn('telemetry.observation.read_end_ns', contract['observation_time_ns'])
        self.assertIn('episode_time_origin', contract['episode_origin_ns'])
        self.assertIn('Nominal', contract['dataset_timestamp_s'])
        self.assertIn('not wire transmission', contract['send_start_ns/send_end_ns'])

    def test_observation_times_keep_integer_precision_and_real_intervals(self):
        w = self.new(); w.begin_episode(0)
        origin = 2**60+7
        offsets = [0, 33_333_333, 75_000_000, 75_000_001]
        for i, offset in enumerate(offsets):
            original = record(i+1, origin+offset)
            expected = deepcopy(original)
            self.frame(w, i, telemetry=original)
            self.assertEqual(original, expected)
        self.save(w, len(offsets)); w.finish()
        parsed = read_complete(w.path)
        origins = [r for r in parsed if r['event']=='episode_time_origin']
        frames = [r for r in parsed if r['event']=='frame']
        self.assertEqual(len(origins), 1)
        self.assertEqual(origins[0]['episode_origin_ns'], origin)
        self.assertEqual(origins[0]['observation_id'], 1)
        self.assertLess(parsed.index(origins[0]), parsed.index(frames[0]))
        for i, (row, offset) in enumerate(zip(frames, offsets)):
            self.assertIsInstance(row['observation_time_ns'], int)
            self.assertEqual(row['observation_time_ns'], origin+offset)
            self.assertEqual(row['observation_time_s'], offset/1e9)
            self.assertEqual(row['dataset_timestamp_s'], i/30)
            self.assertEqual(row['episode_attempt_id'], origins[0]['episode_attempt_id'])
        self.assertNotEqual(frames[-1]['observation_time_s'], frames[-1]['dataset_timestamp_s'])

    def test_writer_delay_never_changes_observation_time(self):
        w = self.new(); w.begin_episode(0)
        with patch.object(writer.time, 'monotonic_ns', return_value=2**61):
            self.frame(w, telemetry=record(1, 2**60))
        with patch.object(writer.time, 'monotonic_ns', return_value=2**61+10_000_000_000):
            self.frame(w, 1, telemetry=record(2, 2**60+40_000_000))
        self.save(w, 2); w.finish()
        frames = [r for r in read_complete(w.path) if r['event']=='frame']
        self.assertEqual([r['recorded_ns'] for r in frames], [2**61, 2**61+10_000_000_000])
        self.assertEqual([r['observation_time_s'] for r in frames], [0., .04])

    def test_discard_and_next_episode_each_start_at_first_recorded_observation(self):
        w = self.new(); w.phase('warmup', 'start'); w.phase('warmup', 'end')
        for attempt, (ep, origin) in enumerate([(0, 100), (0, 200), (1, 500)]):
            w.begin_episode(ep)
            self.frame(w, ep=ep, telemetry=record(10+attempt, origin))
            if attempt == 0:
                w.discard_episode()
            else:
                self.save(w, ep=ep)
        w.finish()
        parsed = read_complete(w.path)
        origins = [r for r in parsed if r['event']=='episode_time_origin']
        frames = [r for r in parsed if r['event']=='frame']
        self.assertEqual([r['episode_origin_ns'] for r in origins], [100, 200, 500])
        self.assertEqual([r['episode_index'] for r in origins], [0, 0, 1])
        self.assertEqual(len({r['episode_attempt_id'] for r in origins}), 3)
        self.assertEqual([r['observation_time_s'] for r in frames], [0., 0., 0.])
        self.assertEqual([r['frame_index'] for r in frames], [0, 0, 0])

    def test_resumed_run_has_its_own_episode_origin_and_preserves_old_log(self):
        first = self.new(); first.begin_episode(6)
        self.frame(first, ep=6, telemetry=record(1, 1000))
        self.save(first, ep=6); first.finish()
        old = first.path.read_bytes()
        resumed = self.new(); resumed.begin_episode(7)
        self.frame(resumed, ep=7, telemetry=record(1, 9000))
        self.save(resumed, ep=7); resumed.finish()
        parsed = read_complete(resumed.path)
        origin = next(r for r in parsed if r['event']=='episode_time_origin')
        frame = next(r for r in parsed if r['event']=='frame')
        self.assertEqual((origin['episode_index'], origin['episode_origin_ns']), (7, 9000))
        self.assertEqual(frame['observation_time_s'], 0.)
        self.assertEqual(first.path.read_bytes(), old)

    def test_empty_attempt_and_phase_events_do_not_claim_a_time_origin(self):
        w = self.new(); w.phase('warmup', 'start'); w.phase('warmup', 'end')
        w.begin_episode(0); w.discard_episode(); w.finish()
        self.assertFalse(any(r['event']=='episode_time_origin' for r in read_complete(w.path)))

    def test_missing_or_invalid_observation_time_is_only_a_recording_failure(self):
        for value in [None, True, -1, 1.5, '1000', float('nan'), 'missing']:
            with self.subTest(value=value):
                w = self.new(); w.begin_episode(0)
                telemetry = record()
                if value == 'missing':
                    del telemetry['observation']['read_end_ns']
                else:
                    telemetry['observation']['read_end_ns'] = value
                with self.assertLogs(level='ERROR'):
                    self.frame(w, telemetry=telemetry)
                self.assertFalse(w.enabled)
                with self.assertRaises(writer.TelemetryRecordingError): w.finish()
                self.assertFalse(w.path.with_name('completion.json').exists())
                self.assertFalse(any(r['event']=='episode_time_origin' for r in rows(w.path)))

    def test_backwards_time_latches_recording_failure_without_a_second_frame(self):
        w = self.new(); w.begin_episode(0)
        self.frame(w, telemetry=record(1, 1000))
        self.frame(w, 1, telemetry=record(2, 2000))
        with self.assertLogs(level='ERROR'):
            self.frame(w, 2, telemetry=record(3, 1500))
        self.assertIn('moved backwards', w.failure)
        with self.assertRaises(writer.TelemetryRecordingError): w.finish()
        self.assertEqual(sum(r['event']=='frame' for r in rows(w.path)), 2)

    def test_distinct_observations_may_share_clock_resolution(self):
        w = self.new(); w.begin_episode(0)
        for i in range(2): self.frame(w, i, telemetry=record(i+1, 1000))
        self.save(w, 2); w.finish()
        frames = [r for r in read_complete(w.path) if r['event']=='frame']
        self.assertEqual([r['observation_time_s'] for r in frames], [0., 0.])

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
        self.assertEqual(discarded['reason'], 'rerecord')

    def test_discard_stop_keeps_prior_saved_attempt_and_records_reason(self):
        w = self.new(); w.begin_episode(0); self.frame(w); self.save(w)
        w.begin_episode(1); self.frame(w, ep=1)
        w.discard_episode(reason='discard_and_stop'); w.finish()
        parsed = read_complete(w.path)
        saved = [r for r in parsed if r['event']=='episode_saved']
        discarded = [r for r in parsed if r['event']=='episode_discarded']
        self.assertEqual([r['episode_index'] for r in saved], [0])
        self.assertEqual(len(discarded), 1)
        self.assertEqual(discarded[0]['episode_index'], 1)
        self.assertEqual(discarded[0]['reason'], 'discard_and_stop')
        self.assertEqual(discarded[0]['frame_count'], 1)
        marker = json.loads(w.path.with_name('completion.json').read_text())
        self.assertEqual(marker['saved_episodes'], 1)
        self.assertEqual(marker['frame_records'], 2)

    def test_empty_discard_reason_has_zero_frames_and_no_time_origin(self):
        w = self.new(); w.begin_episode(0)
        w.discard_episode(reason='empty_episode'); w.finish()
        parsed = read_complete(w.path)
        discarded = next(r for r in parsed if r['event']=='episode_discarded')
        self.assertEqual(discarded['reason'], 'empty_episode')
        self.assertEqual(discarded['frame_count'], 0)
        self.assertFalse(any(r['event'] in ('frame','episode_time_origin','episode_saved') for r in parsed))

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
