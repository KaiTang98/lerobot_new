"""Filesystem-only tests for per-attempt clock mapping; no device imports."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_alignment as alignment
import clock_model as cm
import clock_protocol as cp

SID = 'a' * 32
RUN = 'batch-test'
U0, W0 = 500_000_000_000, 900_000_000_000


def make_calibration(begin, index, sid=SID, sufficient=True):
    start = begin - 5_000_000_000
    samples = [cm.Exchange(sid, i, start + i * 20_000_000,
                          W0 + start - U0 + index * 1000 + i * 20_000_000 + 50_000,
                          W0 + start - U0 + index * 1000 + i * 20_000_000 + 60_000,
                          start + i * 20_000_000 + 160_000,
                          start + i * 20_000_000 + 161_000)
               for i in range(250 if sufficient else 10)]
    return cm.fit(samples, begin, sid)


class BatchAlignmentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='clock_batch_alignment_')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'clock_calibration'
        self.out.mkdir()
        self.dataset = self.root / 'dataset'
        self.path = self.dataset / 'telemetry' / RUN / 'telemetry.jsonl'
        self.path.parent.mkdir(parents=True)

    def rewrite(self, path, value, lines=False):
        # Test fixture mutation only. Production output helpers remain exclusive.
        if lines:
            path.write_bytes(b''.join(cp.encode_json(v) + b'\n' for v in value))
        else:
            path.write_bytes(cp.encode_json(value))

    def fixture(self, count=3, *, rerecord=False, insufficient=None, expired=None,
                incomplete=False, failed_loop=None):
        rows = [dict(event='run_start', run_id=RUN)]
        self.events, self.models, self.aids, self.calls = [], [], [], []
        for i in range(count):
            aid, call = '%032x' % (i + 1), '%032x' % (i + 101)
            self.aids.append(aid)
            self.calls.append(call)
            episode = max(0, i - 1) if rerecord else i
            begin = U0 + 5_000_000_000 + i * 80_000_000_000
            self.events.append(dict(event='record_begin', call_id=call, local_ns=begin,
                telemetry_run_id=RUN, telemetry_path=str(self.path), episode_index=episode))
            rows.append(dict(event='episode_start', run_id=RUN, episode_attempt_id=aid,
                episode_index=episode, recorded_ns=begin - 1000))
            self.models.append(dict(call_id=call,
                calibration=make_calibration(begin, i, sufficient=i != insufficient)))
            last = begin
            for frame in range(2):
                at = begin + 10_000_000 + frame * 33_333_333
                if expired == i and frame == 1:
                    at = begin + 60_000_000_001
                if frame == 0:
                    rows.append(dict(event='episode_time_origin', run_id=RUN,
                        episode_attempt_id=aid, episode_index=episode, episode_origin_ns=at))
                win = W0 + at - U0 + i * 1000 - 8_000_000
                packet = dict(state_read_timing=dict(clock='windows_qpc', start_ns=win, end_ns=win + 1000),
                    intime_telemetry=dict(status='ok', read_start_mono_ns=win + 2000, read_end_mono_ns=win + 3000))
                obs = dict(read_end_ns=at, transport=dict(received_ns=at - 3_000_000, raw_packet=packet))
                rows.append(dict(event='frame', run_id=RUN, episode_attempt_id=aid, episode_index=episode,
                    frame_index=frame, observation_time_ns=at, telemetry=dict(observation=obs)))
                last = at
            if not (incomplete and i == count - 1):
                outcome = 'episode_discarded' if rerecord and i == 0 else 'episode_saved'
                rows.append(dict(event=outcome, run_id=RUN, episode_attempt_id=aid,
                    episode_index=episode, frame_count=2))
            self.events.append(dict(event='record_end', call_id=call, local_ns=last + 1_000_000,
                loop_failed=i == failed_loop))
        cp.write_jsonl(self.path, rows)
        cp.write_json(self.path.with_name('completion.json'), dict(telemetry_complete=not incomplete,
            run_id=RUN, log_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(), log_bytes=self.path.stat().st_size))
        cp.write_jsonl(self.out / 'parent_events.jsonl', self.events)
        cp.write_jsonl(self.out / 'calibrations.jsonl', self.models)
        self.worker = dict(schema='clock_recording_worker.v2', session_id=SID, status='completed',
            calibration_call_ids=list(self.calls), calibration_call_id=self.calls[0], invalid_after_ns=None)
        cp.write_json(self.out / 'worker_result.json', self.worker)
        cp.write_json(self.out / 'parent_result.json', dict(session_id=SID, failures=[]))
        # A legacy first-model file must never rescue a missing/invalid v2 file.
        cp.write_json(self.out / 'calibration.json', self.models[0]['calibration'])

    def align(self):
        original = {str(p.relative_to(self.dataset)): p.read_bytes() for p in self.dataset.rglob('*') if p.is_file()}
        result = alignment.align_run(self.out, self.dataset)
        after = {str(p.relative_to(self.dataset)): p.read_bytes() for p in self.dataset.rglob('*') if p.is_file()}
        self.assertEqual(original, after)
        self.frames = list(cp.read_jsonl(self.out / 'aligned_timestamps.jsonl'))
        return result

    def test_five_native_episodes_have_distinct_models_and_summary(self):
        self.fixture(count=5)
        result = self.align()
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['mapped_saved_frames'], 10)
        self.assertEqual(len(result['attempts']), 5)
        for i, attempt in enumerate(result['attempts']):
            self.assertEqual(attempt['episode_index'], i)
            self.assertEqual(attempt['call_id'], self.calls[i])
            self.assertEqual(attempt['outcome'], 'saved')
            self.assertEqual(attempt['frame_status_counts'], {'ok': 2})
            self.assertEqual(self.frames[2 * i]['calibration_id'], self.models[i]['calibration']['calibration_id'])
            self.assertEqual(self.frames[2 * i]['intime_telemetry_read']['status'], 'ok')

    def test_fifty_episodes_do_not_expire_against_the_first_model(self):
        self.fixture(count=50)
        result = self.align()
        self.assertEqual(result['mapped_saved_frames'], 100)
        self.assertEqual(result['frame_status_counts'], {'ok': 100})
        self.assertEqual(len({f['calibration_id'] for f in self.frames}), 50)

    def test_rerecord_same_index_uses_its_own_model(self):
        self.fixture(count=3, rerecord=True)
        result = self.align()
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['saved_frames'], 4)
        self.assertEqual([a['episode_index'] for a in result['attempts']], [0, 0, 1])
        self.assertEqual([a['outcome'] for a in result['attempts']], ['discarded', 'saved', 'saved'])
        self.assertNotEqual(self.frames[0]['calibration_id'], self.frames[2]['calibration_id'])

    def test_missing_attempt_model_does_not_use_another_or_legacy_model(self):
        self.fixture()
        self.models.pop(1)
        self.worker['calibration_call_ids'].pop(1)
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        self.rewrite(self.out / 'worker_result.json', self.worker)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'ok': 4, 'attempt_not_calibrated': 2})
        self.assertIsNone(self.frames[2]['calibration_id'])

    def test_insufficient_samples_affect_only_that_attempt(self):
        self.fixture(insufficient=1)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'ok': 4, 'unavailable': 2})

    def test_expired_tail_is_not_extended(self):
        self.fixture(expired=1)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'ok': 5, 'expired': 1})

    def test_incomplete_interrupt_is_not_claimed_aligned(self):
        self.fixture(incomplete=True, failed_loop=2)
        result = self.align()
        self.assertEqual(result['mapped_saved_frames'], 0)
        self.assertEqual(result['frame_status_counts'], {'incomplete_telemetry': 6})
        self.assertEqual(result['attempts'][-1]['outcome'], 'incomplete')
        self.assertEqual(result['attempts'][-1]['status'], 'incomplete_or_unmapped')

    def test_failed_loop_marks_its_attempt(self):
        self.fixture(failed_loop=1)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'ok': 4, 'record_loop_failed': 2})

    def test_worker_failure_remains_conservatively_global(self):
        self.fixture()
        self.worker['status'] = 'error'
        self.rewrite(self.out / 'worker_result.json', self.worker)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'clock_worker_or_notification_failed': 6})

    def test_parent_notification_failure_remains_conservatively_global(self):
        self.fixture()
        self.rewrite(self.out / 'parent_result.json', dict(session_id=SID, failures=['queue full']))
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'clock_worker_or_notification_failed': 6})

    def test_duplicate_model_is_rejected_even_with_valid_legacy_file(self):
        self.fixture()
        self.models.append(copy.deepcopy(self.models[0]))
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_duplicate_manifest_is_rejected(self):
        self.fixture()
        self.worker['calibration_call_ids'].append(self.calls[0])
        self.rewrite(self.out / 'worker_result.json', self.worker)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_missing_declared_model_is_rejected(self):
        self.fixture()
        self.rewrite(self.out / 'calibrations.jsonl', self.models[1:], lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_missing_batch_file_cannot_fall_back(self):
        self.fixture()
        (self.out / 'calibrations.jsonl').unlink()
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_wrong_episode_index_is_rejected(self):
        self.fixture()
        self.events[2]['episode_index'] = 99
        self.rewrite(self.out / 'parent_events.jsonl', self.events, lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'association_failed': 6})

    def test_swapped_models_cannot_map_other_attempts(self):
        self.fixture()
        self.models[0]['calibration'], self.models[1]['calibration'] = self.models[1]['calibration'], self.models[0]['calibration']
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_boundary_or_session_mismatch': 4, 'ok': 2})

    def test_unknown_model_call_id_is_rejected(self):
        self.fixture()
        other = 'f' * 32
        self.models[1]['call_id'] = other
        self.worker['calibration_call_ids'][1] = other
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        self.rewrite(self.out / 'worker_result.json', self.worker)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_other_session_calibration_is_rejected(self):
        self.fixture()
        begin = self.models[1]['calibration']['cutoff_ns']
        self.models[1]['calibration'] = make_calibration(begin, 1, sid='e' * 32)
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'ok': 4, 'calibration_boundary_or_session_mismatch': 2})

    def test_tampered_model_is_rejected_before_mapping(self):
        self.fixture()
        self.models[1]['calibration']['cutoff_ns'] += 1
        self.rewrite(self.out / 'calibrations.jsonl', self.models, lines=True)
        result = self.align()
        self.assertEqual(result['frame_status_counts'], {'calibration_metadata_invalid': 6})

    def test_legacy_rerecord_remains_uncalibrated(self):
        self.fixture(count=2, rerecord=True)
        (self.out / 'calibrations.jsonl').unlink()
        self.rewrite(self.out / 'worker_result.json', dict(status='completed',
            calibration_call_id=self.calls[0], invalid_after_ns=None))
        result = self.align()
        self.assertEqual(result['mapped_saved_frames'], 0)
        self.assertEqual(result['frame_status_counts'], {'ok': 2, 'attempt_not_calibrated': 2})


if __name__ == '__main__':
    unittest.main()
