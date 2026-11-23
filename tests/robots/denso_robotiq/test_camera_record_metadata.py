"""Offline camera metadata association through the robot and JSONL writer."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


helpers = load('_camera_robot_helpers', HERE/'test_robot_record_telemetry.py')
files = load('_camera_writer_helpers', HERE/'test_telemetry_writer.py')


def paired(f, number=1, session='session-one'):
    metadata = dict(stream_session_id=session, frame_number=number,
        camera_timestamp_ms=number*33.3 if number is not None else None,
        timestamp_domain='hardware_clock', host_receive_ns=f.clock.now-10_000_000,
        host_read_ns=f.clock.now, host_frame_age_ms=10.,
        sensor_timestamp_us=None, actual_exposure_us=None,
        stream_info=dict(stream_session_id=session, serial_number='042', fps=30),
        metadata_support=dict(sensor_timestamp=False, actual_exposure=False), metadata_errors={})
    f.camera.async_read_with_metadata = lambda: (f.camera.image, metadata)
    return metadata


class CameraRecordTests(unittest.TestCase):
    def setUp(self):
        for name in ('socket', 'create_connection'):
            p = patch.object(socket, name, helpers.forbidden)
            p.start()
            self.addCleanup(p.stop)

    def test_paired_metadata_stays_with_selected_observation_and_not_in_policy_features(self):
        f = helpers.fixture()
        metadata = paired(f, 23)
        obs = f.robot.get_observation()
        metadata['frame_number'] = 99
        metadata['stream_info']['fps'] = 100
        f.robot.send_action(helpers.action(f))
        record = f.robot.get_record_telemetry()
        self.assertIs(obs['wrist'], f.camera.image)
        self.assertEqual(len(obs)-1, 24)
        self.assertEqual(len(f.robot.action_features), 4)
        self.assertEqual(record['observation']['cameras']['wrist']['frame_number'], 23)
        self.assertEqual(record['observation']['camera_streams']['wrist']['fps'], 30)
        self.assertIsNone(record['observation']['cameras']['wrist']['repeated_frame'])
        self.assertEqual(record['action']['packet'], helpers.core.build_payload(
            record['action']['action'], (500,500,100), record['action']['send_start_ns'], .25))
        json.dumps(record, allow_nan=False)

    def test_repeat_new_frame_reset_and_unknown_identity(self):
        f = helpers.fixture()
        cases = [('one',1,None), ('one',1,True), ('one',2,False),
                 ('two',2,None), ('two',None,None), ('two',2,None), ('two',2,True)]
        for session, number, expected in cases:
            paired(f, number, session)
            f.robot.get_observation()
            value = f.robot.get_record_telemetry()['observation']['cameras']['wrist']['repeated_frame']
            self.assertIs(value, expected)

    def test_image_only_camera_keeps_existing_calls_and_marks_metadata_unavailable(self):
        f = helpers.fixture()
        obs = f.robot.get_observation()
        self.assertIs(obs['wrist'], f.camera.image)
        record = f.robot.get_record_telemetry()['observation']
        self.assertEqual(record['cameras'], {'wrist':None})
        self.assertEqual(record['camera_streams'], {})
        self.assertIn(('camera.async_read',), f.calls)

    def test_reconnect_clears_comparison(self):
        f = helpers.fixture()
        paired(f)
        f.robot.get_observation()
        f.robot.get_observation()
        self.assertTrue(f.robot.get_record_telemetry()['observation']['cameras']['wrist']['repeated_frame'])
        f.robot.disconnect()
        f.robot.connect()
        f.robot.get_observation()
        self.assertIsNone(f.robot.get_record_telemetry()['observation']['cameras']['wrist']['repeated_frame'])

    def test_warmup_does_not_consume_stream_descriptor_and_disk_frames_keep_their_id(self):
        f = helpers.fixture()
        paired(f, 7)
        for _ in range(3): f.robot.get_observation()  # Warmup is not written.
        with tempfile.TemporaryDirectory(prefix='camera-record-test-') as root:
            writer = files.writer.TelemetryWriter(root, 'offline/test', 30)
            writer.begin_episode(0)
            originals = []
            try:
                for i, number in enumerate([8,8,9], 1):
                    paired(f, number)
                    f.robot.get_observation()
                    action = helpers.action(f)
                    sent = f.robot.send_action(action)
                    record = f.robot.get_record_telemetry()
                    originals.append(deepcopy(record))
                    writer.frame_added(files.buffer(i), record, sent, sent)
                    self.assertEqual(record, originals[-1])
                writer.check_episode_buffer(files.buffer(3))
                writer.episode_saved()
                writer.finish()
            finally:
                if not writer.closed: writer.finish(error=RuntimeError('Test cleanup'))
            records = files.read_complete(writer.path)
        streams = [r for r in records if r['event']=='camera_stream']
        frames = [r for r in records if r['event']=='frame']
        self.assertEqual(len(streams), 1)
        self.assertEqual(streams[0]['stream_info']['stream_session_id'], 'session-one')
        self.assertEqual([r['frame_index'] for r in frames], [0,1,2])
        self.assertEqual([r['telemetry']['observation']['cameras']['wrist']['frame_number'] for r in frames], [8,8,9])
        self.assertEqual([r['telemetry']['observation']['cameras']['wrist']['repeated_frame'] for r in frames], [False,True,False])
        self.assertTrue(all('camera_streams' not in r['telemetry']['observation'] for r in frames))
        self.assertLess(records.index(streams[0]), records.index(frames[0]))

    def test_new_session_after_discard_is_written_and_large_integer_is_preserved(self):
        with tempfile.TemporaryDirectory(prefix='camera-session-test-') as root:
            writer = files.writer.TelemetryWriter(root, 'offline/test', 30)
            for i, session in enumerate(['one','two']):
                writer.begin_episode(0)
                record = files.record(i+1)
                record['observation']['camera_streams'] = {'fixed':dict(stream_session_id=session)}
                record['observation']['cameras'] = {'fixed':dict(stream_session_id=session,frame_number=2**60+7)}
                writer.frame_added(files.buffer(1), record, {}, {})
                if i==0: writer.discard_episode()
                else:
                    writer.check_episode_buffer(files.buffer(1))
                    writer.episode_saved()
            writer.finish()
            records = files.read_complete(writer.path)
        self.assertEqual([r['stream_info']['stream_session_id'] for r in records if r['event']=='camera_stream'], ['one','two'])
        self.assertTrue(all(r['telemetry']['observation']['cameras']['fixed']['frame_number']==2**60+7
            for r in records if r['event']=='frame'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
