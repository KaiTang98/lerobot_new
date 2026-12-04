"""Offline robot recording tests; no LeRobot/device imports or real I/O.

Optional --baseline-source points to the pre-change denso_robotiq.py for a
before/after comparison of observations, action bytes, device order and errors.
Only the pure core.py and the robot class source are loaded. Their device and
framework dependencies are stubs; socket creation is blocked during tests.
"""
import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[3] / 'src/lerobot/robots/denso_robotiq'
BASELINE = None
NOW = 20_000_000_000_000_000


def forbidden(*args, **kwargs):
    raise AssertionError('Real device construction/socket access is forbidden')


def load_robot(source, name):
    package = ModuleType(name)
    package.__path__ = [str(source.parent)]
    dependencies = {name: package}
    for key in ['lerobot', 'lerobot.robots', 'lerobot.cameras']:
        dependencies[key] = ModuleType(key)
        dependencies[key].__path__ = []
    base = ModuleType('lerobot.robots.robot')
    base.Robot = type('StubRobot', (), {'__init__': lambda self, config: None})
    dependencies[base.__name__] = base
    cameras = ModuleType('lerobot.cameras.utils')
    cameras.make_cameras_from_configs = lambda configs: dict(configs)
    dependencies[cameras.__name__] = cameras
    for suffix, attribute, value in [
        ('config_denso_robotiq', 'DensoRobotiqConfig', object),
        ('transport', 'DensoTransport', forbidden),
        ('gripper', 'GripperWorker', forbidden),
    ]:
        module = ModuleType(name + '.' + suffix)
        setattr(module, attribute, value)
        dependencies[module.__name__] = module
    with patch.dict(sys.modules, dependencies):
        spec = importlib.util.spec_from_file_location(name+'.core', source.parent/'core.py')
        core = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = core
        spec.loader.exec_module(core)
        spec = importlib.util.spec_from_file_location(name+'.denso_robotiq', source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module, core


robot_module, core = load_robot(SOURCE/'denso_robotiq.py', '_record_test_candidate')


def wire(value):
    return (json.dumps(value, allow_nan=False, separators=(',', ':'))+'\n').encode()


def raw_packet(marker=1):
    return {
        'r_state_A': [float(marker+i) for i in range(25)],
        'r_state_B': [float(-marker-i) for i in range(25)],
        'r_action_A': [float(100*marker+i) for i in range(24)],
        'r_action_B': [float(-100*marker-i) for i in range(24)],
        'timestamp': 1794830000.125,
        'extra': {'nested': [None, True, {'integer': 2**60+1}]},
    }


class Clock:
    def __init__(self):
        self.now = NOW

    def monotonic_ns(self):
        self.now += 100_000
        return self.now


class Image:
    def __deepcopy__(self, memo):
        raise AssertionError('Recording metadata must not copy camera images')


class Transport:
    def __init__(self, calls):
        self.calls = calls
        self.sequence = 0
        self.snapshot_error = self.send_error = None
        self.feed(raw_packet())

    def feed(self, packet):
        state, raw = core.StateDecoder().feed_with_raw_packets(wire(packet))[0]
        self.sequence += 1
        self.latest = dict(state=state, raw_packet=raw,
                           telemetry=core.extract_controller_telemetry(raw),
                           received_ns=NOW-10_000_000, sequence=self.sequence, age_s=.01)

    def connect(self):
        self.calls.append(('transport.connect',))

    def snapshot(self):
        self.calls.append(('transport.snapshot',))
        if self.snapshot_error:
            raise self.snapshot_error
        s = self.latest
        return dict(s['state']), s['received_ns'], s['sequence'], s['age_s']

    def snapshot_with_telemetry(self):
        self.calls.append(('transport.snapshot_with_telemetry',))
        if self.snapshot_error:
            raise self.snapshot_error
        return deepcopy(self.latest)

    def send(self, packet):
        self.calls.append(('transport.send', wire(packet)))
        if self.send_error:
            raise self.send_error

    def close(self):
        self.calls.append(('transport.close',))


class Gripper:
    def __init__(self, calls):
        self.calls = calls
        self.is_connected = False
        self.snapshot_error = self.submit_error = self.close_error = None
        self.state = dict(position_raw=122, request_echo_raw=255, object_status=2)

    def connect(self):
        self.calls.append(('gripper.connect',))
        self.is_connected = True

    def snapshot(self):
        self.calls.append(('gripper.snapshot',))
        if self.snapshot_error:
            raise self.snapshot_error
        return deepcopy(self.state), NOW-20_000_000, NOW-19_000_000, .019, 7

    def submit(self, revision, goal):
        self.calls.append(('gripper.submit', revision, goal))
        if self.submit_error:
            raise self.submit_error

    def disconnect(self):
        self.calls.append(('gripper.disconnect',))
        if self.close_error:
            raise self.close_error
        self.is_connected = False


class Camera:
    height, width = 480, 640

    def __init__(self, calls):
        self.calls = calls
        self.is_connected = False
        self.image = Image()
        self.on_read = None

    def connect(self):
        self.calls.append(('camera.connect',))
        self.is_connected = True

    def async_read(self):
        self.calls.append(('camera.async_read',))
        if self.on_read:
            self.on_read()
        return self.image

    def disconnect(self):
        self.calls.append(('camera.disconnect',))
        self.is_connected = False


def fixture(module=robot_module, connect=True, cameras=True):
    clock, calls = Clock(), []
    module.time = clock
    transport, gripper, camera = Transport(calls), Gripper(calls), Camera(calls)
    config = SimpleNamespace(cameras={'wrist': camera} if cameras else {},
        initial_gripper_closed=False, hardware_enabled=True, gripper_speed=50,
        gripper_force=50, diagnostics_path=None, max_offset_mm=(500., 500., 100.),
        max_action_age_s=.25)
    robot = module.DensoRobotiq(config, transport_factory=lambda: transport,
                              gripper_factory=lambda: gripper)
    events = []
    robot._event = lambda event: events.append(deepcopy(event))
    if connect:
        robot.connect()
    return SimpleNamespace(robot=robot, clock=clock, calls=calls, transport=transport,
                           gripper=gripper, camera=camera, events=events)


def action(f, **overrides):
    a = dict(deltapose_l_x=10., deltapose_l_y=-20., deltapose_l_z=3.,
             gripper_closed=1., _teleop_enabled=1, _reference_id=1,
             _gripper_revision=1, _captured_ns=f.clock.now)
    a.update(overrides)
    return a


class RobotRecordTests(unittest.TestCase):
    def setUp(self):
        for name in ['socket', 'create_connection']:
            blocker = patch.object(socket, name, forbidden)
            blocker.start()
            self.addCleanup(blocker.stop)


    def startup_fixture(self, fail_at=None, partial_camera=False, camera_count=2):
        f = fixture(connect=False, cameras=False)

        def record(name):
            f.calls.append((name,))
            if name == fail_at:
                raise RuntimeError('startup failure at ' + name)

        def make_camera(name):
            camera = SimpleNamespace(is_connected=False)

            def connect():
                if partial_camera and fail_at == name + '.connect':
                    camera.is_connected = True
                record(name + '.connect')
                camera.is_connected = True

            def disconnect():
                record(name + '.disconnect')
                camera.is_connected = False

            camera.connect, camera.disconnect = connect, disconnect
            return camera

        def worker_factory(name):
            def create():
                record(name + '.create')
                # Match the real transport/worker close interface, including
                # cleanup after a partially completed connect.
                return SimpleNamespace(
                    connect=lambda: record(name + '.connect'),
                    close=lambda: record(name + '.close'),
                    send=forbidden, submit=forbidden,
                    resetActivate=forbidden, activate=forbidden)
            return create

        f.robot.cameras = {str(i): make_camera('camera' + str(i))
                           for i in range(camera_count)}
        f.robot._transport_factory = worker_factory('transport')
        f.robot._gripper_factory = worker_factory('gripper')
        return f

    def test_all_cameras_finish_before_io_workers_are_constructed(self):
        f = self.startup_fixture()
        f.robot.connect()
        self.assertEqual([c[0] for c in f.calls], [
            'camera0.connect', 'camera1.connect', 'transport.create',
            'transport.connect', 'gripper.create', 'gripper.connect'])
        self.assertTrue(f.robot.is_connected)

    def test_no_camera_startup_preserves_transport_then_gripper(self):
        f = self.startup_fixture(camera_count=0)
        f.robot.connect()
        self.assertEqual([c[0] for c in f.calls], [
            'transport.create', 'transport.connect',
            'gripper.create', 'gripper.connect'])

    def test_camera_failure_never_constructs_io_workers(self):
        for index in (0, 1):
            for partial in (False, True):
                with self.subTest(camera=index, partial=partial):
                    f = self.startup_fixture(
                        fail_at=f'camera{index}.connect', partial_camera=partial)
                    with self.assertRaisesRegex(RuntimeError, 'startup failure'):
                        f.robot.connect()
                    expected = [f'camera{i}.connect' for i in range(index + 1)]
                    expected += [f'camera{i}.disconnect'
                                 for i in range(index + int(partial))]
                    self.assertEqual([c[0] for c in f.calls], expected)
                    self.assertFalse(f.robot.is_connected)
                    self.assertFalse(f.robot._cleanup_failed)

    def test_worker_startup_failure_cleans_up_opened_resources(self):
        cameras = ['camera0.connect', 'camera1.connect']
        camera_cleanup = ['camera0.disconnect', 'camera1.disconnect']
        cases = [
            ('transport.create',
             ['transport.create'], []),
            ('transport.connect',
             ['transport.create', 'transport.connect'], ['transport.close']),
            ('gripper.create',
             ['transport.create', 'transport.connect', 'gripper.create'],
             ['transport.close']),
            ('gripper.connect',
             ['transport.create', 'transport.connect',
              'gripper.create', 'gripper.connect'],
             ['gripper.close', 'transport.close']),
        ]
        for stage, attempted, cleanup in cases:
            with self.subTest(stage=stage):
                f = self.startup_fixture(fail_at=stage)
                with self.assertRaisesRegex(RuntimeError, 'startup failure'):
                    f.robot.connect()
                self.assertEqual([c[0] for c in f.calls],
                                 cameras + attempted + camera_cleanup + cleanup)
                self.assertFalse(f.robot.is_connected)
                self.assertFalse(f.robot._cleanup_failed)

    def test_startup_prerequisites_still_fail_before_any_device_connect(self):
        for key, value, error in [
            ('hardware_enabled', False, RuntimeError),
            ('gripper_speed', None, ValueError),
            ('gripper_force', None, ValueError),
        ]:
            with self.subTest(key=key):
                f = self.startup_fixture()
                setattr(f.robot.config, key, value)
                with self.assertRaises(error):
                    f.robot.connect()
                self.assertEqual(f.calls, [])

    def test_initial_and_connected_records_are_explicitly_unavailable(self):
        f = fixture(connect=False)
        expected = {'schema_version': 1, 'observation': None, 'action': None}
        self.assertEqual(f.robot.get_record_telemetry(), expected)
        self.assertEqual(f.calls, [])
        f.robot.connect()
        self.assertEqual(f.robot.get_record_telemetry(), expected)

    def test_existing_packet_all_fields_and_legacy_observation(self):
        f = fixture()
        obs = f.robot.get_observation()
        record = f.robot.get_record_telemetry()
        s = record['observation']['transport']
        self.assertEqual(s, f.transport.latest)
        self.assertEqual(s['raw_packet'], raw_packet())
        self.assertEqual({k: obs[k] for k in core.STATE_KEYS_A}, s['state'])
        self.assertEqual(obs['state_receive_age_s'], .01)
        self.assertEqual(obs['gripper_position_raw'], 122.)
        self.assertEqual(obs['gripper_position_fraction'], 122/255.)
        self.assertEqual(obs['gripper_request_echo_raw'], 255.)
        self.assertEqual(obs['gripper_object_status'], 2.)
        self.assertEqual(obs['gripper_feedback_age_s'], .019)
        self.assertEqual(set(obs), set(f.robot.observation_features))
        self.assertEqual(len(obs)-1, 24)
        self.assertIs(obs['wrist'], f.camera.image)
        self.assertIsNone(record['action'])

    def test_current_packet_does_not_require_future_fields(self):
        f = fixture()
        p = raw_packet()
        del p['extra']
        f.transport.feed(p)
        f.robot.get_observation()
        s = f.robot.get_record_telemetry()['observation']['transport']
        self.assertEqual(s['raw_packet'], p)
        self.assertTrue(s['telemetry']['telemetry_valid'])
        self.assertEqual(set(s['raw_packet']), {'timestamp', 'r_state_A', 'r_state_B',
                                              'r_action_A', 'r_action_B'})

    def test_optional_invalid_telemetry_does_not_break_original_state(self):
        for field in ['r_action_A', 'timestamp']:
            with self.subTest(field=field):
                f = fixture()
                p = raw_packet()
                del p[field]
                f.transport.feed(p)
                obs = f.robot.get_observation()
                s = f.robot.get_record_telemetry()['observation']['transport']
                self.assertEqual(s['raw_packet'], p)
                self.assertFalse(s['telemetry']['telemetry_valid'])
                self.assertIsNone(s['telemetry']['desired_tew_pose_A'])
                self.assertEqual(obs['curPos_J1_A'], 1.)
                f.robot.send_action(action(f))

    def test_background_receive_during_camera_read_does_not_replace_selected_packet(self):
        f = fixture()
        f.camera.on_read = lambda: f.transport.feed(raw_packet(9))
        obs = f.robot.get_observation()
        self.assertEqual(f.transport.latest['state']['curPos_J1_A'], 9.)
        self.assertEqual(obs['curPos_J1_A'], 1.)
        f.robot.send_action(action(f))  # freshness check sees packet 9
        s = f.robot.get_record_telemetry()['observation']['transport']
        self.assertEqual(s['raw_packet'], raw_packet(1))
        self.assertEqual(s['sequence'], 1)

    def test_times_gripper_feedback_and_no_image_copy(self):
        f = fixture()
        f.robot.get_observation()
        r = f.robot.get_record_telemetry()['observation']
        self.assertEqual(r['gripper'], dict(state=f.gripper.state,
            read_start_ns=NOW-20_000_000, read_end_ns=NOW-19_000_000,
            age_s=.019, written_revision=7))
        start, end = r['camera_read_intervals']['wrist']
        self.assertLessEqual(r['read_start_ns'], start)
        self.assertLessEqual(start, end)
        self.assertLessEqual(end, r['read_end_ns'])
        self.assertEqual(set(r), {'observation_id', 'read_start_ns', 'read_end_ns',
                                 'transport', 'gripper', 'camera_read_intervals', 'cameras', 'camera_streams'})
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertEqual(r['transport']['raw_packet']['extra']['nested'][2]['integer'], 2**60+1)

    def test_getter_stable_independent_and_does_not_read_devices_or_clock(self):
        f = fixture()
        f.robot.get_observation()
        a = action(f, extra={'nested': [1, 2]})
        f.robot.send_action(a)
        expected = f.robot.get_record_telemetry()
        calls, clock = list(f.calls), f.clock.now
        changed = f.robot.get_record_telemetry()
        changed['observation']['transport']['raw_packet']['r_state_B'][0] = 999
        changed['observation']['gripper']['state']['position_raw'] = 0
        changed['observation']['camera_read_intervals']['wrist'][0] = 0
        changed['action']['packet']['sm_A']['action'][0] = 0
        changed['action']['action']['extra']['nested'][0] = 99
        a['extra']['nested'][0] = 777
        f.transport.feed(raw_packet(20))
        f.gripper.state['position_raw'] = 255
        for _ in range(5):
            self.assertEqual(f.robot.get_record_telemetry(), expected)
        self.assertEqual(f.calls, calls)
        self.assertEqual(f.clock.now, clock)

    def test_full_action_packet_results_and_original_return_shape(self):
        f = fixture()
        f.robot.get_observation()
        a = action(f)
        result = f.robot.send_action(a)
        r = f.robot.get_record_telemetry()
        sent = r['action']
        self.assertEqual(sent['action'], a)
        self.assertEqual(result, {k: float(a[k]) for k in core.ACTION_KEYS})
        self.assertEqual(set(f.robot.action_features), set(core.ACTION_KEYS))
        self.assertEqual(len(result), 4)
        self.assertEqual(sent['packet'], core.build_payload(a, (500,500,100),
                                                          sent['send_start_ns'], .25))
        self.assertIn(('transport.send', wire(sent['packet'])), f.calls)
        self.assertEqual(sent['observation_id'], r['observation']['observation_id'])
        self.assertTrue(sent['tcp_sent'])
        self.assertTrue(sent['gripper_enqueued'])
        self.assertFalse(sent['controller_adoption_known'])
        self.assertGreaterEqual(sent['send_start_ns'], r['observation']['read_end_ns'])
        self.assertGreaterEqual(sent['send_end_ns'], sent['send_start_ns'])

    def test_new_observation_clears_action_even_when_same_receive_packet(self):
        f = fixture()
        f.robot.get_observation()
        f.robot.send_action(action(f))
        first = f.robot.get_record_telemetry()
        f.robot.get_observation()
        second = f.robot.get_record_telemetry()
        self.assertEqual(second['observation']['observation_id'], 2)
        self.assertEqual(second['observation']['transport']['sequence'],
                         first['observation']['transport']['sequence'])
        self.assertIsNone(second['action'])

    def test_observation_failure_cannot_expose_previous_pair(self):
        for where in ['transport', 'gripper', 'camera', 'disconnected']:
            with self.subTest(where=where):
                f = fixture()
                f.robot.get_observation()
                f.robot.send_action(action(f))
                if where == 'transport': f.transport.snapshot_error = TimeoutError('stale state')
                if where == 'gripper': f.gripper.snapshot_error = TimeoutError('stale grip')
                if where == 'camera': f.camera.image = None
                if where == 'disconnected': f.robot._connected = False
                with self.assertRaises((RuntimeError, TimeoutError)):
                    f.robot.get_observation()
                r = f.robot.get_record_telemetry()
                self.assertIsNone(r['observation'])
                self.assertIsNone(r['action'])

    def test_rejected_action_clears_previous_action_without_sending(self):
        f = fixture()
        f.robot.get_observation()
        a = action(f)
        f.robot.send_action(a)
        calls = list(f.calls)
        with self.assertRaisesRegex(ValueError, 'Replayed'):
            f.robot.send_action(a)
        self.assertIsNone(f.robot.get_record_telemetry()['action'])
        self.assertEqual(f.calls, calls)

    def test_tcp_send_failure_record_and_original_exception(self):
        f = fixture()
        f.robot.get_observation()
        error = ConnectionError('partial send; adoption unknown')
        f.transport.send_error = error
        with self.assertRaises(ConnectionError) as caught:
            f.robot.send_action(action(f))
        self.assertIs(caught.exception, error)
        r = f.robot.get_record_telemetry()['action']
        self.assertFalse(r['tcp_sent'])
        self.assertFalse(r['gripper_enqueued'])
        self.assertFalse(r['controller_adoption_known'])
        self.assertEqual(r['error'], str(error))
        self.assertFalse(any(c[0]=='gripper.submit' for c in f.calls))

    def test_gripper_submit_failure_records_tcp_success_without_ack(self):
        f = fixture()
        f.robot.get_observation()
        error = RuntimeError('gripper submit failed')
        f.gripper.submit_error = error
        with self.assertRaises(RuntimeError) as caught:
            f.robot.send_action(action(f))
        self.assertIs(caught.exception, error)
        r = f.robot.get_record_telemetry()['action']
        self.assertTrue(r['tcp_sent'])
        self.assertFalse(r['gripper_enqueued'])
        self.assertFalse(r['controller_adoption_known'])
        self.assertEqual(r['error'], str(error))

    def test_unchanged_gripper_revision_is_not_reported_as_new_enqueue(self):
        f = fixture()
        f.robot.get_observation()
        f.robot.send_action(action(f, gripper_closed=0., _gripper_revision=0))
        self.assertFalse(f.robot.get_record_telemetry()['action']['gripper_enqueued'])
        self.assertEqual(f.calls[-1], ('gripper.submit', 0, 0))

    def test_action_without_observation_keeps_existing_allowed_behavior(self):
        f = fixture()
        f.robot.send_action(action(f))
        r = f.robot.get_record_telemetry()
        self.assertIsNone(r['observation'])
        self.assertIsNone(r['action']['observation_id'])
        self.assertTrue(r['action']['tcp_sent'])

    def test_latest_action_only_and_no_history_queue(self):
        f = fixture()
        f.robot.get_observation()
        f.robot.send_action(action(f))
        f.robot.send_action(action(f, deltapose_l_x=11.))
        r = f.robot.get_record_telemetry()
        self.assertEqual(r['action']['sequence'], 2)
        self.assertEqual(r['action']['action']['deltapose_l_x'], 11.)
        self.assertEqual(r['action']['observation_id'], 1)
        self.assertEqual(set(r), {'schema_version', 'observation', 'action'})

    def test_disconnect_and_reconnect_reset_records_without_extra_commands(self):
        f = fixture()
        f.robot.get_observation()
        f.robot.send_action(action(f))
        f.calls.clear()
        f.robot.disconnect()
        self.assertEqual([c[0] for c in f.calls], ['transport.send', 'camera.disconnect',
                                                   'gripper.disconnect', 'transport.close'])
        self.assertIsNone(f.robot.get_record_telemetry()['observation'])
        self.assertIsNone(f.robot.get_record_telemetry()['action'])
        f.calls.clear()
        f.robot.connect()
        self.assertEqual([c[0] for c in f.calls], ['camera.connect', 'transport.connect', 'gripper.connect'])
        f.robot.get_observation()
        self.assertEqual(f.robot.get_record_telemetry()['observation']['observation_id'], 1)

    def test_cleanup_failure_still_clears_metadata_and_retains_original_error(self):
        f = fixture()
        f.robot.get_observation()
        f.gripper.close_error = RuntimeError('close failed')
        with self.assertRaisesRegex(RuntimeError, 'Device cleanup failed'):
            f.robot.disconnect()
        self.assertIsNone(f.robot.get_record_telemetry()['observation'])
        with self.assertRaisesRegex(RuntimeError, 'Previous cleanup failed'):
            f.robot.connect()

    def test_no_cameras_and_repeated_reads_keep_24_state_features(self):
        f = fixture(cameras=False)
        for _ in range(3):
            obs = f.robot.get_observation()
            self.assertEqual(len(obs), 24)
            self.assertEqual(f.robot.get_record_telemetry()['observation']['camera_read_intervals'], {})

    def test_existing_diagnostic_event_schema_not_enlarged(self):
        f = fixture()
        f.robot.get_observation()
        f.robot.send_action(action(f))
        self.assertEqual(set(f.events[0]), {'event','local_ns','state_receive_ns','state_sequence',
            'gripper_read_start_ns','gripper_read_end_ns','gripper_written_revision',
            'camera_read_intervals','note'})
        self.assertEqual(set(f.events[1]), {'event','sequence','send_start_ns','action',
            'tcp_sent','gripper_enqueued','controller_adoption_known','send_end_ns'})

    def test_before_after_control_behavior(self):
        if BASELINE is None:
            self.skipTest('Use --baseline-source for before/after behavior comparison')

        def run(module, scenario):
            f = fixture(module)
            expected_startup = (
                ['camera.connect', 'transport.connect', 'gripper.connect']
                if module is robot_module else
                ['transport.connect', 'gripper.connect', 'camera.connect'])
            self.assertEqual([c[0] for c in f.calls], expected_startup)
            # Only startup order changes; compare every subsequent runtime call.
            f.calls.clear()
            outputs, failure = [], None
            try:
                for i, overrides in enumerate([
                    dict(deltapose_l_x=0., deltapose_l_y=0., deltapose_l_z=0.,
                         _teleop_enabled=0, _reference_id=0, _gripper_revision=0, gripper_closed=0.),
                    dict(_gripper_revision=0, gripper_closed=0.),
                    dict(deltapose_l_x=30., _gripper_revision=1),
                    dict(deltapose_l_x=0., deltapose_l_y=0., deltapose_l_z=0., _teleop_enabled=0),
                    dict(deltapose_l_x=0., deltapose_l_y=0., deltapose_l_z=0., _reference_id=2),
                    dict(deltapose_l_y=25., _reference_id=2, _gripper_revision=2, gripper_closed=0.),
                ]):
                    f.clock.now = NOW + i*33_333_333
                    f.transport.feed(raw_packet(i+1))
                    obs = f.robot.get_observation()
                    outputs.append({k:v for k,v in obs.items() if k != 'wrist'})
                    a = action(f, **overrides)
                    if i == 2:
                        if scenario == 'tcp_error': f.transport.send_error = ConnectionError('send failed')
                        if scenario == 'gripper_error': f.gripper.submit_error = RuntimeError('submit failed')
                        if scenario == 'stale_state': f.transport.snapshot_error = TimeoutError('stale state')
                        if scenario == 'stale_gripper': f.gripper.snapshot_error = TimeoutError('stale gripper')
                        if scenario == 'stale_action': a['_captured_ns'] = NOW-1_000_000_000
                        if scenario == 'offset_limit': a['deltapose_l_x'] = 501.
                        if scenario == 'disabled_nonzero': a['_teleop_enabled'] = 0
                        if scenario == 'revision_reuse': a['_gripper_revision'] = 0
                        if scenario == 'reference_backwards': a['_reference_id'] = 0
                        if scenario == 'replay': a['_captured_ns'] = f.robot._last_captured_ns
                        if scenario == 'nonfinite': a['deltapose_l_x'] = float('nan')
                    outputs.append(f.robot.send_action(a, is_infer=(i==2 and scenario=='inference')))
            except Exception as exc:
                failure = (type(exc).__name__, str(exc))
            finally:
                f.transport.send_error = None
                f.robot.disconnect()
            calls = [('transport.snapshot',) if c[0]=='transport.snapshot_with_telemetry' else c
                     for c in f.calls]
            return outputs, calls, failure

        baseline_module, _ = load_robot(BASELINE, '_record_test_baseline')
        for scenario in ['success','tcp_error','gripper_error','stale_state','stale_gripper',
                         'stale_action','offset_limit','disabled_nonzero','revision_reuse',
                         'reference_backwards','replay','nonfinite','inference']:
            with self.subTest(scenario=scenario):
                self.assertEqual(run(robot_module, scenario), run(baseline_module, scenario))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--baseline-source', type=Path)
    args, rest = parser.parse_known_args()
    BASELINE = args.baseline_source
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
