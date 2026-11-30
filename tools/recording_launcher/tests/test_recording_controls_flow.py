"""Run the actual record functions offline with fake devices and storage.

Only the recorder function AST and the pure recording-events module are loaded.
No robot package, keyboard listener, camera, serial port, or network is opened.
"""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = PROJECT / 'src/lerobot/scripts/lerobot_record.py'
EVENTS_SOURCE = PROJECT / 'src/lerobot/utils/recording_events.py'
BASELINE_SOURCE = Path(os.environ.get('RECORDING_BASELINE_SOURCE',
                                    str(PROJECT.parent / 'before/src/lerobot/scripts/lerobot_record.py')))


def load_events():
    spec = importlib.util.spec_from_file_location('_offline_recording_events', EVENTS_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RecordingEvents


RecordingEvents = load_events()


def functions(source, namespace):
    tree = ast.parse(source.read_text(encoding='utf-8'))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name in ('record', 'record_loop')]
    for node in selected:
        node.decorator_list = []
    body = ast.parse('from __future__ import annotations').body + selected
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(source), 'exec'), namespace)
    return namespace


class Clock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, value):
        self.now += max(0.0, value)

    def wait(self, value):
        self.now += max(0.001, value) + 1e-7


class Dataset:
    def __init__(self, fixture, fps, initial=0):
        self.f = fixture
        self.root = Path('offline-unused-dataset')
        self.fps = fps
        self.features = {}
        self.num_episodes = initial
        self.saved = []
        self.discarded = []
        self.episode_buffer = self.empty()

    def empty(self):
        return {'episode_index': self.num_episodes, 'size': 0,
                'frame_index': [], 'timestamp': [], 'frames': []}

    def add_frame(self, frame):
        self.f.calls.append(('dataset.add', deepcopy(frame)))
        if self.f.scenario == 'add_error' and self.f.attempts == 1:
            raise self.f.error
        buffer = self.episode_buffer
        index = buffer['size']
        buffer['frames'].append(deepcopy(frame))
        buffer['frame_index'].append(index)
        buffer['timestamp'].append(index / self.fps)
        buffer['size'] += 1

    def clear_episode_buffer(self):
        self.f.calls.append(('dataset.discard', self.episode_buffer['size']))
        self.discarded.append(deepcopy(self.episode_buffer))
        self.episode_buffer = self.empty()

    def save_episode(self):
        if self.episode_buffer['size'] <= 0:
            raise AssertionError('Empty episodes must not be saved')
        self.f.calls.append(('dataset.save', self.episode_buffer['size']))
        if self.f.scenario == 'save_error':
            raise self.f.error
        if self.f.scenario in ('q_encoding', 'arrows_encoding'):
            self.f.key('q' if self.f.scenario == 'q_encoding' else 'right')
        self.saved.append(deepcopy(self.episode_buffer))
        self.num_episodes += 1
        self.episode_buffer = self.empty()

    def start_image_writer(self, **kwargs):
        raise AssertionError('No image-writer/device path is needed')


class Writer:
    def __init__(self, fixture):
        self.f = fixture
        self.path = Path('offline-unused-telemetry.jsonl')
        self.enabled = True
        self.attempts = []
        self.current = None
        self.finished = False
        self.error = None

    def phase(self, phase, state):
        self.f.calls.append(('telemetry.phase', phase, state))

    def begin_episode(self, index):
        if self.current is not None:
            raise AssertionError('Unresolved telemetry attempt')
        self.current = {'episode': index, 'frames': [], 'outcome': None}
        self.attempts.append(self.current)

    def fail(self, error):
        raise AssertionError('Unexpected telemetry failure') from error

    def frame_added(self, buffer, telemetry, action, sent):
        self.current['frames'].append((buffer['size'], deepcopy(telemetry),
                                       deepcopy(action), deepcopy(sent)))

    def check_episode_buffer(self, buffer):
        if len(self.current['frames']) != buffer['size']:
            raise AssertionError('Dataset and telemetry frame counts differ')

    def episode_saved(self):
        self.current['outcome'] = 'saved'
        self.current = None

    def discard_episode(self, *args, **kwargs):
        self.current['outcome'] = 'discarded'
        self.current['reason'] = kwargs.get('reason', args[0] if args else 'rerecord')
        self.current = None

    def finish(self, error=None):
        self.finished = True
        self.error = error
        if error is None and self.current is not None:
            raise AssertionError('Successful finish left an unresolved telemetry attempt')


class Fixture:
    def __init__(self, scenario='normal', episodes=2, source=SOURCE, real_writer_root=None):
        self.scenario = scenario
        self.calls = []
        self.phases = []
        self.clock_calls = []
        self.clock_intervals = []
        self.observation_id = 0
        self.attempts = 0
        self.record_actions = 0
        self.phase = 'idle'
        self.clock = Clock()
        self.error = ValueError('injected original error')
        self.legacy = 'init_keyboard_listener(recording=True)' not in source.read_text(encoding='utf-8')
        f = self

        class Events(RecordingEvents):
            def set_phase(self, phase):
                super().set_phase(phase)
                f.phase = phase
                f.phases.append(phase)
                if phase == 'warmup' and f.scenario in ('q_warmup', 'esc_warmup'):
                    f.key('q' if f.scenario == 'q_warmup' else 'esc')
                if phase == 'record':
                    f.attempts += 1
                    f.record_actions = 0
                    if f.scenario in ('q_zero', 'esc_zero', 'q_resume_zero', 'esc_resume_zero'):
                        f.key('q' if f.scenario.startswith('q_') else 'esc')
                if phase == 'reset' and f.attempts == 1:
                    if f.scenario == 'q_reset':
                        f.key('q')
                    elif f.scenario == 'esc_reset':
                        f.key('esc')
                    elif f.scenario == 'right_reset':
                        f.key('right')
                    elif f.scenario == 'enter_reset':
                        f.key('enter')

            def commit_attempt(self):
                disposition = super().commit_attempt()
                if disposition == 'discard_retry' and f.scenario in ('q_after_retry_commit', 'esc_after_retry_commit'):
                    f.key('q' if f.scenario == 'q_after_retry_commit' else 'esc')
                return disposition

        self.events = Events()

        class Robot:
            name = 'denso_robotiq'
            action_features = {'x': float}
            observation_features = {'state': float}
            cameras = {}

            def connect(self):
                f.calls.append(('robot.connect',))

            def disconnect(self):
                f.calls.append(('robot.disconnect',))

            def get_observation(self):
                f.calls.append(('robot.observation', f.phase))
                f.observation_id += 1
                return {'state': 4.0}

            def send_action(self, action):
                f.calls.append(('robot.send', json.dumps(action, sort_keys=True)))
                return dict(action)

            def get_record_telemetry(self):
                return {'schema_version': 1,
                        'observation': {'observation_id': f.observation_id,
                                        'read_end_ns': int(f.clock.now * 1e9)},
                        'action': {'observation_id': f.observation_id}}

        class TeleopBase:
            pass

        class Teleop(TeleopBase):
            def connect(self):
                f.calls.append(('teleop.connect',))

            def disconnect(self):
                f.calls.append(('teleop.disconnect',))

            def get_action(self):
                f.calls.append(('teleop.action', f.phase))
                if f.phase == 'record':
                    f.record_actions += 1
                    if f.scenario == 'control_error':
                        raise f.error
                    if f.record_actions == 1:
                        if f.scenario == 'q_record' or (f.scenario == 'q_second' and f.attempts == 2):
                            f.key('q')
                        elif f.scenario == 'esc_record':
                            f.key('esc')
                        elif f.scenario in ('left_retry', 'q_after_retry_commit', 'esc_after_retry_commit') and f.attempts == 1:
                            f.key('left')
                        elif f.scenario == 'left_esc' and f.attempts == 1:
                            f.key('left')
                            f.key('esc')
                        elif f.scenario == 'q_then_esc':
                            f.key('q')
                            f.key('esc')
                        elif f.scenario == 'esc_then_q':
                            f.key('esc')
                            f.key('q')
                return {'x': 10.0}

            def send_feedback(self, observation):
                f.calls.append(('teleop.feedback', observation['state']))

        self.dataset = Dataset(self, fps=2)
        resume = scenario in ('q_resume_zero', 'esc_resume_zero')
        if resume:
            self.dataset.num_episodes = 7
            self.dataset.episode_buffer = None

        class DatasetFactory:
            def __new__(cls, *args, **kwargs):
                return f.dataset

            @staticmethod
            def create(*args, **kwargs):
                return f.dataset

        class Encoding:
            def __init__(self, dataset):
                pass

            def __enter__(self):
                f.calls.append(('encoding.enter',))

            def __exit__(self, kind, value, trace):
                f.calls.append(('encoding.exit',))

        self.robot = Robot()
        self.teleop = Teleop()
        self.writer = Writer(self)
        if real_writer_root is not None:
            self.dataset.root = Path(real_writer_root) / 'dataset'
            writer_source = PROJECT / 'src/lerobot/robots/denso_robotiq/telemetry_writer.py'
            spec = importlib.util.spec_from_file_location('_offline_real_writer', writer_source)
            self.real_writer_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.real_writer_module)
            self.real_writer_module.time = SimpleNamespace(monotonic_ns=lambda: int(self.clock.now * 1e9))
            self.writer = self.real_writer_module.TelemetryWriter(self.dataset.root, 'offline/test', 2)
        self.cfg = SimpleNamespace(
            robot=SimpleNamespace(record_telemetry=True), teleop=SimpleNamespace(),
            policy=None, resume=resume, display_data=False, play_sounds=False,
            dataset=SimpleNamespace(root=self.dataset.root, repo_id='offline/test', fps=2,
                video=False, video_encoding_batch_size=1, num_image_writer_processes=0,
                num_image_writer_threads_per_camera=0, rename_map={}, num_episodes=episodes,
                episode_time_s=1, reset_time_s=1, single_task='offline task', push_to_hub=False))

        def log_say(*args, **kwargs):
            self.calls.append(('say', args[0]))

        namespace = dict(
            logging=logging, time=self.clock, pformat=repr, asdict=vars,
            init_logging=lambda: None, make_robot_from_config=lambda cfg: self.robot,
            make_teleoperator_from_config=lambda cfg: self.teleop,
            make_teleop_robot_processors=lambda *args: (
                lambda pair: pair[0], lambda pair: {'x': pair[0]['x'] / 2}, lambda obs: obs),
            combine_feature_dicts=lambda *args: {},
            aggregate_pipeline_dataset_features=lambda **kwargs: {},
            create_initial_features=lambda **kwargs: {}, LeRobotDataset=DatasetFactory,
            sanity_check_dataset_name=lambda *args: None,
            sanity_check_dataset_robot_compatibility=lambda *args: None,
            init_keyboard_listener=lambda **kwargs: (None, self.events),
            VideoEncodingManager=Encoding, log_say=log_say, is_headless=lambda: True,
            busy_wait=self.clock.wait, Teleoperator=TeleopBase,
            build_dataset_frame=lambda features, value, prefix: {prefix: dict(value)},
            ACTION='action', OBS_STR='observation')
        self.ns = functions(source, namespace)
        old_loop = self.ns['record_loop']

        def tracked_loop(*args, **kwargs):
            if self.legacy:
                self.events.set_phase('record' if kwargs.get('dataset') is not None
                                      else ('reset' if self.clock_calls else 'warmup'))
            if kwargs.get('dataset') is None:
                return old_loop(*args, **kwargs)
            call_id = len(self.clock_calls) // 2
            self.clock_calls.append(('begin', call_id))
            interval = {'call_id': str(call_id), 'begin_ns': int(self.clock.now * 1e9),
                        'episode_index': self.dataset.num_episodes}
            self.clock_intervals.append(interval)
            try:
                return old_loop(*args, **kwargs)
            finally:
                self.clock_calls.append(('end', call_id))
                interval['end_ns'] = int(self.clock.now * 1e9)

        self.ns['record_loop'] = tracked_loop

    def key(self, key):
        self.events.press(key)
        self.events.release(key)

    def invoke(self):
        module = ModuleType('lerobot.robots.denso_robotiq.telemetry_writer')
        module.TelemetryWriter = lambda *args, **kwargs: self.writer
        with patch.dict(sys.modules, {module.__name__: module}), redirect_stdout(io.StringIO()):
            return self.ns['record'](self.cfg)


class RecordingFlowTests(unittest.TestCase):
    def setUp(self):
        for name in ('socket', 'create_connection'):
            guard = patch.object(socket, name, side_effect=AssertionError('No real network'))
            guard.start()
            self.addCleanup(guard.stop)
        guard = patch.object(subprocess, 'Popen', side_effect=AssertionError('No hardware subprocess'))
        guard.start()
        self.addCleanup(guard.stop)

    def run_case(self, scenario='normal', **kwargs):
        f = Fixture(scenario, **kwargs)
        f.invoke()
        self.assertTrue(f.writer.finished)
        self.assertIsNone(f.writer.error)
        self.assertIsNone(f.writer.current)
        self.assertEqual(f.calls.count(('robot.disconnect',)), 1)
        self.assertEqual(f.calls.count(('teleop.disconnect',)), 1)
        self.assertEqual(len(f.clock_calls), 2 * len(f.writer.attempts))
        for begin, end in zip(f.clock_calls[::2], f.clock_calls[1::2]):
            self.assertEqual(begin[0], 'begin')
            self.assertEqual(end, ('end', begin[1]))
        return f

    def test_q_during_record_discards_and_stops_without_reset(self):
        f = self.run_case('q_record', episodes=5)
        self.assertEqual(len(f.dataset.saved), 0)
        self.assertEqual(len(f.dataset.discarded), 1)
        self.assertEqual(f.dataset.discarded[0]['size'], 1)
        self.assertNotIn('reset', f.phases)
        self.assertEqual([a['outcome'] for a in f.writer.attempts], ['discarded'])
        self.assertEqual(f.writer.attempts[0]['reason'], 'discard_and_stop')

    def test_q_during_reset_discards_current_unsaved_episode(self):
        f = self.run_case('q_reset', episodes=5)
        self.assertEqual(len(f.dataset.saved), 0)
        self.assertEqual(len(f.dataset.discarded), 1)
        self.assertEqual(f.attempts, 1)

    def test_q_preserves_previously_saved_episode(self):
        f = self.run_case('q_second', episodes=5)
        self.assertEqual(len(f.dataset.saved), 1)
        self.assertEqual(len(f.dataset.discarded), 1)
        self.assertEqual(f.dataset.saved[0]['episode_index'], 0)
        self.assertEqual(f.dataset.discarded[0]['episode_index'], 1)

    def test_esc_saves_partial_episode_and_skips_reset(self):
        f = self.run_case('esc_record', episodes=5)
        self.assertEqual(len(f.dataset.saved), 1)
        self.assertEqual(f.dataset.saved[0]['size'], 1)
        self.assertEqual(len(f.dataset.discarded), 0)
        self.assertNotIn('reset', f.phases)

    def test_esc_during_reset_saves_current_and_stops(self):
        f = self.run_case('esc_reset', episodes=5)
        self.assertEqual(len(f.dataset.saved), 1)
        self.assertEqual(f.attempts, 1)

    def test_left_discards_and_retries_same_index(self):
        f = self.run_case('left_retry', episodes=1)
        self.assertEqual([a['episode'] for a in f.writer.attempts], [0, 0])
        self.assertEqual([a['outcome'] for a in f.writer.attempts], ['discarded', 'saved'])
        self.assertEqual(f.writer.attempts[0]['reason'], 'rerecord')
        self.assertEqual(len(f.dataset.saved), 1)

    def test_esc_after_left_has_explicit_save_and_stop_semantics(self):
        f = self.run_case('left_esc', episodes=5)
        self.assertEqual(len(f.dataset.saved), 1)
        self.assertEqual(len(f.dataset.discarded), 0)
        self.assertEqual(f.attempts, 1)

    def test_q_is_latched_before_save_boundary_regardless_of_esc_order(self):
        for scenario in ('q_then_esc', 'esc_then_q'):
            with self.subTest(scenario=scenario):
                f = self.run_case(scenario)
                self.assertEqual(len(f.dataset.saved), 0)
                self.assertEqual(len(f.dataset.discarded), 1)

    def test_q_during_save_keeps_committed_episode_and_stops_future(self):
        f = self.run_case('q_encoding', episodes=5)
        self.assertEqual(len(f.dataset.saved), 1)
        self.assertEqual(len(f.dataset.discarded), 0)
        self.assertEqual(f.attempts, 1)

    def test_late_stop_does_not_turn_frozen_discard_into_save(self):
        for scenario in ('q_after_retry_commit', 'esc_after_retry_commit'):
            with self.subTest(scenario=scenario):
                f = self.run_case(scenario, episodes=5)
                self.assertEqual(len(f.dataset.saved), 0)
                self.assertEqual(len(f.dataset.discarded), 1)
                self.assertEqual(f.attempts, 1)

    def test_warmup_terminal_requests_create_no_attempt_or_frame(self):
        for scenario in ('q_warmup', 'esc_warmup'):
            with self.subTest(scenario=scenario):
                f = self.run_case(scenario, episodes=5)
                self.assertEqual(f.dataset.saved, [])
                self.assertEqual(f.dataset.discarded, [])
                self.assertEqual(f.writer.attempts, [])
                self.assertFalse(any(c[0] == 'robot.send' for c in f.calls))

    def test_right_during_encoding_does_not_shorten_next_episode(self):
        f = self.run_case('arrows_encoding', episodes=2)
        self.assertEqual([s['size'] for s in f.dataset.saved], [2, 2])
        self.assertEqual(len(f.dataset.discarded), 0)

    def test_right_during_reset_is_ignored_but_enter_ends_reset(self):
        ignored = self.run_case('right_reset', episodes=2)
        ended = self.run_case('enter_reset', episodes=2)
        count = lambda f: sum(c == ('robot.observation', 'reset') for c in f.calls)
        self.assertGreater(count(ignored), 0)
        self.assertEqual(count(ended), 0)
        self.assertEqual([s['size'] for s in ignored.dataset.saved], [2, 2])
        self.assertEqual(ignored.dataset.saved, ended.dataset.saved)

    def test_zero_frame_terminal_requests_discard_instead_of_invalid_save(self):
        for scenario in ('q_zero', 'esc_zero'):
            with self.subTest(scenario=scenario):
                f = self.run_case(scenario)
                self.assertEqual(len(f.dataset.saved), 0)
                self.assertEqual(len(f.dataset.discarded), 1)
                self.assertEqual(f.dataset.discarded[0]['size'], 0)
                self.assertEqual(f.writer.attempts[0]['outcome'], 'discarded')
                self.assertEqual(f.writer.attempts[0]['reason'],
                                 'discard_and_stop' if scenario == 'q_zero' else 'empty_episode')

    def test_resume_zero_frame_stop_does_not_clear_missing_episode_buffer(self):
        for scenario in ('q_resume_zero', 'esc_resume_zero'):
            with self.subTest(scenario=scenario):
                f = self.run_case(scenario)
                self.assertEqual(f.dataset.num_episodes, 7)
                self.assertEqual(f.dataset.saved, [])
                self.assertEqual(f.dataset.discarded, [])
                self.assertEqual(f.writer.attempts[0]['episode'], 7)
                self.assertEqual(f.writer.attempts[0]['outcome'], 'discarded')

    def test_real_sidecar_files_complete_and_reasons_match_decisions(self):
        for scenario in ('q_record', 'q_reset', 'q_zero', 'esc_zero', 'q_resume_zero',
                         'esc_record', 'q_second', 'left_retry', 'q_encoding'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory(prefix='record-flow-') as tmp:
                f = Fixture(scenario, episodes=2, real_writer_root=tmp)
                try:
                    f.invoke()
                finally:
                    if not f.writer.closed:
                        f.writer.finish(error=RuntimeError('offline test cleanup'))
                self.assertTrue(f.writer.closed)
                self.assertIsNone(f.writer.failure)
                data = f.writer.path.read_bytes()
                marker = json.loads(f.writer.path.with_name('completion.json').read_text())
                self.assertEqual(marker['log_sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(marker['saved_episodes'], len(f.dataset.saved))
                rows = [json.loads(line) for line in data.splitlines()]
                frames = [r for r in rows if r['event'] == 'frame']
                self.assertEqual(marker['frame_records'], len(frames))
                ends = [r for r in rows if r['event'] in ('episode_saved', 'episode_discarded')]
                starts = [r for r in rows if r['event'] == 'episode_start']
                self.assertEqual(len(ends), len(starts))
                self.assertEqual(len({r['episode_attempt_id'] for r in starts}), len(starts))
                self.assertEqual(sum(r['event'] == 'episode_saved' for r in ends), len(f.dataset.saved))
                for ending in ends:
                    self.assertEqual(ending['frame_count'], sum(
                        r['episode_attempt_id'] == ending['episode_attempt_id'] for r in frames))
                if scenario in ('q_record', 'q_reset', 'q_zero', 'q_resume_zero', 'q_second'):
                    self.assertEqual(ends[-1]['reason'], 'discard_and_stop')
                elif scenario == 'esc_zero':
                    self.assertEqual(ends[-1]['reason'], 'empty_episode')
                elif scenario == 'left_retry':
                    self.assertEqual(ends[0]['reason'], 'rerecord')

    def test_real_clock_parser_associates_saved_discarded_and_empty_attempts(self):
        clock_dir = PROJECT / 'tools/clock_calibration'
        loaded = {}
        for name in ('clock_model', 'clock_protocol', 'clock_alignment'):
            spec = importlib.util.spec_from_file_location(name, clock_dir / (name + '.py'))
            module = importlib.util.module_from_spec(spec)
            loaded[name] = module
            with patch.dict(sys.modules, loaded):
                spec.loader.exec_module(module)
        alignment = loaded['clock_alignment']
        for scenario in ('q_record', 'q_second', 'q_zero', 'esc_zero', 'q_resume_zero',
                         'left_retry', 'esc_record', 'q_encoding'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory(prefix='record-association-') as tmp:
                f = Fixture(scenario, episodes=2, real_writer_root=tmp)
                try:
                    f.invoke()
                finally:
                    if not f.writer.closed:
                        f.writer.finish(error=RuntimeError('offline test cleanup'))
                run_id, attempts = alignment.inspect_telemetry(f.writer.path)
                calls = [{'call_id': i['call_id'], 'local_ns': i['begin_ns'],
                          'episode_index': i['episode_index'], 'telemetry_run_id': run_id}
                         for i in f.clock_intervals]
                ends = {i['call_id']: {'local_ns': i['end_ns'], 'loop_failed': False}
                        for i in f.clock_intervals}
                associated = alignment.associate(calls, ends, run_id, attempts)
                self.assertEqual(len(associated), len(f.clock_intervals))
                self.assertTrue(all(a['outcome'] in ('saved', 'discarded') for a in associated.values()))
                self.assertEqual(sum(a['count'] for a in associated.values() if a['outcome'] == 'saved'),
                                 sum(s['size'] for s in f.dataset.saved))
                self.assertEqual(sum(a['outcome'] == 'saved' for a in associated.values()),
                                 len(f.dataset.saved))

    def test_normal_observe_action_send_feedback_save_order_and_labels(self):
        f = self.run_case(episodes=1)
        calls = f.calls
        first = calls.index(('robot.observation', 'record'))
        self.assertEqual([c[0] for c in calls[first:first+5]],
                         ['robot.observation', 'teleop.action', 'robot.send', 'teleop.feedback', 'dataset.add'])
        self.assertEqual(calls[first+2][1], '{"x": 5.0}')
        for buffer in f.dataset.saved:
            for frame in buffer['frames']:
                self.assertEqual(frame, {'observation': {'state': 4.0},
                                         'action': {'x': 10.0}, 'task': 'offline task'})
        for attempt in f.writer.attempts:
            for count, telemetry, label, sent in attempt['frames']:
                self.assertEqual(label, {'action': {'x': 10.0}})
                self.assertEqual(sent, {'x': 5.0})

    def test_original_exceptions_are_not_swallowed_and_telemetry_aborts(self):
        for scenario in ('control_error', 'add_error', 'save_error'):
            with self.subTest(scenario=scenario):
                f = Fixture(scenario)
                with self.assertRaises(ValueError) as raised:
                    f.invoke()
                self.assertIs(raised.exception, f.error)
                self.assertTrue(f.writer.finished)
                self.assertIs(f.writer.error, f.error)
                self.assertEqual(len(f.dataset.saved), 0)

    def test_normal_control_trace_matches_previous_recorder(self):
        if not BASELINE_SOURCE.is_file():
            self.skipTest('Set RECORDING_BASELINE_SOURCE for old/new trace comparison')
        original = Fixture(episodes=2, source=BASELINE_SOURCE)
        changed = Fixture(episodes=2)
        original.invoke()
        changed.invoke()
        kinds = {'robot.connect', 'robot.disconnect', 'robot.observation', 'robot.send',
                 'teleop.connect', 'teleop.disconnect', 'teleop.action', 'teleop.feedback',
                 'dataset.add', 'dataset.save', 'dataset.discard'}
        self.assertEqual([c for c in original.calls if c[0] in kinds],
                         [c for c in changed.calls if c[0] in kinds])
        self.assertEqual(original.dataset.saved, changed.dataset.saved)
        self.assertEqual(original.writer.attempts, changed.writer.attempts)


if __name__ == '__main__':
    unittest.main()
