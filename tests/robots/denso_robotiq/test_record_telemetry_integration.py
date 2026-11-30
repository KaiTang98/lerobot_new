"""Execute actual recorder function bodies with fake devices and dataset storage.

Imports no live recorder/device packages. Uses the reviewed robot-class fixture
from step 3, a fake clock, and temporary files. Optional --baseline-source checks
old/new command traces and main dataset labels. --real-dataset-smoke exercises
the installed LeRobot dataset/video stack on synthetic frames, without devices.
"""
import argparse
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
import logging
from pathlib import Path
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RECORDER = PROJECT/'src/lerobot/scripts/lerobot_record.py'
BASELINE = None


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helpers = load_file('_record_device_fixture', HERE/'test_robot_record_telemetry.py')
file_tests = load_file('_record_file_fixture', HERE/'test_telemetry_writer.py')
writer = file_tests.writer


def recorder_functions(path, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('record','record_loop')]
    for n in selected:
        n.decorator_list = []  # Framework wrappers are outside this offline harness.
    module = ast.Module(body=ast.parse('from __future__ import annotations').body+selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace


class LoopClock:
    def __init__(self): self.now = 0.
    def perf_counter(self): return self.now
    def sleep(self, delay): self.now += max(0., delay)
    def wait(self, delay): self.now += max(.001, delay)+1e-7


class Dataset:
    def __init__(self, root, calls, fps, start_episode=0):
        self.root, self.calls, self.fps = root, calls, fps
        self.root.mkdir(parents=True)
        self.num_episodes = start_episode
        self.features = {}
        self.saved, self.discarded = [], []
        self.add_error = self.save_error = None
        self.episode_buffer = self.empty()

    def empty(self):
        return dict(episode_index=self.num_episodes, size=0, frame_index=[], timestamp=[], frames=[])

    def add_frame(self, frame):
        self.calls.append(('dataset.add_frame',))
        if self.add_error: raise self.add_error
        b = self.episode_buffer
        i = b['size']; b['frame_index'].append(i); b['timestamp'].append(i/self.fps)
        b['frames'].append(deepcopy(frame)); b['size'] += 1

    def clear_episode_buffer(self):
        self.calls.append(('dataset.clear_episode_buffer',))
        self.discarded.append(deepcopy(self.episode_buffer))
        self.episode_buffer = self.empty()

    def save_episode(self):
        self.calls.append(('dataset.save_episode',))
        if self.save_error: raise self.save_error
        self.saved.append(deepcopy(self.episode_buffer)); self.num_episodes += 1
        self.episode_buffer = self.empty()

    def start_image_writer(self, **kwargs): pass


def environment(root, enabled=True, scenario='success', source=RECORDER, episodes=1, fps=2):
    f = helpers.fixture(connect=False, cameras=False)
    f.robot.config.record_telemetry = enabled
    f.loop_clock = LoopClock()
    tree = ast.parse(source.read_text(encoding='utf-8'))
    recording_keys = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == 'init_keyboard_listener'
        and any(kw.arg == 'recording' and isinstance(kw.value, ast.Constant)
                and kw.value.value is True for kw in node.keywords)
        for node in ast.walk(tree)
    )
    if recording_keys:
        event_module = load_file('_recording_events_fixture', PROJECT/'src/lerobot/utils/recording_events.py')
        f.events = event_module.RecordingEvents()
    else:
        f.events = dict(exit_early=False, stop_recording=False, rerecord_episode=False)
    f.dataset = Dataset(root, f.calls, fps, start_episode=7 if scenario=='resume' else 0)
    f.writers, f.getter_calls, f.attempts = [], 0, 0
    f.phase = 'warmup'; f.formal_actions = 0
    f.original_error = None
    original_getter = f.robot.get_record_telemetry
    def getter():
        f.getter_calls += 1
        if scenario=='getter_error': raise ValueError('injected getter error')
        return original_getter()
    f.robot.get_record_telemetry = getter

    class TeleopBase: pass
    class Teleop(TeleopBase):
        def connect(self): f.calls.append(('teleop.connect',))
        def disconnect(self): f.calls.append(('teleop.disconnect',))
        def get_action(self):
            f.calls.append(('teleop.get_action',))
            if f.phase=='record':
                f.formal_actions += 1
                if scenario in ('early','rerecord') and f.attempts==1 and f.formal_actions==1:
                    f.events['exit_early'] = True
                    f.events['stop_recording' if scenario=='early' else 'rerecord_episode'] = True
                if scenario=='discard_stop' and f.attempts==1 and f.formal_actions==1:
                    f.events.press('q')
                if scenario=='discard_stop_after_saved' and f.attempts==2 and f.formal_actions==1:
                    f.events.press('q')
                if scenario=='interrupt' and f.formal_actions==2:
                    f.original_error = KeyboardInterrupt('injected interrupt'); raise f.original_error
                if scenario=='control_error' and f.formal_actions==2:
                    f.original_error = ValueError('injected control error'); raise f.original_error
            return helpers.action(f)
        def send_feedback(self, obs): f.calls.append(('teleop.send_feedback',))

    class DatasetFactory:
        def __new__(cls, *args, **kwargs): return f.dataset
        @staticmethod
        def create(*args, **kwargs): return f.dataset

    class Encoding:
        def __init__(self, ds): pass
        def __enter__(self): f.calls.append(('encoding.enter',))
        def __exit__(self, kind, value, trace):
            f.calls.append(('encoding.exit',))
            if scenario=='encoding_error' and kind is None:
                f.original_error = RuntimeError('injected video finalization error'); raise f.original_error

    f.cfg = SimpleNamespace(robot=f.robot.config, teleop=SimpleNamespace(), policy=None,
        display_data=False, play_sounds=False, resume=scenario=='resume',
        dataset=SimpleNamespace(repo_id='offline/record_test', root=root, fps=fps, video=False,
            video_encoding_batch_size=1, num_image_writer_threads_per_camera=1, num_image_writer_processes=0,
            single_task='pick and place', num_episodes=episodes, episode_time_s=1., reset_time_s=.5,
            push_to_hub=False, rename_map={}))
    def action_processor(pair):
        # Deliberately differ from the training label to verify both are kept.
        a = dict(pair[0]); a['deltapose_l_x'] /= 2
        return a
    def build_frame(features, value, prefix):
        if prefix=='action': return {'action': [float(value[k]) for k in helpers.core.ACTION_KEYS]}
        return {'observation.state': [float(value[k]) for k in f.robot.observation_features]}

    ns = dict(time=f.loop_clock, logging=logging, pformat=repr, asdict=vars,
        init_logging=lambda:None, make_robot_from_config=lambda cfg:f.robot,
        make_teleoperator_from_config=lambda cfg:Teleop(),
        make_teleop_robot_processors=lambda *args:(lambda pair:pair[0], action_processor, lambda x:x),
        combine_feature_dicts=lambda *args:{}, aggregate_pipeline_dataset_features=lambda **kwargs:{},
        create_initial_features=lambda **kwargs:{}, LeRobotDataset=DatasetFactory,
        sanity_check_dataset_name=lambda *args:None, sanity_check_dataset_robot_compatibility=lambda *args:None,
        VideoEncodingManager=Encoding, init_keyboard_listener=lambda **kwargs:(None,f.events),
        log_say=lambda *args,**kwargs:None, is_headless=lambda:True, busy_wait=f.loop_clock.wait,
        Teleoperator=TeleopBase, build_dataset_frame=build_frame, ACTION='action', OBS_STR='observation')
    f.ns = recorder_functions(source, ns)
    loop = ns['record_loop']
    def track_loop(*args, **kwargs):
        f.phase = 'record' if kwargs.get('dataset') is not None else 'other'
        if f.phase=='record':
            f.attempts += 1; f.formal_actions = 0
            if scenario=='empty_then_success' and f.attempts==1:
                f.events.press('right')
                f.events.release('right')
            if scenario=='empty_discard_stop' and f.attempts==1:
                f.events.press('q')
            if scenario=='add_error':
                f.original_error = ValueError('injected add_frame error'); f.dataset.add_error=f.original_error
            if scenario=='save_error':
                f.original_error = ValueError('injected save_episode error'); f.dataset.save_error=f.original_error
            if scenario=='writer_error' and f.writers:
                f.writers[0]._file=file_tests.BrokenFile(f.writers[0]._file, 'write')
        return loop(*args, **kwargs)
    ns['record_loop'] = track_loop
    f.dependencies = {}
    for key in ['lerobot','lerobot.robots','lerobot.robots.denso_robotiq']:
        m = ModuleType(key); m.__path__=[]; f.dependencies[key]=m
    m = ModuleType('lerobot.robots.denso_robotiq.telemetry_writer')
    def make_writer(*args):
        w = writer.TelemetryWriter(*args); f.writers.append(w); return w
    m.TelemetryWriter = make_writer; f.dependencies[m.__name__] = m
    return f


def invoke(f):
    with patch.object(helpers.robot_module, 'time', f.clock), \
            patch.dict(sys.modules, f.dependencies), redirect_stdout(io.StringIO()):
        return f.ns['record'](f.cfg)


class RecorderIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='telemetry-record-test-')
        self.addCleanup(temp.cleanup); self.root = Path(temp.name); self.count=0
        for name in ('socket','create_connection'):
            p=patch.object(socket,name,side_effect=AssertionError('No real sockets'))
            p.start(); self.addCleanup(p.stop)

    def fixture(self, **kwargs):
        self.count+=1
        return environment(self.root/str(self.count), **kwargs)

    def assert_observation_clock(self, data):
        origins = {r['episode_attempt_id']: r for r in data if r['event']=='episode_time_origin'}
        groups = {}
        for row in data:
            if row['event'] != 'frame': continue
            attempt = row['episode_attempt_id']
            groups.setdefault(attempt, []).append(row)
            origin = origins[attempt]
            obs_time = row['telemetry']['observation']['read_end_ns']
            self.assertEqual(row['observation_time_ns'], obs_time)
            self.assertEqual(row['observation_time_s'], (obs_time-origin['episode_origin_ns'])/1e9)
            self.assertEqual(row['episode_index'], origin['episode_index'])
        self.assertEqual(set(origins), set(groups))
        self.assertEqual(len(origins), sum(r['event']=='episode_time_origin' for r in data))
        for attempt, frames in groups.items():
            self.assertEqual(frames[0]['observation_time_s'], 0.)
            self.assertEqual(origins[attempt]['observation_id'],
                             frames[0]['telemetry']['observation']['observation_id'])
            self.assertLess(data.index(origins[attempt]), data.index(frames[0]))

    def test_complete_run_frame_labels_and_actual_actions(self):
        f=self.fixture(episodes=2); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        self.assert_observation_clock(data)
        frames=[r for r in data if r['event']=='frame']
        self.assertEqual(len(frames),sum(b['size'] for b in f.dataset.saved))
        self.assertEqual(f.getter_calls,len(frames))
        for row in frames:
            saved=f.dataset.saved[row['episode_index']]
            self.assertEqual(row['dataset_action']['action'],saved['frames'][row['frame_index']]['action'])
            self.assertEqual(row['dataset_timestamp_s'],saved['timestamp'][row['frame_index']])
            self.assertEqual(row['dataset_action']['action'][0],10.)
            self.assertEqual(row['sent_action']['deltapose_l_x'],5.)
            self.assertEqual(row['telemetry']['action']['packet']['sm_A']['action'][0],5.)
            self.assertEqual(row['telemetry']['observation']['transport']['raw_packet'],helpers.raw_packet())
        self.assertEqual([r['phase'] for r in data if r['event']=='phase_start'],['warmup','reset'])
        self.assertEqual(sum(c[0]=='transport.connect' for c in f.calls),1)
        self.assertEqual(sum(c[0]=='transport.close' for c in f.calls),1)

    def test_rerecord_same_episode_uses_different_attempt(self):
        f=self.fixture(scenario='rerecord'); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        self.assert_observation_clock(data)
        starts=[r for r in data if r['event']=='episode_start']
        self.assertEqual([r['episode_index'] for r in starts],[0,0])
        self.assertNotEqual(starts[0]['episode_attempt_id'],starts[1]['episode_attempt_id'])
        self.assertEqual(sum(r['event']=='episode_discarded' for r in data),1)
        self.assertEqual(sum(r['event']=='episode_saved' for r in data),1)
        self.assertEqual(len(f.dataset.saved),1)

    def test_early_stop_saves_only_actual_partial_episode(self):
        f=self.fixture(scenario='early',episodes=3); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        self.assert_observation_clock(data)
        self.assertEqual(len(f.dataset.saved),1)
        self.assertEqual(f.dataset.saved[0]['size'],1)
        self.assertEqual(sum(r['event']=='frame' for r in data),1)

    def test_resume_uses_real_episode_index_not_zero(self):
        f=self.fixture(scenario='resume'); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        self.assert_observation_clock(data)
        self.assertEqual({r['episode_index'] for r in data if r['event']=='frame'}, {7})

    def test_discard_stop_has_real_writer_reason_and_no_saved_episode(self):
        f=self.fixture(scenario='discard_stop',episodes=3); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        discarded=[r for r in data if r['event']=='episode_discarded']
        self.assertEqual(len(f.dataset.saved),0)
        self.assertEqual(len(discarded),1)
        self.assertEqual(discarded[0]['reason'],'discard_and_stop')
        self.assertEqual(discarded[0]['frame_count'],1)
        self.assertFalse(any(r['event']=='episode_saved' for r in data))
        self.assertEqual(sum(c[0]=='transport.close' for c in f.calls),1)

    def test_discard_stop_preserves_previously_saved_episode(self):
        f=self.fixture(scenario='discard_stop_after_saved',episodes=3); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        self.assertEqual(len(f.dataset.saved),1)
        saved=[r for r in data if r['event']=='episode_saved']
        discarded=[r for r in data if r['event']=='episode_discarded']
        self.assertEqual([r['episode_index'] for r in saved],[0])
        self.assertEqual([r['episode_index'] for r in discarded],[1])
        self.assertEqual(discarded[0]['reason'],'discard_and_stop')
        self.assertEqual(f.attempts,2)

    def test_empty_capture_is_discarded_with_reason_then_retried(self):
        f=self.fixture(scenario='empty_then_success'); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        discarded=[r for r in data if r['event']=='episode_discarded']
        self.assertEqual(len(discarded),1)
        self.assertEqual(discarded[0]['reason'],'empty_episode')
        self.assertEqual(discarded[0]['frame_count'],0)
        self.assertEqual(len(f.dataset.saved),1)
        self.assertEqual(f.dataset.saved[0]['episode_index'],0)
        self.assertEqual(f.attempts,2)

    def test_q_before_first_capture_frame_is_discarded_and_complete(self):
        f=self.fixture(scenario='empty_discard_stop'); invoke(f)
        data=file_tests.read_complete(f.writers[0].path)
        discarded=[r for r in data if r['event']=='episode_discarded']
        self.assertEqual(len(discarded),1)
        self.assertEqual(discarded[0]['reason'],'discard_and_stop')
        self.assertEqual(discarded[0]['frame_count'],0)
        self.assertEqual(f.dataset.saved,[])
        self.assertEqual(f.attempts,1)
        self.assertFalse(any(r['event']=='episode_time_origin' for r in data))

    def test_disabled_creates_no_files_and_calls_no_getter(self):
        f=self.fixture(enabled=False); invoke(f)
        self.assertEqual(f.writers,[]); self.assertEqual(f.getter_calls,0)
        self.assertFalse((f.dataset.root/'telemetry').exists())

    def test_other_robot_missing_setting_keeps_old_path(self):
        f=self.fixture(enabled=False)
        del f.cfg.robot.record_telemetry
        f.robot.name='another_robot'
        invoke(f)
        self.assertEqual(f.getter_calls,0); self.assertEqual(f.writers,[])

    def test_initial_file_failure_before_device_connection(self):
        f=self.fixture(); (f.dataset.root/'telemetry').write_text('keep')
        with self.assertRaises(OSError): invoke(f)
        self.assertFalse(any(c[0].endswith('connect') for c in f.calls))
        self.assertEqual((f.dataset.root/'telemetry').read_text(),'keep')

    def test_runtime_writer_or_getter_failure_defers_error_until_after_disconnect(self):
        for scenario in ['writer_error','getter_error']:
            with self.subTest(scenario=scenario):
                f=self.fixture(scenario=scenario)
                with self.assertRaises(writer.TelemetryRecordingError): invoke(f)
                self.assertEqual(len(f.dataset.saved),1)
                self.assertIn(('transport.close',),f.calls)
                self.assertIn(('teleop.disconnect',),f.calls)
                self.assertFalse(f.writers[0].path.with_name('completion.json').exists())

    def test_original_control_dataset_and_encoding_exceptions_preserved(self):
        for scenario in ['interrupt','control_error','add_error','save_error','encoding_error']:
            with self.subTest(scenario=scenario):
                f=self.fixture(scenario=scenario)
                with self.assertRaises((ValueError,RuntimeError,KeyboardInterrupt)) as error: invoke(f)
                self.assertIs(error.exception,f.original_error)
                data=file_tests.rows(f.writers[0].path)
                self.assertEqual(data[-1]['event'],'run_aborted')
                self.assertFalse(f.writers[0].path.with_name('completion.json').exists())
                if scenario in ('save_error','add_error'):
                    self.assertFalse(any(r['event']=='episode_saved' for r in data))
                if scenario=='add_error':
                    self.assertFalse(any(r['event']=='frame' for r in data))
                    self.assertFalse(any(r['event']=='episode_time_origin' for r in data))

    def test_no_new_control_commands_or_main_label_changes_against_baseline(self):
        if BASELINE is None: self.skipTest('Use --baseline-source for old/new recorder comparison')
        for scenario in ['success','rerecord','early','control_error','add_error','save_error','interrupt']:
            with self.subTest(scenario=scenario):
                baseline=self.fixture(enabled=False,scenario=scenario,source=BASELINE)
                changed=self.fixture(enabled=True,scenario=scenario)
                outcomes=[]
                for f in [baseline,changed]:
                    try: invoke(f); outcomes.append(None)
                    except BaseException as e: outcomes.append((type(e).__name__,str(e)))
                self.assertEqual(outcomes[0],outcomes[1])
                self.assertEqual(baseline.calls,changed.calls)
                self.assertEqual(baseline.dataset.saved,changed.dataset.saved)
                self.assertEqual(baseline.dataset.discarded,changed.dataset.discarded)


def real_dataset_smoke(output):
    """Synthetic 24-state/4-action + RGB video, fresh output directory only."""
    import numpy as np
    sys.path.insert(0,str(PROJECT/'src'))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root=output/'dataset'
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    ds=LeRobotDataset.create('offline/telemetry_step4',30,root=root,robot_type='denso_robotiq',
        features={'observation.state':{'dtype':'float32','shape':(24,),'names':[f's{i}' for i in range(24)]},
                  'action':{'dtype':'float32','shape':(4,),'names':['x','y','z','gripper']},
                  'observation.images.wrist':{'dtype':'video','shape':(64,64,3),
                                              'names':['height','width','channels']}},
        use_videos=True, image_writer_processes=0, image_writer_threads=0)
    w=writer.TelemetryWriter(root,ds.repo_id,30)
    w.begin_episode(0)
    for i in range(6):
        state=np.arange(24,dtype=np.float32)+i
        a=np.array([i,i+1,i+2,i%2],dtype=np.float32)
        rgb=np.full((64,64,3),i*35,dtype=np.uint8)
        ds.add_frame({'observation.state':state,'action':a,'observation.images.wrist':rgb,'task':'synthetic test'})
        w.frame_added(ds.episode_buffer,file_tests.record(i+1),{'action':a},{'x':float(i)})
    w.check_episode_buffer(ds.episode_buffer); ds.save_episode(); ds.finalize(); w.episode_saved(); w.finish()
    loaded=LeRobotDataset('offline/telemetry_step4',root=root,video_backend='pyav')
    data=file_tests.read_complete(w.path)
    assert loaded.num_frames==6 and loaded.num_episodes==1
    for i in range(6):
        frame=loaded[i]
        np.testing.assert_allclose(frame['observation.state'].numpy(),np.arange(24)+i)
        np.testing.assert_allclose(frame['action'].numpy(),[i,i+1,i+2,i%2])
        assert tuple(frame['observation.images.wrist'].shape)==(3,64,64)
    report={'frames':6,'episodes':1,'state_shape':[24],'action_shape':[4],
            'decoded_rgb_shape':[3,64,64],'video_backend':'pyav',
            'telemetry_frames':sum(r['event']=='frame' for r in data),'path':str(root)}
    (output/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--baseline-source',type=Path)
    parser.add_argument('--real-dataset-smoke',type=Path)
    args,rest=parser.parse_known_args(); BASELINE=args.baseline_source
    if args.real_dataset_smoke:
        real_dataset_smoke(args.real_dataset_smoke)
    else:
        unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
