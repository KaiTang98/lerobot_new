"""No-hardware tests for batch options and the unchanged native loop boundary."""
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = load('batch_launcher_under_test', 'start_record.py')
feedback = load('batch_feedback_under_test', 'record_feedback.py')


def deny_hardware(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind', 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('No-hardware test attempted external access: ' + event)


sys.addaudithook(deny_hardware)


@dataclass
class Dataset:
    num_episodes: int = 1
    reset_time_s: float = 0
    episode_time_s: float = 60
    root: object = None
    push_to_hub: bool = False


@dataclass
class Robot:
    type: str = 'denso_robotiq'
    hardware_enabled: bool = True
    gripper_speed: int = 50
    gripper_force: int = 50
    diagnostics_path: object = None
    cameras: dict = field(default_factory=dict)


@dataclass
class Teleop:
    type: str = 'bi_quest_haptics'


@dataclass
class Config:
    dataset: Dataset = field(default_factory=Dataset)
    robot: Robot = field(default_factory=Robot)
    teleop: Teleop = field(default_factory=Teleop)
    policy: object = None
    resume: bool = False
    play_sounds: bool = False


class OptionTests(unittest.TestCase):
    def test_single_default_unchanged(self):
        cfg = Config()
        options = launcher.apply_batch_options(cfg)
        self.assertEqual((cfg.dataset.num_episodes, cfg.dataset.reset_time_s), (1, 0))
        self.assertFalse(options['multi_episode_reset_default_applied'])

    def test_multi_default_and_request_are_distinct(self):
        cfg = Config()
        options = launcher.apply_batch_options(cfg, 5)
        self.assertEqual((cfg.dataset.num_episodes, cfg.dataset.reset_time_s), (5, 30))
        self.assertEqual(options, dict(episodes=5, reset_time_s=None,
                                      multi_episode_reset_default_applied=True))

    def test_existing_nonzero_reset_is_preserved(self):
        cfg = Config(dataset=Dataset(num_episodes=3, reset_time_s=45))
        options = launcher.apply_batch_options(cfg)
        self.assertEqual(cfg.dataset.reset_time_s, 45)
        self.assertFalse(options['multi_episode_reset_default_applied'])

    def test_explicit_reset_overrides_default(self):
        cfg = Config()
        launcher.apply_batch_options(cfg, 50, 60)
        self.assertEqual((cfg.dataset.num_episodes, cfg.dataset.reset_time_s), (50, 60))

    def test_explicit_zero_remains_explicit_for_clock_validation(self):
        cfg = Config()
        options = launcher.apply_batch_options(cfg, 5, 0)
        self.assertEqual(cfg.dataset.reset_time_s, 0)
        self.assertFalse(options['multi_episode_reset_default_applied'])

    def test_invalid_counts_fail_without_mutating_config(self):
        for count in (0, -1, 51, True, 1.5, '5'):
            with self.subTest(count=count):
                cfg = Config()
                with self.assertRaises(ValueError): launcher.apply_batch_options(cfg, count)
                self.assertEqual(cfg, Config())

    def test_invalid_reset_fails_without_mutating_config(self):
        for reset in (-1, 601, float('nan'), float('inf'), True, '30'):
            with self.subTest(reset=reset):
                cfg = Config()
                with self.assertRaises(ValueError): launcher.apply_batch_options(cfg, 5, reset)
                self.assertEqual(cfg, Config())

    def test_yaml_values_also_validated(self):
        for cfg in (Config(dataset=Dataset(num_episodes=51)),
                    Config(dataset=Dataset(reset_time_s=float('inf')))):
            with self.assertRaises(ValueError): launcher.apply_batch_options(cfg)


class MainCheckTests(unittest.TestCase):
    def test_effective_snapshot_has_overrides_before_check(self):
        cfg, calls = Config(), []
        fake_record = types.ModuleType('lerobot.scripts.lerobot_record')
        fake_record.RecordConfig = object
        fake_draccus = types.ModuleType('draccus')
        fake_draccus.parse = lambda *a, **kw: cfg
        names = ('lerobot', 'lerobot.robots', 'lerobot.robots.denso_robotiq',
                 'lerobot.robots.denso_robotiq.quest_processor', 'lerobot.scripts')
        modules = {name: types.ModuleType(name) for name in names}
        modules['lerobot.robots.denso_robotiq'].register = lambda: calls.append('register')
        modules['lerobot.robots.denso_robotiq.quest_processor'].make_processors = (
            lambda robot, teleop: calls.append('processors'))
        modules['lerobot.scripts'].lerobot_record = fake_record
        modules.update({'draccus': fake_draccus, 'record_feedback': feedback,
                        'lerobot.scripts.lerobot_record': fake_record})
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base/'config.yaml'
            source.write_text('dataset: {}\n', encoding='utf-8')
            argv = ['start_record.py', '--config', str(source), '--episodes', '5',
                    '--reset-time-s', '45', '--check']
            with patch.dict(sys.modules, modules), patch.object(sys, 'argv', argv), \
                 patch.object(sys, 'path', list(sys.path)), patch.object(launcher, 'HERE', base), \
                 patch.object(launcher, 'snapshot_code', lambda p: calls.append('snapshot')), \
                 patch.object(launcher, 'invoke_record', side_effect=AssertionError('Devices forbidden')), \
                 redirect_stdout(io.StringIO()):
                launcher.main()
            run, = (base/'checks').iterdir()
            effective = json.loads((run/'effective_config.json').read_text(encoding='utf-8'))
            started = json.loads((run/'started.json').read_text(encoding='utf-8'))
            result = json.loads((run/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(effective['dataset']['num_episodes'], 5)
            self.assertEqual(effective['dataset']['reset_time_s'], 45)
            self.assertEqual(started['launch_overrides']['episodes'], 5)
            self.assertEqual(started['launch_overrides']['reset_time_s'], 45)
            self.assertEqual(result['status'], 'check_passed')
            self.assertEqual(calls, ['register', 'snapshot', 'processors'])
            self.assertEqual(source.read_text(), 'dataset: {}\n')


class FeedbackBatchTests(unittest.TestCase):
    def run_batch(self, fail_clock=False, interrupt=False, count=5):
        trace, phases = [], []
        clock = types.SimpleNamespace(failures=[])
        def warmup(): phases.append(('warmup',))
        def begin(dataset, telemetry):
            phases.append(('begin', dataset.num_episodes))
            if fail_clock: raise OSError('metadata worker unavailable')
            return 'call-%d' % dataset.num_episodes
        def end(call, failed=False): phases.append(('end', call, failed))
        clock.warmup, clock.begin, clock.end = warmup, begin, end
        def old_loop(**kwargs):
            dataset = kwargs.get('dataset')
            value = None if dataset is None else dataset.num_episodes
            trace.append(('native_loop', value))
            if interrupt and value == 1: raise KeyboardInterrupt()
            return value
        old_say = lambda *a, **kw: None
        module = types.SimpleNamespace(record_loop=old_loop, log_say=old_say)
        def invoke(module, cfg, processors):
            trace.append(('connect_devices_once',))
            try:
                module.log_say('Warmup Record.')
                module.record_loop(dataset=None)
                for i in range(count):
                    dataset = types.SimpleNamespace(num_episodes=i)
                    module.log_say('Recording episode %d' % i)
                    module.record_loop(dataset=dataset, telemetry='metadata')
                    if i < count-1:
                        module.log_say('Reset the environment')
                        module.record_loop(control_time_s=30)
                    trace.append(('save', i))
                module.log_say('Exiting')
                return 'batch-result'
            finally:
                trace.append(('disconnect_devices_once',))
        captured = io.StringIO()
        try:
            with redirect_stdout(captured):
                result = feedback.record_with_feedback(invoke, module, Config(), None, clock)
            self.assertEqual(result, 'batch-result')
        except KeyboardInterrupt:
            self.assertTrue(interrupt)
        self.assertIs(module.record_loop, old_loop)
        self.assertIs(module.log_say, old_say)
        return trace, phases, clock.failures, captured.getvalue()

    def test_five_native_episodes_each_get_boundary_no_reconnect(self):
        trace, phases, failures, output = self.run_batch()
        self.assertEqual(trace.count(('connect_devices_once',)), 1)
        self.assertEqual(trace.count(('disconnect_devices_once',)), 1)
        self.assertEqual([p for p in phases if p[0]=='begin'], [('begin',i) for i in range(5)])
        self.assertEqual([p for p in phases if p[0]=='end'], [('end','call-%d'%i,False) for i in range(5)])
        self.assertEqual([p for p in trace if p[0]=='save'], [('save',i) for i in range(5)])
        self.assertEqual(failures, [])
        self.assertIn('LIVE TELEOPERATION', output)
        self.assertIn('Recording batch finished', output)

    def test_fifty_native_episodes(self):
        trace, phases, failures, _ = self.run_batch(count=50)
        self.assertEqual(len([p for p in phases if p[0]=='begin']), 50)
        self.assertEqual(len([p for p in phases if p[0]=='end']), 50)
        self.assertEqual(len([p for p in trace if p[0]=='save']), 50)
        self.assertEqual(failures, [])

    def test_clock_failure_never_changes_native_loop_trace(self):
        plain, _, _, _ = self.run_batch()
        failed, _, failures, _ = self.run_batch(fail_clock=True)
        self.assertEqual(failed, plain)
        self.assertEqual(len(failures), 5)

    def test_interrupt_records_failed_boundary_restores_hooks(self):
        trace, phases, _, _ = self.run_batch(interrupt=True)
        self.assertIn(('end', 'call-1', True), phases)
        self.assertNotIn(('begin', 2), phases)
        self.assertEqual(trace[-1], ('disconnect_devices_once',))


if __name__ == '__main__':
    unittest.main()
