"""Independent recording launcher: snapshots settings/source before any device I/O."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from datetime import datetime
from enum import Enum
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid
import zipfile
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/ktang/ws/lerobot_new')


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def plain(value):
    if isinstance(value, Enum):
        return plain(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(plain(value), f, ensure_ascii=False, indent=2, allow_nan=False)


def git(*args):
    result = subprocess.run(['git', '-C', str(PROJECT), *args], capture_output=True,
                            text=True, errors='replace', timeout=30)
    return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def snapshot_code(run_dir):
    # Working source contents are preserved, including untracked custom robot code.
    files = [(p, 'project/' + p.relative_to(PROJECT).as_posix())
             for p in sorted((PROJECT / 'src/lerobot').rglob('*.py')) if p.is_file()]
    for name in ('pyproject.toml', 'uv.lock', 'requirements.txt'):
        p = PROJECT / name
        if p.is_file():
            files.append((p, 'project/' + name))
    for name in ('start_record.py', 'start_record.sh', 'record_feedback.py'):
        files.append((HERE / name, 'launcher/' + name))
    # Keep optional tool and launcher deployment sources in every run snapshot.
    for folder in ('clock_calibration', 'recording_launcher'):
        base = PROJECT / 'tools' / folder
        for p in sorted(base.rglob('*')):
            if p.is_file() and p.suffix in ('.py', '.json', '.md', '.ps1'):
                files.append((p, 'project/' + p.relative_to(PROJECT).as_posix()))
    for p in sorted((HERE / 'sounds').glob('*.wav')):
        files.append((p, 'launcher/sounds/' + p.name))
    # Preserve the independently installed Robotiq driver's Python source too.
    for package in ('pyrobotiqgripper', 'oculus-reader'):
        try:
            dist = importlib.metadata.distribution(package)
            for name in dist.files or []:
                p = Path(dist.locate_file(name))
                if str(name).endswith('.py') and '..' not in Path(str(name)).parts and p.is_file():
                    files.append((p, 'dependencies/' + package + '/' + str(name)))
        except importlib.metadata.PackageNotFoundError:
            pass
    manifest = []
    with zipfile.ZipFile(run_dir / 'code_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path, member in files:
            raw = path.read_bytes()
            archive.writestr(member, raw)
            manifest.append({'path': str(path), 'archive_path': member,
                             'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
    write_json(run_dir / 'code_manifest.json', manifest)
    write_json(run_dir / 'versions.json', {
        'captured_at': now(), 'project': str(PROJECT), 'python': sys.version,
        'executable': sys.executable,
        'git_head': git('rev-parse', 'HEAD'),
        'git_branch': git('branch', '--show-current'),
        'git_status': git('status', '--porcelain', '--untracked-files=normal'),
        'packages': sorted([{'name': d.metadata.get('Name', ''), 'version': d.version}
                            for d in importlib.metadata.distributions()], key=lambda x: x['name'].lower()),
        'scope': 'Linux LeRobot working Python sources and listed dependencies only. '
                 'Windows DLL, INtime loaded RTA and firmware are not captured.',
    })


class Tee:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile
    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        return len(text)
    def flush(self):
        self.console.flush()
        self.logfile.flush()
    def isatty(self):
        return False


def apply_batch_options(cfg, episodes=None, reset_time_s=None):
    """Apply launch-only overrides before snapshots or any device construction."""
    count = cfg.dataset.num_episodes if episodes is None else episodes
    reset = cfg.dataset.reset_time_s if reset_time_s is None else reset_time_s
    if type(count) is not int or not 1 <= count <= 50:
        raise ValueError('Episode count must be an integer from 1 to 50')
    if type(reset) not in (int, float) or not math.isfinite(reset) or not 0 <= reset <= 600:
        raise ValueError('Reset duration must be finite and between 0 and 600 seconds')
    default_applied = count > 1 and reset == 0 and reset_time_s is None
    if default_applied:
        reset = 30.0
    cfg.dataset.num_episodes = count
    cfg.dataset.reset_time_s = reset
    return dict(episodes=episodes, reset_time_s=reset_time_s,
                multi_episode_reset_default_applied=default_applied)


def invoke_record(module, cfg, processor_factory):
    """Use the exact snapshotted config; restore process-local hooks on exit."""
    original_robot = module.make_robot_from_config
    original_teleop = module.make_teleoperator_from_config
    original_processors = module.make_teleop_robot_processors
    devices = []
    def capture(factory):
        def construct(config):
            obj = factory(config)
            devices.append(obj)
            return obj
        return construct
    module.make_robot_from_config = capture(original_robot)
    module.make_teleoperator_from_config = capture(original_teleop)
    module.make_teleop_robot_processors = processor_factory
    try:
        return module.record(cfg)
    finally:
        # The original record script lacks a general finally block. Release any
        # remaining connected devices on failure; this is not an emergency stop.
        cleanup_errors = []
        for device in reversed(devices):
            try:
                if device.is_connected:
                    device.disconnect()
            except Exception as exc:
                logging.exception('Device cleanup failed')
                cleanup_errors.append(str(exc))
        module.make_robot_from_config = original_robot
        module.make_teleoperator_from_config = original_teleop
        module.make_teleop_robot_processors = original_processors
        if cleanup_errors and sys.exc_info()[0] is None:
            raise RuntimeError('Device cleanup failed: ' + '; '.join(cleanup_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'collect_red_basket.yaml')
    parser.add_argument('--clock-config', type=Path, help='Explicit opt-in clock calibration settings')
    parser.add_argument('--episodes', type=int, help='Number of saved episodes in this batch (1..50)')
    parser.add_argument('--reset-time-s', type=float,
                        help='Live teleoperation reset interval between episodes (0..600 seconds)')
    parser.add_argument('--check', action='store_true', help='Parse/snapshot only; NO devices constructed or opened')
    parser.add_argument('--test-sound', action='store_true', help='Play phase cues only; no robot/camera imports')
    args = parser.parse_args()
    sys.path.insert(0, str(HERE))
    from record_feedback import QuietTee, PhaseFeedback, record_with_feedback
    if args.test_sound:
        PhaseFeedback().test()
        return
    source = args.config.resolve()
    if not source.is_file():
        parser.error('Configuration does not exist: ' + str(source))
    # LeRobot's config hooks inspect sys.argv; strip our independent flags.
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(PROJECT / 'src'))
    import draccus
    from lerobot.robots.denso_robotiq import register
    register()
    from lerobot.scripts import lerobot_record as module
    from lerobot.robots.denso_robotiq.quest_processor import make_processors
    # Parse the file first, before allocating a run folder or constructing devices.
    cfg = draccus.parse(module.RecordConfig, config_path=source, args=[])
    launch_overrides = apply_batch_options(cfg, args.episodes, args.reset_time_s)
    if cfg.robot.type != 'denso_robotiq' or cfg.teleop is None or cfg.teleop.type != 'bi_quest_haptics':
        raise ValueError('This launcher supports denso_robotiq + bi_quest_haptics only')
    if cfg.policy is not None or cfg.resume or cfg.dataset.push_to_hub:
        raise ValueError('This launcher creates fresh local teleoperation datasets only')
    if cfg.dataset.root is not None or cfg.robot.diagnostics_path is not None:
        raise ValueError('Remove dataset.root and robot.diagnostics_path: launcher assigns unique paths')
    if not cfg.robot.hardware_enabled or cfg.robot.gripper_speed is None or cfg.robot.gripper_force is None:
        raise ValueError('Explicit hardware_enabled and gripper speed/force required in config')
    clock_config = None
    if args.clock_config is not None:
        sys.path.insert(0, str(PROJECT / 'tools' / 'clock_calibration'))
        from clock_recording import ClockSession, load_config
        clock_config = load_config(args.clock_config, cfg)
    group = HERE / ('checks' if args.check else 'runs')
    group.mkdir(exist_ok=True)
    run_dir = group / (datetime.now(ZoneInfo('Asia/Hong_Kong')).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    run_dir.mkdir()
    cfg.dataset.root = run_dir / 'dataset'
    cfg.robot.diagnostics_path = str(run_dir / 'timing.jsonl')
    with (run_dir / 'console.log').open('x', encoding='utf-8', buffering=1) as logfile:
        with redirect_stdout(QuietTee(sys.stdout, logfile)), redirect_stderr(QuietTee(sys.stderr, logfile)):
            try:
                shutil.copyfile(source, run_dir / 'requested_config.yaml')
                effective = plain(asdict(cfg))
                # Dataclass asdict omits registry type properties; add them explicitly.
                effective['robot']['type'] = cfg.robot.type
                effective['teleop']['type'] = cfg.teleop.type
                for name, camera in cfg.robot.cameras.items():
                    effective['robot']['cameras'][name]['type'] = camera.type
                write_json(run_dir / 'effective_config.json', effective)
                if clock_config is not None:
                    write_json(run_dir / 'clock_config.json', clock_config)
                snapshot_code(run_dir)
                print('RUN_DIR=' + str(run_dir), flush=True)
                print('Config: ' + str(source), flush=True)
                print('Mode: ' + ('CHECK ONLY (no hardware)' if args.check else 'LIVE RECORDING'), flush=True)
                print('Batch: %d episodes; reset interval: %g seconds' %
                      (cfg.dataset.num_episodes, cfg.dataset.reset_time_s), flush=True)
                if cfg.dataset.num_episodes > 1:
                    print('Reset uses live teleoperation; it is not an automatic robot stop. '
                          'Y ends Quest teleoperation; Enter finishes reset. '
                          'Wait for the next recording cue before X.', flush=True)
                write_json(run_dir / 'started.json', {'time': now(), 'mode': 'check' if args.check else 'record',
                           'source_config': str(source), 'run_dir': str(run_dir),
                           'launch_overrides': launch_overrides})
                if args.check:
                    make_processors(cfg.robot, cfg.teleop)
                    status = 'check_passed'
                else:
                    clock_session = None
                    try:
                        if clock_config is not None and clock_config['enabled']:
                            clock_session = ClockSession(clock_config, run_dir)
                            clock_session.start()  # Preflight before invoke_record opens devices.
                        record_with_feedback(invoke_record, module, cfg, make_processors,
                                             clock_session=clock_session)
                    finally:
                        if clock_session is not None:
                            clock_session.finish()  # invoke_record has already cleaned up devices.
                    status = 'completed'
                write_json(run_dir / 'result.json', {'status': status, 'time': now()})
                print('Result: ' + status, flush=True)
            except BaseException as exc:
                traceback.print_exc()
                write_json(run_dir / 'result.json', {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                           'time': now(), 'error': repr(exc)})
                raise


if __name__ == '__main__':
    main()
