"""Optional launcher adapter. No device imports; no per-frame network work."""
import os
import math
from pathlib import Path
import select
import socket
import subprocess
import sys
import time
import uuid

from clock_protocol import address, decode_json, encode_json, port, write_json, write_jsonl

HERE = Path(__file__).resolve().parent


def load_config(path, recording_config):
    config = decode_json(Path(path).read_bytes())
    keys = {'schema', 'enabled', 'bind', 'peer', 'port', 'connect_timeout_s'}
    if not isinstance(config, dict) or set(config) != keys or config['schema'] != 'clock_recording.v1':
        raise ValueError('Invalid clock recording configuration')
    if type(config['enabled']) is not bool:
        raise ValueError('Clock enabled must be boolean')
    address(config['bind']); address(config['peer']); port(config['port'])
    if config['bind'] == config['peer']:
        raise ValueError('Clock peers must use distinct addresses')
    timeout = config['connect_timeout_s']
    if type(timeout) not in (int, float) or not 0 < timeout <= 60:
        raise ValueError('Clock connection timeout must be in (0, 60] seconds')
    if config['enabled']:
        dataset = recording_config.dataset
        if type(dataset.num_episodes) is not int or not 1 <= dataset.num_episodes <= 50:
            raise ValueError('Clock-enabled launcher supports 1..50 episodes per batch')
        if (type(dataset.episode_time_s) not in (int, float)
                or not math.isfinite(dataset.episode_time_s)
                or not 0 < dataset.episode_time_s <= 60):
            raise ValueError('Each clock-enabled episode must be at most 60 seconds')
        reset = dataset.reset_time_s
        if (type(reset) not in (int, float) or not math.isfinite(reset)
                or not 0 <= reset <= 600):
            raise ValueError('Reset duration must be in [0, 600] seconds')
        if dataset.num_episodes > 1 and reset < 5:
            raise ValueError('Clock-enabled batches require at least 5 seconds between episodes')
        nominal_s = (dataset.num_episodes * dataset.episode_time_s
                     + (dataset.num_episodes - 1) * reset)
        if nominal_s > 3 * 60 * 60:
            raise ValueError('Planned recording/reset time exceeds 3 hours; use smaller batches')
        if not recording_config.robot.record_telemetry:
            raise ValueError('Clock recording requires record_telemetry=true')
    return config


class ClockSession:
    def __init__(self, config, run_dir):
        self.config = config
        self.out = Path(run_dir)/'clock_calibration'
        self.events, self.failures = [], []
        self.process = self.ipc = self.log = None
        self.finished = False
        self.session_id = None

    def start(self):
        """The only blocking preflight; call BEFORE constructing/connecting devices."""
        if not sys.platform.startswith('linux'):
            raise ValueError('ClockSession requires Ubuntu/Linux')
        self.out.mkdir(exist_ok=False)
        write_json(self.out/'config.json', self.config)
        child = None
        try:
            self.ipc, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.ipc.setblocking(False)
            child.setblocking(False)
            self.log = (self.out/'worker.log').open('xb')
            args = [sys.executable, '-B', str(HERE/'clock_worker.py'), '--fd', str(child.fileno()),
                    '--parent-pid', str(os.getpid()), '--config', str(self.out/'config.json'),
                    '--out', str(self.out)]
            self.process = subprocess.Popen(args, pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
                                            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
                                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            child.close(); child = None
            ready, _, _ = select.select([self.ipc], [], [], self.config['connect_timeout_s']+12)
            if not ready:
                raise TimeoutError('Clock preflight timed out; no devices have been opened by the launcher')
            reply = decode_json(self.ipc.recv(4097))
            if reply.get('event') != 'ready':
                raise RuntimeError('Clock preflight failed: '+str(reply.get('error', reply)))
            self.session_id = reply['session_id']
            print('[CLOCK] Peer ready; calibration will run during warmup.', flush=True)
        except BaseException:
            if child is not None:
                child.close()
            self.finish(align=False)
            raise

    def _notify(self, event, **fields):
        """Memory append + one nonblocking local datagram. Never wait for the worker."""
        message = dict(event=event, local_ns=time.monotonic_ns(), **fields)
        try:
            if len(self.events) >= 2048:
                raise ValueError('Clock phase event capacity exceeded')
            self.events.append(message)
            raw = encode_json(message)
            if len(raw) > 4096 or self.ipc is None or self.ipc.send(raw) != len(raw):
                raise OSError('Clock phase notification unavailable')
        except Exception as exc:
            if len(self.failures) < 128:
                self.failures.append('%s: %s' % (type(exc).__name__, exc))
        return message

    def warmup(self):
        self._notify('warmup')

    def begin(self, dataset, telemetry):
        call_id = uuid.uuid4().hex
        try:
            run_id = telemetry.run_id
            episode_index = dataset.num_episodes
            path = str(telemetry.path)
        except Exception as exc:
            self.failures.append('Recording identity unavailable: '+str(exc))
            run_id = episode_index = path = None
        self._notify('record_begin', call_id=call_id, telemetry_run_id=run_id,
                     episode_index=episode_index, telemetry_path=path)
        return call_id

    def end(self, call_id, failed=False):
        self._notify('record_end', call_id=call_id, loop_failed=bool(failed))

    def finish(self, align=True):
        """After existing device cleanup: stop OWN worker and derive separate files."""
        if self.finished:
            return
        self.finished = True
        try:
            if self.ipc is not None:
                self._notify('stop')
            if self.process is not None:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.failures.append('Clock worker exceeded shutdown deadline')
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=2)
                if self.process.returncode:
                    self.failures.append('Clock worker exit code: '+str(self.process.returncode))
        except Exception as exc:
            self.failures.append('Clock shutdown error: '+str(exc))
        finally:
            if self.ipc is not None:
                self.ipc.close()
            if self.log is not None:
                self.log.close()
        try:
            write_jsonl(self.out/'parent_events.jsonl', self.events)
            write_json(self.out/'parent_result.json', {'session_id': self.session_id,
                                                     'failures': self.failures})
            if align:
                from clock_alignment import align_run
                result = align_run(self.out, self.out.parent/'dataset')
                print('[CLOCK] Alignment: '+str(result['status'])+'; '+str(self.out), flush=True)
        except Exception as exc:
            # Called after device cleanup. Preserve an existing recording exception.
            print('[CLOCK] Metadata could not be finalized: '+repr(exc), file=sys.stderr, flush=True)
            try:
                write_json(self.out/'alignment_error.json', {'error': repr(exc)})
            except Exception:
                pass
