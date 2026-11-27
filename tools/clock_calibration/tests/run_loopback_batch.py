"""Real Linux loopback worker tests with synthetic clocks and telemetry only."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import types
import uuid

base = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
output.mkdir(exist_ok=False)
sys.path.insert(0, str(base/'tools/clock_calibration'))
import clock_calibration as cli
import clock_protocol as cp
from clock_recording import ClockSession


def scope_audit(event, args):
    if event in ('socket.bind', 'socket.connect'):
        addr = args[1]
        if isinstance(addr, tuple) and addr[0] not in ('127.0.0.1', '127.0.0.2'):
            raise AssertionError('Only owned loopback endpoints are allowed')
    if event == 'open' and isinstance(args[0], str) and args[0].startswith(
            ('/dev/video', '/dev/tty', '/dev/hidraw', '/dev/bus/usb', '/dev/serial')):
        raise AssertionError('No hardware access allowed')


sys.addaudithook(scope_audit)
origin = time.monotonic_ns()
def simulated_qpc(local=None):
    local = time.monotonic_ns() if local is None else local
    return local + 400_000_000_000 + (local-origin)*20//1_000_000


class Peer(threading.Thread):
    def __init__(self, port):
        super().__init__(daemon=True)
        self.port, self.error, self.counts, self.ctrl = port, None, None, None

    def run(self):
        try:
            with cli.connect_retry('127.0.0.2', '127.0.0.1', self.port, 8) as ctrl:
                self.ctrl = ctrl
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                    udp.bind(('127.0.0.2', 0)); udp.settimeout(5)
                    cp.send_control(ctrl, cli.hello('windows', uuid.uuid4().hex, udp.getsockname()[1]))
                    remote = cp.receive_control(ctrl)
                    cp.check_hello(remote, 'ubuntu')
                    sid = remote['session_id']
                    udp.connect(('127.0.0.1', remote['udp_port']))
                    udp.send(cp.pack(0, sid))
                    self.counts = cli.serve_replies(ctrl, udp, sid, now=simulated_qpc)
        except BaseException as exc:
            self.error = repr(exc)


def start(name, port):
    target = output/name
    target.mkdir()
    config = dict(schema='clock_recording.v1', enabled=True, bind='127.0.0.1',
                  peer='127.0.0.2', port=port, connect_timeout_s=5)
    peer = Peer(port); peer.start()
    session = ClockSession(config, target)
    session.start()
    return target, peer, session


with socket.socket() as chosen:
    chosen.bind(('127.0.0.1', 0)); port = chosen.getsockname()[1]
results = {}
captured = io.StringIO()
with redirect_stdout(captured):
    # Exercise the actual worker lifecycle repeatedly on one owned port.
    restarts = []
    for i in range(10):
        target, peer, session = start('restart_%02d' % i, port)
        try:
            assert session.process.poll() is None
            with socket.socket() as collision:
                collision.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    collision.bind(('127.0.0.1', port)); collision.listen(1)
                except OSError as exc:
                    assert exc.errno == 98
                else:
                    raise AssertionError('An active listener must not be stolen')
        finally:
            session.finish(align=False)
        peer.join(3)
        worker = json.loads((target/'clock_calibration/worker_result.json').read_text())
        assert not peer.is_alive() and peer.error is None and worker['status'] == 'completed'
        restarts.append({'status':worker['status'], 'peer':peer.counts})
    results['rapid_actual_worker_restarts'] = restarts

    target, peer, session = start('five_attempt_batch', port)
    path = target/'dataset/telemetry/synthetic/telemetry.jsonl'
    path.parent.mkdir(parents=True)
    run_id = uuid.uuid4().hex
    rows = [{'event':'run_start', 'run_id':run_id}]
    dataset = types.SimpleNamespace(num_episodes=0)
    telemetry = types.SimpleNamespace(run_id=run_id, path=path)
    calls = []
    session.warmup()
    try:
        for attempt in range(5):
            # One long reset exercises the removed 30-second warmup ceiling.
            time.sleep(31 if attempt == 3 else 5.3)
            aid = uuid.uuid4().hex
            common = dict(run_id=run_id, episode_attempt_id=aid, episode_index=dataset.num_episodes)
            rows.append(dict(common, event='episode_start', recorded_ns=time.monotonic_ns()))
            call = session.begin(dataset, telemetry)
            calls.append(call)
            for frame in range(8):
                at = time.monotonic_ns()
                if frame == 0:
                    rows.append(dict(common, event='episode_time_origin', episode_origin_ns=at))
                old = simulated_qpc(at-2_000_000)
                packet = {'state_read_timing':{'clock':'windows_qpc','start_ns':old,'end_ns':old+1000},
                          'intime_telemetry':{'status':'ok','read_start_mono_ns':old+2000,
                                              'read_end_mono_ns':old+3000}}
                obs = {'read_end_ns':at, 'transport':{'received_ns':at-500_000, 'raw_packet':packet}}
                rows.append(dict(common, event='frame', frame_index=frame,
                                 observation_time_ns=at, telemetry={'observation':obs}))
                time.sleep(1/30)
            session.end(call)
            discarded = attempt == 0
            rows.append(dict(common, event='episode_discarded' if discarded else 'episode_saved', frame_count=8))
            if not discarded: dataset.num_episodes += 1
        cp.write_jsonl(path, rows)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cp.write_json(path.with_name('completion.json'), dict(telemetry_complete=True, run_id=run_id,
                      log_sha256=digest, log_bytes=path.stat().st_size))
    finally:
        session.finish()
    peer.join(3)
    worker = json.loads((target/'clock_calibration/worker_result.json').read_text())
    summary = json.loads((target/'clock_calibration/alignment_summary.json').read_text())
    models = list(cp.read_jsonl(target/'clock_calibration/calibrations.jsonl'))
    assert not peer.is_alive() and peer.error is None and worker['status'] == 'completed'
    assert [m['call_id'] for m in models] == calls and len({m['calibration']['calibration_id'] for m in models}) == 5
    assert all(m['calibration']['status'] == 'ok' for m in models)
    assert summary['saved_frames'] == 32 and summary['mapped_saved_frames'] == 32
    assert summary['status'] == 'ok' and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    results['five_attempt_batch'] = {'summary':summary, 'worker':worker, 'peer':peer.counts,
                                    'calibrations':[{k:m['calibration'][k] for k in
                                      ('status','sample_count','cutoff_ns','projected_max_error_ms')}
                                      for m in models]}

    # A metadata peer failure is contained and cannot call any robot operation.
    target, peer, session = start('peer_disconnect', port)
    session.warmup()
    time.sleep(.3)
    peer.ctrl.shutdown(socket.SHUT_RDWR)
    deadline = time.monotonic()+4
    while session.process.poll() is None and time.monotonic() < deadline:
        time.sleep(.05)
    session.begin(dataset, telemetry)  # Nonblocking notification must not raise.
    session.finish(align=False)
    peer.join(3)
    result = json.loads((target/'clock_calibration/worker_result.json').read_text())
    assert result['status'] == 'error' and session.process.poll() is not None
    results['peer_disconnect_contained'] = {'worker':result, 'parent_failures':session.failures}

(output/'console.txt').write_text(captured.getvalue())
(output/'result.json').write_text(json.dumps(results, indent=2))
print(json.dumps({'status':'passed','scope':'synthetic clocks/telemetry and owned loopback only',
                  'output':str(output),'rapid_restarts':10,'attempts':5,'saved_episodes':4,
                  'long_reset_seconds':31,'hardware_accessed':False}))
