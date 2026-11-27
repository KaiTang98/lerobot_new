"""Ubuntu-only recording clock worker. Own sockets only; no device imports."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import select
import socket
import sys
import time
import uuid

from clock_calibration import hello
from clock_model import fit, integer, session
from clock_protocol import (SIZE, Replies, check_hello, decode_json, encode_json,
                            pack, receive_control, send_control, unpack, write_json, write_jsonl)


class PhaseState:
    """Pure phase bookkeeping. Only the first recording attempt can freeze a fit."""
    def __init__(self, sid):
        self.replies = Replies(sid, capacity=2000)
        self.phase = 'idle'
        self.events = []
        self.calibration = None
        self.call_id = None
        self.record_end_ns = None
        self.invalid_after_ns = None
        self.started_sampling_ns = None

    def event(self, value, received_ns):
        if not isinstance(value, dict) or not integer(value.get('local_ns')):
            raise ValueError('Malformed phase event')
        if value['local_ns'] > received_ns or len(self.events) >= 128:
            raise ValueError('Future phase event or event capacity exceeded')
        kind = value.get('event')
        self.events.append({**value, 'worker_received_ns': received_ns})
        if kind == 'warmup':
            if self.phase == 'idle':
                self.phase = 'warming'
                self.started_sampling_ns = received_ns
        elif kind == 'record_begin':
            if not session(value.get('call_id')):
                raise ValueError('Invalid recording call ID')
            if self.calibration is None:
                self.call_id = value['call_id']
                self.calibration = fit(self.replies.samples if self.phase == 'warming' else [],
                                       value['local_ns'], self.replies.session_id)
                self.phase = 'frozen'
            # Further attempts intentionally get no reused or automatic new model.
        elif kind == 'record_end':
            if value.get('call_id') == self.call_id:
                self.record_end_ns = value['local_ns']
                self.phase = 'ended'
        elif kind == 'stop':
            self.phase = 'stopped'
        else:
            raise ValueError('Unknown phase event')

    def invalidate(self):
        if self.calibration is not None:
            # No probes run during recording. Conservatively mark the entire
            # active attempt uncertain if the peer disappears before its end.
            self.invalid_after_ns = self.record_end_ns or self.calibration['cutoff_ns']


def handshake(stack, config, sid):
    listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    listener.bind((config['bind'], config['port']))
    listener.listen(1)
    listener.settimeout(config['connect_timeout_s'])
    ctrl, peer = listener.accept()
    ctrl = stack.enter_context(ctrl)
    if peer[0] != config['peer']:
        raise ValueError('Unexpected clock peer address')
    ctrl.settimeout(5)
    remote = receive_control(ctrl)
    check_hello(remote, 'windows')
    if 'bounded_hold_v1' not in remote.get('capabilities', []):
        raise ValueError('Windows clock helper needs the bounded-hold update')
    udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    udp.bind((config['bind'], 0))
    udp.settimeout(5)
    local = hello('ubuntu', uuid.uuid4().hex, udp.getsockname()[1], sid)
    udp.connect((config['peer'], remote['udp_port']))
    send_control(ctrl, local)
    if unpack(udp.recv(SIZE+1), sid) != (0, 0, 0, 0, 0):
        raise ValueError('Missing clock UDP readiness packet')
    send_control(ctrl, {'op': 'hold', 'session_id': sid, 'seconds': 120})
    if receive_control(ctrl) != {'op': 'held', 'session_id': sid}:
        raise ValueError('Windows clock hold acknowledgement missing')
    return ctrl, udp, {'ubuntu': local, 'windows': remote}


def run_worker(ipc, config, out, parent_pid):
    sid = uuid.uuid4().hex
    state = PhaseState(sid)
    status, error = 'completed', None
    sent = skipped = 0
    calibration_written = False
    try:
        with ExitStack() as stack:
            ctrl, udp, peers = handshake(stack, config, sid)
            write_json(out/'peers.json', peers)
            ipc.send(encode_json({'event': 'ready', 'session_id': sid}))
            started = previous = time.monotonic_ns()
            next_send = None
            while state.phase != 'stopped':
                at = time.monotonic_ns()
                if at < previous:
                    raise ValueError('Ubuntu monotonic clock rollback')
                previous = at
                if at-started > 180_000_000_000 or os.getppid() != parent_pid:
                    raise RuntimeError('Clock worker lifetime exceeded or parent exited')
                if state.phase == 'warming':
                    if at-state.started_sampling_ns > 30_000_000_000:
                        raise TimeoutError('Warmup exceeded bounded clock sampling window')
                    if next_send is None:
                        next_send = at
                    if at >= next_send:
                        missed = (at-next_send)//20_000_000
                        skipped += missed
                        next_send += (missed+1)*20_000_000
                        t1 = time.monotonic_ns()
                        if udp.send(pack(1, sid, sent, t1)) != SIZE:
                            raise OSError('Short clock UDP send')
                        state.replies.sent(sent, t1)
                        sent += 1
                timeout = max(0, next_send-time.monotonic_ns())/1e9 if state.phase == 'warming' else .1
                readable, _, _ = select.select([ipc, ctrl, udp], [], [], min(timeout, .1))
                if ctrl in readable:
                    raise EOFError('Clock peer disconnected or sent unexpected control data')
                if udp in readable:
                    raw = udp.recv(SIZE+1)
                    t4 = time.monotonic_ns()
                    state.replies.receive(raw, t4, time.monotonic_ns)
                if ipc in readable:
                    raw = ipc.recv(4097)
                    if len(raw) > 4096 or not raw:
                        raise ValueError('Invalid clock phase datagram')
                    state.event(decode_json(raw), time.monotonic_ns())
                    if state.calibration is not None and not calibration_written:
                        write_json(out/'calibration.json', state.calibration)
                        calibration_written = True
            send_control(ctrl, {'op': 'done', 'session_id': sid})
    except BaseException as exc:
        status, error = 'error', '%s: %s' % (type(exc).__name__, exc)
        state.invalidate()
        try:
            ipc.send(encode_json({'event': 'error', 'error': error}))
        except OSError:
            pass
    finally:
        write_jsonl(out/'exchanges.jsonl', state.replies.records())
        write_jsonl(out/'worker_events.jsonl', state.events)
        write_json(out/'worker_result.json', dict(status=status, error=error, session_id=sid,
                   calibration_call_id=state.call_id, invalid_after_ns=state.invalid_after_ns,
                   record_end_ns=state.record_end_ns, sent=sent, skipped_slots=skipped,
                   missing=len(state.replies.pending), **state.replies.counts))
    return 0 if status == 'completed' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fd', type=int, required=True)
    p.add_argument('--parent-pid', type=int, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not sys.platform.startswith('linux') or args.parent_pid <= 1:
        raise ValueError('Recording worker requires a Linux parent process')
    config = decode_json(args.config.read_bytes())
    with socket.socket(fileno=args.fd) as ipc:
        ipc.setblocking(False)
        return run_worker(ipc, config, args.out, args.parent_pid)


if __name__ == '__main__':
    raise SystemExit(main())
