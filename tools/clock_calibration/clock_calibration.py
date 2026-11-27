"""Independent clock probe CLI. No robot, camera, serial, or control imports."""
import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import select
import socket
import sys
import time
import uuid

from clock_instance import responder_guard
from clock_model import Exchange, WINDOW_NS, convert, fit, validate_calibration
from clock_protocol import (PROTOCOL, SIZE, Replies, address, check_hello, decode_json,
                            new_output, pack, port, read_jsonl, receive_control,
                            send_control, unpack, write_json, write_jsonl)


def source_manifest():
    base = Path(__file__).resolve().parent
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in ('clock_model.py', 'clock_protocol.py', 'clock_calibration.py')}


def host_platform():
    if sys.platform == 'win32':
        return 'Windows'
    if sys.platform.startswith('linux'):
        return 'Linux'
    return sys.platform


def clock_description(role):
    name = 'perf_counter' if role == 'windows' else 'monotonic'
    info = time.get_clock_info(name)
    return dict(domain='windows_qpc' if role == 'windows' else 'ubuntu_monotonic',
                implementation=info.implementation, resolution_s=info.resolution,
                monotonic=info.monotonic, adjustable=info.adjustable)


def hello(role, instance_id, udp_port, session_id=None):
    obj = dict(protocol=PROTOCOL, role=role, instance_id=instance_id, udp_port=udp_port,
               clock=clock_description(role), host=socket.gethostname(), python=sys.version.split()[0],
               source_sha256=source_manifest(), capabilities=['bounded_hold_v1'])
    if session_id is not None:
        obj['session_id'] = session_id
    return obj


def connect_retry(bind, peer, tcp_port, timeout, *, factory=socket.socket,
                  now=time.monotonic, sleep=time.sleep):
    """Finite retry, fresh owned socket per attempt; never changes host settings."""
    deadline = now() + timeout
    while True:
        sock = factory(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((bind, 0))
            sock.settimeout(min(1.0, max(.001, deadline - now())))
            sock.connect((peer, tcp_port))
            sock.settimeout(5.0)
            return sock
        except OSError:
            sock.close()
            remaining = deadline - now()
            if remaining <= 0:
                raise TimeoutError('Ubuntu clock listener is not reachable') from None
            sleep(min(.25, remaining))
        except BaseException:
            sock.close()
            raise


def collect_window(ctrl, udp, replies, *, now=time.monotonic_ns, ready=select.select):
    """One five-second window, no catch-up bursts, no disk I/O while probing."""
    start = previous = now()
    cutoff = start + WINDOW_NS
    next_send = start
    sequence = 0
    skipped = 0
    while True:
        at = now()
        if at < previous:
            raise ValueError('Ubuntu monotonic clock moved backwards')
        previous = at
        if at >= cutoff:
            break
        if at >= next_send:
            missed = (at - next_send) // 20_000_000
            skipped += missed
            next_send += (missed + 1) * 20_000_000
            t1 = now()
            if t1 >= cutoff:
                break
            raw = pack(1, replies.session_id, sequence, t1)
            if udp.send(raw) != SIZE:
                raise OSError('Short UDP probe send')
            replies.sent(sequence, t1)
            sequence += 1
        remaining = max(0, min(next_send, cutoff) - now()) / 1e9
        readable, _, _ = ready([ctrl, udp], [], [], remaining)
        if ctrl in readable:
            raise EOFError('Unexpected control activity/disconnection during calibration')
        if udp in readable:
            raw = udp.recv(SIZE + 1)
            t4 = now()
            replies.receive(raw, t4, now)
    return cutoff, dict(sent=sequence, skipped_slots=skipped, missing=len(replies.pending),
                        **replies.counts)


def serve_replies(ctrl, udp, session_id, *, now=time.perf_counter_ns, ready=select.select):
    """Reply with QPC only. No polling of robot ports, DLLs, or shared memory."""
    previous = now()
    idle_timeout_ns = 30_000_000_000
    idle_deadline = previous + idle_timeout_ns
    counts = dict(replied=0, invalid=0)
    while True:
        if now() >= idle_deadline:
            raise TimeoutError('Clock peer idle for %d seconds' % (idle_timeout_ns // 1_000_000_000))
        readable, _, _ = ready([ctrl, udp], [], [], .25)
        if ctrl in readable:
            message = receive_control(ctrl)
            if message == {'op': 'hold', 'session_id': session_id, 'seconds': 120}:
                idle_timeout_ns = 120_000_000_000
                idle_deadline = now() + idle_timeout_ns
                send_control(ctrl, {'op': 'held', 'session_id': session_id})
                continue
            if message != {'op': 'done', 'session_id': session_id}:
                raise ValueError('Unexpected clock control message')
            return counts
        if udp in readable:
            raw = udp.recv(SIZE + 1)
            t2 = now()
            if t2 < previous:
                raise ValueError('Windows QPC moved backwards')
            previous = t2
            try:
                kind, seq, t1, _, _ = unpack(raw, session_id)
                if kind != 1:
                    raise ValueError('Expected a clock request')
            except ValueError:
                counts['invalid'] += 1
                continue
            response = pack(2, session_id, seq, t1, t2, now())
            if udp.send(response) != SIZE:
                raise OSError('Short UDP reply send')
            counts['replied'] += 1
            idle_deadline = t2 + idle_timeout_ns


def calibrate_live(args, out):
    if host_platform() != 'Linux':
        raise ValueError('calibrate must run on Ubuntu/Linux to use its monotonic clock')
    instance_id, sid = uuid.uuid4().hex, uuid.uuid4().hex
    replies = Replies(sid)
    try:
        with ExitStack() as stack:
            listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((args.bind, args.port))
            listener.listen(1)
            listener.settimeout(args.connect_timeout)
            print('Waiting for Windows clock responder', flush=True)
            ctrl, peer = listener.accept()
            ctrl = stack.enter_context(ctrl)
            if peer[0] != args.peer:
                raise ValueError('Unexpected TCP peer address')
            ctrl.settimeout(5)
            remote = receive_control(ctrl)
            check_hello(remote, 'windows')
            udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            udp.bind((args.bind, 0))
            udp.settimeout(5)
            local = hello('ubuntu', instance_id, udp.getsockname()[1], sid)
            udp.connect((args.peer, remote['udp_port']))
            send_control(ctrl, local)
            write_json(out / 'peers.json', {'ubuntu': local, 'windows': remote})
            # The first UDP packet comes from Windows, establishing its outbound flow.
            if unpack(udp.recv(SIZE + 1), sid) != (0, 0, 0, 0, 0):
                raise ValueError('Missing UDP readiness packet')
            cutoff, counters = collect_window(ctrl, udp, replies)
            calibration = fit(replies.samples, cutoff, sid)
            write_json(out / 'calibration.json', calibration)
            write_json(out / 'probe_counts.json', counters)
            send_control(ctrl, {'op': 'done', 'session_id': sid})
            print(json.dumps({'status': calibration['status'], 'reason': calibration['reason'],
                              'projected_max_error_ms': calibration.get('projected_max_error_ms')}), flush=True)
            return calibration['status'] == 'ok'
    finally:
        already_failing = sys.exc_info()[0] is not None
        try:
            write_jsonl(out / 'exchanges.jsonl', replies.records())
        except Exception:
            if not already_failing:
                raise
            print('Could not save partial exchanges; preserving the original error.', file=sys.stderr)


def respond_live(args, out):
    if host_platform() != 'Windows':
        raise ValueError('respond must run on Windows to use QPC')
    instance_id = uuid.uuid4().hex
    session_index = 0
    while True:
        target = new_output(out / ('session_%04d' % session_index))
        with ExitStack() as stack:
            ctrl = stack.enter_context(connect_retry(args.bind, args.peer, args.port, args.connect_timeout))
            udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            udp.bind((args.bind, 0))
            udp.settimeout(5)
            local = hello('windows', instance_id, udp.getsockname()[1])
            send_control(ctrl, local)
            remote = receive_control(ctrl)
            check_hello(remote, 'ubuntu')
            sid = remote['session_id']
            udp.connect((args.peer, remote['udp_port']))
            write_json(target / 'peers.json', {'ubuntu': remote, 'windows': local})
            if udp.send(pack(0, sid)) != SIZE:
                raise OSError('Short UDP readiness send')
            counts = serve_replies(ctrl, udp, sid)
            write_json(target / 'result.json', {'status': 'completed', 'session_id': sid, **counts})
        print('Clock exchange completed: ' + sid, flush=True)
        session_index += 1
        if not args.repeat:
            return True


def fit_file(args, out):
    samples = [Exchange(**row) for row in read_jsonl(args.input)]
    result = fit(samples, args.cutoff_ns, args.session_id)
    write_json(out / 'calibration.json', result)
    return result['status'] == 'ok'


def convert_file(args, out):
    calibration = decode_json(Path(args.calibration).read_bytes())
    validate_calibration(calibration)
    counts = {}
    def mapped_rows():
        for query in read_jsonl(args.input):
            if not isinstance(query, dict) or set(query) - {'windows_ns', 'observation_ns', 'session_id', 'tag'}:
                raise ValueError('Unexpected conversion query fields')
            row = convert(calibration, query['windows_ns'], query['observation_ns'], query['session_id'],
                          invalid_after_ns=args.invalid_after_ns)
            if 'tag' in query:
                row['tag'] = query['tag']
            counts[row['status']] = counts.get(row['status'], 0) + 1
            yield row
    write_jsonl(out / 'mapped_timestamps.jsonl', mapped_rows())
    write_json(out / 'conversion_counts.json', counts)
    return bool(counts) and set(counts) == {'ok'}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    for name in ('calibrate', 'respond'):
        command = commands.add_parser(name)
        command.add_argument('--bind', type=address, required=True)
        command.add_argument('--peer', type=address, required=True)
        command.add_argument('--port', type=lambda s: port(int(s)), default=33684)
        command.add_argument('--connect-timeout', type=float, default=60)
        command.add_argument('--out', type=Path, required=True)
        if name == 'respond':
            command.add_argument('--repeat', action='store_true')
    command = commands.add_parser('fit', help='Offline fit of recorded four-stamp exchanges')
    command.add_argument('--input', type=Path, required=True)
    command.add_argument('--cutoff-ns', type=int, required=True)
    command.add_argument('--session-id', required=True)
    command.add_argument('--out', type=Path, required=True)
    command = commands.add_parser('convert', help='Offline conversion into a NEW output directory')
    command.add_argument('--calibration', type=Path, required=True)
    command.add_argument('--input', type=Path, required=True)
    command.add_argument('--invalid-after-ns', type=int)
    command.add_argument('--out', type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in ('calibrate', 'respond'):
        if not 0 < args.connect_timeout <= 300:
            raise ValueError('connect-timeout must be finite and in (0, 300]')
        if args.bind == args.peer:
            raise ValueError('Live probes require distinct local/remote addresses')
    out = new_output(args.out)
    write_json(out / 'tool.json', {'protocol': PROTOCOL, 'source_sha256': source_manifest(),
                                 'command': args.command, 'python': sys.version,
                                 'arguments': {k: str(v) if isinstance(v, Path) else v
                                               for k, v in vars(args).items()}})
    try:
        operation = {'calibrate': calibrate_live, 'respond': respond_live,
                     'fit': fit_file, 'convert': convert_file}[args.command]
        guard = responder_guard(args.bind, args.peer, args.port) if args.command == 'respond' else nullcontext()
        with guard:
            ok = operation(args, out)
    except BaseException as exc:
        try:
            write_json(out / 'result.json', {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                                            'error': '%s: %s' % (type(exc).__name__, exc)})
        except Exception:
            print('Could not save failure status; preserving the original error.', file=sys.stderr)
        raise
    write_json(out / 'result.json', {'status': 'completed' if ok else 'quality_or_validity_failed'})
    return 0 if ok else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Clock tool interrupted; no other process was stopped.', file=sys.stderr)
        raise SystemExit(130)
