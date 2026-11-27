"""Parent-owned Windows clock responder; never imports robot control code."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import select
import socket
import sys
import threading
import time
import uuid

from clock_calibration import connect_retry, hello, host_platform, serve_replies
from clock_protocol import (SIZE, address, check_hello, encode_json, new_output, pack, port,
                            receive_control, send_control, write_json)


class ParentClosed(Exception):
    """The owning launcher closed its pipe; close this helper's resources."""


def publish_ready(path, value):
    """Publish a complete file atomically without replacing an existing path."""
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    created = False
    try:
        with temporary.open('xb') as stream:
            created = True
            stream.write(encode_json(value) + b'\n')
        # Linking a fully closed file exposes complete bytes in one operation.
        # Unlike POSIX rename, link refuses to overwrite an existing target.
        os.link(temporary, path)
    finally:
        if created:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # A leftover private temporary file is harmless. Do not mask a
                # publication error or turn a published ready file into failure.
                pass


def record_failure(path, status, exc):
    """Failure reporting must not replace the original operational exception."""
    try:
        if not Path(path).exists():
            write_json(path, {'status': status,
                       'error': '%s: %s' % (type(exc).__name__, exc)})
    except Exception:
        try:
            print('[CLOCK] Could not save failure status; preserving the original error.',
                  file=sys.stderr, flush=True)
        except Exception:
            pass


def check_parent(stop):
    if stop.is_set():
        raise ParentClosed('Owning launcher pipe closed')


def watch_parent(stream, stop):
    """The pipe carries no data. EOF, errors or unexpected data all end ownership."""
    try:
        stream.read(1)
    finally:
        stop.set()


def owned_connect(args, stop):
    def checked_now():
        check_parent(stop)
        return time.monotonic()

    def checked_sleep(seconds):
        if stop.wait(seconds):
            raise ParentClosed('Owning launcher pipe closed')

    # Each socket attempt is bounded by one second. An absent Ubuntu listener is
    # ordinary idle time, not a reason to restart this process or its server.
    return connect_retry(args.bind, args.peer, args.port, 1.0,
                         now=checked_now, sleep=checked_sleep)


def serve_session(args, target, ctrl, instance_id, stop):
    """Reuse the reviewed wire protocol and its active-session deadlines."""
    def owned_select(read, write, error, timeout):
        check_parent(stop)
        result = select.select(read, write, error, timeout)
        check_parent(stop)
        return result

    with ExitStack() as stack:
        udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        udp.bind((args.bind, 0))
        udp.settimeout(5)
        check_parent(stop)
        local = hello('windows', instance_id, udp.getsockname()[1])
        send_control(ctrl, local)
        check_parent(stop)
        remote = receive_control(ctrl)
        check_parent(stop)
        check_hello(remote, 'ubuntu')
        sid = remote['session_id']
        udp.connect((args.peer, remote['udp_port']))
        write_json(target / 'peers.json', {'ubuntu': remote, 'windows': local})
        if udp.send(pack(0, sid)) != SIZE:
            raise OSError('Short UDP readiness send')
        counts = serve_replies(ctrl, udp, sid, ready=owned_select)
        check_parent(stop)
        write_json(target / 'result.json', {'status': 'completed', 'session_id': sid, **counts})
        return sid


def run_owned(args, out, stop, *, connector=None, session=None, idle_wait=None):
    """Wait for successive recordings while owned; never restart failed sessions."""
    connector = connector or (lambda: owned_connect(args, stop))
    session = session or serve_session
    idle_wait = idle_wait or stop.wait
    instance_id = uuid.uuid4().hex
    completed = 0
    print('[CLOCK] Waiting for Ubuntu collection; alignment is not established yet.', flush=True)
    while True:
        check_parent(stop)
        try:
            ctrl = connector()
        except TimeoutError:
            if idle_wait(1.0):
                raise ParentClosed('Owning launcher pipe closed')
            continue
        # A successful connect transfers one socket to this context, even if
        # the parent disappears before creating the session directory.
        with ctrl:
            check_parent(stop)
            target = new_output(out / ('session_%04d' % completed))
            try:
                sid = session(args, target, ctrl, instance_id, stop)
            except BaseException as exc:
                status = 'owner_closed' if isinstance(exc, ParentClosed) else 'error'
                record_failure(target / 'result.json', status, exc)
                raise
        completed += 1
        print('[CLOCK] Completed session %d: %s; waiting for the next recording.' %
              (completed, sid), flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--bind', type=address, required=True)
    result.add_argument('--peer', type=address, required=True)
    result.add_argument('--port', type=lambda value: port(int(value)), default=33684)
    result.add_argument('--out', type=Path, required=True)
    result.add_argument('--parent-stdin', action='store_true', required=True)
    result.add_argument('--ready-file', type=Path, required=True)
    result.add_argument('--owner-token', type=lambda value: uuid.UUID(value).hex, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if host_platform() != 'Windows':
        raise ValueError('Hosted responder requires Windows QPC')
    if args.bind == args.peer:
        raise ValueError('Live probes require distinct local/remote addresses')
    if sys.stdin.isatty():
        raise ValueError('Hosted responder requires its launcher-owned stdin pipe')
    from clock_instance import responder_guard

    with responder_guard(args.bind, args.peer, args.port):
        out = new_output(args.out)
        write_json(out / 'host.json', {'schema': 'clock_host.v1', 'pid': os.getpid(),
                   'owner_token': args.owner_token,
                   'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'bind': args.bind, 'peer': args.peer, 'port': args.port,
                   'ownership': 'stdin_pipe', 'idle_behavior': 'wait_while_owned',
                   'active_deadlines': 'reviewed_30_or_120_seconds'})
        stop = threading.Event()
        monitor = threading.Thread(target=watch_parent, args=(sys.stdin.buffer, stop), daemon=True)
        monitor.start()
        try:
            check_parent(stop)
            publish_ready(args.ready_file, {'status': 'ready', 'owner_token': args.owner_token,
                          'pid': os.getpid(), 'meaning': 'helper_started_not_clock_aligned'})
            run_owned(args, out, stop)
        except ParentClosed:
            write_json(out / 'result.json', {'status': 'owner_closed'})
            print('[CLOCK] Owning launcher exited; clock helper stopped.', flush=True)
            return 0
        except BaseException as exc:
            record_failure(out / 'result.json', 'error', exc)
            raise
        finally:
            stop.set()


if __name__ == '__main__':
    raise SystemExit(main())
