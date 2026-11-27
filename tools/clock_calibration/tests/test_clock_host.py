"""Owned-responder tests. Fake sockets only; no live network or devices."""
import io
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_host as host


class FakeSocket:
    def __init__(self):
        self.closed = False
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def bind(self, value):
        self.bound = value

    def connect(self, value):
        self.connected = value

    def settimeout(self, value):
        self.timeout = value

    def getsockname(self):
        return ('169.254.55.221', 50000)

    def send(self, value):
        self.sent.append(value)
        return len(value)


class HostTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.stop = threading.Event()
        self.args = types.SimpleNamespace(bind='169.254.55.221', peer='169.254.55.222', port=33684)

    def tearDown(self):
        self.temp.cleanup()

    def test_parent_eof_and_unexpected_data_stop_ownership(self):
        for raw in (b'', b'x'):
            stop = threading.Event()
            host.watch_parent(io.BytesIO(raw), stop)
            self.assertTrue(stop.is_set())

    def test_ready_publication_exposes_only_complete_file(self):
        ready = self.out / 'ready.json'
        record = {'status': 'ready', 'owner_token': 'a' * 32, 'pid': 42}
        real_link = host.os.link
        observed = []
        def link(source, destination):
            self.assertFalse(ready.exists())
            self.assertEqual(json.loads(Path(source).read_text()), record)
            real_link(source, destination)
            observed.append(json.loads(ready.read_text()))
        with patch.object(host.os, 'link', link):
            host.publish_ready(ready, record)
        self.assertEqual(observed, [record])
        self.assertEqual(list(self.out.iterdir()), [ready])

    def test_ready_publication_does_not_replace_existing_file(self):
        ready = self.out / 'ready.json'
        original = b'original-owner-record'
        ready.write_bytes(original)
        with self.assertRaises(FileExistsError):
            host.publish_ready(ready, {'status': 'ready'})
        self.assertEqual(ready.read_bytes(), original)
        self.assertEqual(list(self.out.iterdir()), [ready])

    def test_ready_temporary_collision_preserves_other_file(self):
        ready = self.out / 'ready.json'
        temporary = self.out / ('.ready.json.' + 'a' * 32 + '.tmp')
        temporary.write_bytes(b'other-owner')
        with patch.object(host.uuid, 'uuid4', return_value=types.SimpleNamespace(hex='a' * 32)), \
             self.assertRaises(FileExistsError):
            host.publish_ready(ready, {'status': 'ready'})
        self.assertEqual(temporary.read_bytes(), b'other-owner')
        self.assertFalse(ready.exists())

    def test_failure_log_error_preserves_session_exception(self):
        sock = FakeSocket()
        original = EOFError('primary network failure')
        def session(*args):
            raise original
        with patch.object(host, 'write_json', side_effect=OSError('disk full')):
            with self.assertRaises(EOFError) as caught:
                host.run_owned(self.args, self.out, self.stop,
                               connector=lambda: sock, session=session)
        self.assertIs(caught.exception, original)
        self.assertTrue(sock.closed)

    def test_idle_exceeds_five_minutes_then_two_recordings(self):
        elapsed = 0
        calls = 0
        sockets = []
        def connect():
            nonlocal elapsed, calls
            calls += 1
            if calls <= 7:
                elapsed += 50
                raise TimeoutError('listener absent')
            sock = FakeSocket()
            sockets.append(sock)
            return sock
        completed = []
        def session(args, target, ctrl, identity, stop):
            completed.append(target.name)
            if len(completed) == 2:
                stop.set()
            return 'a' * 32
        with self.assertRaises(host.ParentClosed):
            host.run_owned(self.args, self.out, self.stop, connector=connect,
                           session=session, idle_wait=lambda delay: False)
        self.assertGreater(elapsed, 300)
        self.assertEqual(completed, ['session_0000', 'session_0001'])
        self.assertTrue(all(sock.closed for sock in sockets))
        self.assertEqual(len(list(self.out.iterdir())), 2)

    def test_parent_closes_during_idle(self):
        def connect():
            raise TimeoutError('listener absent')
        with self.assertRaises(host.ParentClosed):
            host.run_owned(self.args, self.out, self.stop, connector=connect,
                           idle_wait=lambda delay: True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_parent_closes_after_connect_socket_is_closed(self):
        sock = FakeSocket()
        def connect():
            self.stop.set()
            return sock
        with self.assertRaises(host.ParentClosed):
            host.run_owned(self.args, self.out, self.stop, connector=connect)
        self.assertTrue(sock.closed)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_active_session_failure_exits_without_retry(self):
        for error in (EOFError('peer gone'), TimeoutError('idle deadline'), ValueError('protocol')):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as folder:
                sock = FakeSocket()
                calls = []
                def connect():
                    calls.append(1)
                    return sock
                def fail(*args):
                    raise error
                with self.assertRaises(type(error)):
                    host.run_owned(self.args, Path(folder), self.stop, connector=connect, session=fail)
                self.assertEqual(len(calls), 1)
                self.assertTrue(sock.closed)
                result = json.loads((Path(folder) / 'session_0000/result.json').read_text())
                self.assertEqual(result['status'], 'error')

    def test_active_parent_loss_is_recorded_and_socket_closed(self):
        sock = FakeSocket()
        def session(*args):
            raise host.ParentClosed('pipe closed')
        with self.assertRaises(host.ParentClosed):
            host.run_owned(self.args, self.out, self.stop, connector=lambda: sock, session=session)
        self.assertTrue(sock.closed)
        result = json.loads((self.out / 'session_0000/result.json').read_text())
        self.assertEqual(result['status'], 'owner_closed')

    def test_connect_stop_interrupts_reviewed_retry_sleep(self):
        def retry(bind, peer, port, timeout, *, now, sleep):
            self.assertEqual(timeout, 1)
            self.assertIsInstance(now(), float)
            self.stop.set()
            sleep(.25)
        with patch.object(host, 'connect_retry', retry), self.assertRaises(host.ParentClosed):
            host.owned_connect(self.args, self.stop)

    def test_serve_reuses_protocol_and_select_has_owner_check(self):
        udp, ctrl = FakeSocket(), FakeSocket()
        sid = 'a' * 32
        hello = {'protocol': 'clock_probe.v1', 'role': 'ubuntu', 'instance_id': 'b' * 32,
                 'clock': {'domain': 'ubuntu_monotonic'}, 'udp_port': 51000, 'session_id': sid}
        def serve(c, u, session_id, *, ready):
            self.assertIs(c, ctrl)
            self.assertIs(u, udp)
            self.assertEqual(session_id, sid)
            self.stop.set()
            with self.assertRaises(host.ParentClosed):
                ready([], [], [], .25)
            self.stop.clear()
            return {'replied': 250, 'invalid': 0}
        with patch.object(host.socket, 'socket', return_value=udp), \
             patch.object(host, 'hello', return_value={'role': 'windows'}), \
             patch.object(host, 'send_control'), \
             patch.object(host, 'receive_control', return_value=hello), \
             patch.object(host, 'serve_replies', serve):
            self.assertEqual(host.serve_session(self.args, self.out, ctrl, 'c' * 32, self.stop), sid)
        self.assertTrue(udp.closed)
        self.assertEqual(len(udp.sent[0]), 256)
        result = json.loads((self.out / 'result.json').read_text())
        self.assertEqual(result['replied'], 250)

    def test_udp_closes_on_handshake_failure(self):
        udp = FakeSocket()
        with patch.object(host.socket, 'socket', return_value=udp), \
             patch.object(host, 'hello', return_value={}), \
             patch.object(host, 'send_control'), \
             patch.object(host, 'receive_control', side_effect=EOFError('peer gone')), \
             self.assertRaises(EOFError):
            host.serve_session(self.args, self.out, FakeSocket(), 'c' * 32, self.stop)
        self.assertTrue(udp.closed)

    def test_parser_requires_parent_ownership_and_checks_port(self):
        base = ['--bind', '169.254.55.221', '--peer', '169.254.55.222', '--out', str(self.out),
                '--ready-file', str(self.out / 'ready.json'), '--owner-token', 'a' * 32]
        with self.assertRaises(SystemExit):
            host.parser().parse_args(base)
        args = host.parser().parse_args(base + ['--parent-stdin'])
        self.assertEqual(args.owner_token, 'a' * 32)
        with self.assertRaises(SystemExit):
            host.parser().parse_args(base + ['--parent-stdin', '--port', '12345'])

    def test_main_ready_is_after_guard_and_before_sessions(self):
        ready = self.out / 'ready.json'
        output = self.out / 'host'
        history = []
        @contextmanager
        def guard(*args):
            history.append('guard_enter')
            try:
                yield {}
            finally:
                history.append('guard_exit')
        class Monitor:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            def start(self):
                history.append('monitor_start')
        def run(args, out, stop):
            history.append('sessions')
            r = json.loads(ready.read_text())
            self.assertEqual(r['owner_token'], 'a' * 32)
            self.assertEqual(r['meaning'], 'helper_started_not_clock_aligned')
            self.assertEqual(r['status'], 'ready')
            raise host.ParentClosed('done')
        module = types.SimpleNamespace(responder_guard=guard)
        stdin = types.SimpleNamespace(isatty=lambda: False, buffer=io.BytesIO())
        args = ['--bind', self.args.bind, '--peer', self.args.peer, '--out', str(output),
                '--ready-file', str(ready), '--owner-token', 'a' * 32, '--parent-stdin']
        with patch.dict(sys.modules, {'clock_instance': module}), \
             patch.object(host, 'host_platform', return_value='Windows'), \
             patch.object(host.sys, 'stdin', stdin), \
             patch.object(host.threading, 'Thread', Monitor), \
             patch.object(host, 'run_owned', run):
            self.assertEqual(host.main(args), 0)
        self.assertEqual(history, ['guard_enter', 'monitor_start', 'sessions', 'guard_exit'])
        self.assertEqual(json.loads((output / 'result.json').read_text())['status'], 'owner_closed')

    def test_main_busy_guard_does_not_publish_ready_or_open_session(self):
        ready = self.out / 'ready.json'
        output = self.out / 'host'
        @contextmanager
        def guard(*args):
            raise RuntimeError('responder busy')
            yield
        module = types.SimpleNamespace(responder_guard=guard)
        stdin = types.SimpleNamespace(isatty=lambda: False, buffer=io.BytesIO())
        args = ['--bind', self.args.bind, '--peer', self.args.peer, '--out', str(output),
                '--ready-file', str(ready), '--owner-token', 'a' * 32, '--parent-stdin']
        with patch.dict(sys.modules, {'clock_instance': module}), \
             patch.object(host, 'host_platform', return_value='Windows'), \
             patch.object(host.sys, 'stdin', stdin), \
             patch.object(host, 'run_owned') as run, \
             self.assertRaisesRegex(RuntimeError, 'busy'):
            host.main(args)
        run.assert_not_called()
        self.assertFalse(ready.exists())
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
