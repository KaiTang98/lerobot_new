"""Batch clock tests with simulated sockets and clocks; no device access."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_calibration as cli
import clock_model as model
import clock_protocol as protocol
import clock_worker as worker


def forbid_external(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind',
                 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('Offline worker test attempted external access: '+event)


sys.addaudithook(forbid_external)
SID = 'a'*32
U0 = 500_000_000_000
OFFSET = 400_000_000_000
PERIOD = 20_000_000


def call_id(index):
    return '%032x' % (index+1)


def exchange(seq, at):
    return model.Exchange(SID, seq, at, at+OFFSET+50_000,
                          at+OFFSET+60_000, at+160_000, at+161_000)


def add_sample(replies, seq, at):
    replies.prune(max(0, at-worker.RETENTION_NS))
    replies.sent(seq, at)
    return replies.receive(protocol.pack(2, SID, seq, at, at+OFFSET+50_000,
                                        at+OFFSET+60_000), at+160_000, at+161_000)


def event(state, kind, at, index=None):
    value = {'event': kind, 'local_ns': at}
    if index is not None:
        value['call_id'] = call_id(index)
    state.event(value, at+1)


class BatchPhaseTests(unittest.TestCase):
    def make_state(self):
        state = worker.PhaseState(SID)
        event(state, 'warmup', U0)
        return state

    def fill(self, state, start, first_seq=0):
        for index in range(250):
            add_sample(state.replies, first_seq+index, start+index*PERIOD)

    def test_fifty_attempts_refit_and_keep_legacy_first(self):
        state = self.make_state()
        for attempt in range(50):
            start = U0+attempt*70_000_000_000
            self.fill(state, start, attempt*250)
            event(state, 'record_begin', start+5_000_000_000, attempt)
            row = state.calibrations[-1]
            self.assertEqual(row['call_id'], call_id(attempt))
            self.assertEqual(row['calibration']['status'], 'ok')
            self.assertEqual(row['calibration']['sample_count'], 250)
            self.assertEqual(row['calibration']['cutoff_ns'], start+5_000_000_000)
            self.assertEqual(state.phase, 'frozen')
            event(state, 'record_end', start+65_000_000_000, attempt)
            self.assertEqual(state.phase, 'warming')
            self.assertLessEqual(len(state.replies.samples), 501)
        self.assertEqual(len(state.calibrations), 50)
        self.assertEqual(state.call_id, call_id(0))
        self.assertEqual(state.calibration, state.calibrations[0]['calibration'])
        self.assertEqual(len({row['calibration']['calibration_id']
                              for row in state.calibrations}), 50)

    def test_retry_without_sufficient_new_samples_never_reuses_old_fit(self):
        state = self.make_state()
        self.fill(state, U0)
        event(state, 'record_begin', U0+5_000_000_000, 0)
        event(state, 'record_end', U0+65_000_000_000, 0)
        event(state, 'record_begin', U0+66_000_000_000, 1)
        self.assertEqual(state.calibrations[0]['calibration']['status'], 'ok')
        self.assertEqual(state.calibrations[1]['calibration']['reason'], 'insufficient_samples')
        self.assertIsNone(state.calibrations[1]['calibration']['model'])

    def test_late_available_and_future_probes_excluded_for_every_attempt(self):
        state = self.make_state()
        for attempt in range(2):
            start = U0+attempt*70_000_000_000
            self.fill(state, start, attempt*1000)
            cutoff = start+5_000_000_000
            state.replies.samples.extend([
                replace(exchange(attempt*1000+800, cutoff-PERIOD), available_ns=cutoff+1),
                exchange(attempt*1000+801, cutoff)])
            event(state, 'record_begin', cutoff, attempt)
            self.assertEqual(state.calibrations[-1]['calibration']['sample_count'], 250)
            event(state, 'record_end', cutoff+60_000_000_000, attempt)

    def test_long_reset_prunes_all_probe_containers(self):
        state = self.make_state()
        for index in range(9_000):
            at = U0+index*PERIOD
            if index % 7:
                add_sample(state.replies, index, at)
            else:
                state.replies.prune(at-worker.RETENTION_NS)
                state.replies.sent(index, at)
            self.assertLessEqual(len(state.replies.samples)+len(state.replies.pending), 501)
            self.assertEqual(state.replies.accepted, {s.seq for s in state.replies.samples})
        event(state, 'record_begin', U0+180_000_000_000, 0)
        self.assertEqual(state.calibration['status'], 'ok')
        self.assertGreater(state.replies.expired_pending, 0)

    def test_old_replies_are_unknown_and_not_restored(self):
        replies = protocol.Replies(SID)
        replies.sent(0, U0)
        replies.prune(U0+1)
        result = replies.receive(protocol.pack(2, SID, 0, U0, U0+OFFSET, U0+OFFSET+1),
                                 U0+11_000_000_000, U0+11_000_000_001)
        self.assertIsNone(result)
        self.assertEqual(replies.counts['unknown'], 1)
        self.assertEqual(replies.samples, [])

    def test_duplicate_calls_mismatched_end_and_invalid_order_rejected(self):
        state = self.make_state()
        event(state, 'record_begin', U0+5_000_000_000, 0)
        for kind, index in [('record_begin', 1), ('record_end', 1), ('warmup', None)]:
            with self.assertRaises(ValueError):
                event(state, kind, U0+6_000_000_000, index)
        event(state, 'record_end', U0+7_000_000_000, 0)
        with self.assertRaises(ValueError):
            event(state, 'record_begin', U0+8_000_000_000, 0)
        with self.assertRaises(ValueError):
            event(worker.PhaseState(SID), 'record_begin', U0+5_000_000_000, 0)

    def test_attempt_and_event_limits(self):
        state = self.make_state()
        with patch.object(worker, 'MAX_ATTEMPTS', 2):
            for index in range(2):
                event(state, 'record_begin', U0+(5+index*10)*1_000_000_000, index)
                event(state, 'record_end', U0+(6+index*10)*1_000_000_000, index)
            with self.assertRaises(ValueError):
                event(state, 'record_begin', U0+30_000_000_000, 2)
        with patch.object(worker, 'MAX_EVENTS', len(state.events)):
            with self.assertRaises(ValueError):
                event(state, 'stop', U0+30_000_000_000)
        self.assertEqual(worker.MAX_ATTEMPTS, 500)
        self.assertEqual(worker.MAX_EVENTS, 2048)
        self.assertEqual(worker.MAX_RUNTIME_NS, 14_400_000_000_000)

    def test_invalidation_starts_at_current_attempt_not_previous_end(self):
        state = self.make_state()
        event(state, 'record_begin', U0+5_000_000_000, 0)
        event(state, 'record_end', U0+65_000_000_000, 0)
        event(state, 'record_begin', U0+70_000_000_000, 1)
        state.invalidate()
        self.assertEqual(state.invalid_after_ns, U0+70_000_000_000)


class ListenerTests(unittest.TestCase):
    def test_reuse_address_precedes_bind_in_both_linux_listeners(self):
        class Listener:
            def __init__(self): self.trace = []; self.closed = False
            def __enter__(self): return self
            def __exit__(self, *args): self.closed = True
            def setsockopt(self, level, name, value): self.trace.append(('option', level, name, value))
            def bind(self, endpoint): self.trace.append(('bind', endpoint))
            def listen(self, backlog): pass
            def settimeout(self, timeout): pass
            def accept(self): raise TimeoutError('test handshake boundary')
        for target in ('worker', 'cli'):
            listener = Listener()
            with patch.object(worker.socket, 'socket', return_value=listener), \
                 patch.object(cli, 'host_platform', return_value='Linux'), \
                 tempfile.TemporaryDirectory() as temp, self.assertRaises(TimeoutError):
                if target == 'worker':
                    with ExitStack() as stack:
                        worker.handshake(stack, dict(bind='127.0.0.1', peer='127.0.0.1',
                                                    port=33684, connect_timeout_s=1), SID)
                else:
                    args = types.SimpleNamespace(bind='127.0.0.1', peer='127.0.0.1',
                                                 port=33684, connect_timeout=1)
                    cli.calibrate_live(args, Path(temp))
            self.assertEqual(listener.trace[:2], [
                ('option', worker.socket.SOL_SOCKET, worker.socket.SO_REUSEADDR, 1),
                ('bind', ('127.0.0.1', 33684))])
            self.assertTrue(listener.closed)


class WorkerStreamTests(unittest.TestCase):
    def test_two_attempts_stream_every_exchange_and_manifest(self):
        clock = types.SimpleNamespace(at=U0)
        schedule = [(U0, 'warmup', None), (U0+6_000_000_000, 'record_begin', 0),
                    (U0+7_000_000_000, 'record_end', 0),
                    (U0+13_000_000_000, 'record_begin', 1),
                    (U0+14_000_000_000, 'record_end', 1),
                    (U0+15_000_000_000, 'stop', None)]
        class IPC:
            def __init__(self): self.sent = []; self.ready = None
            def send(self, raw): self.sent.append(protocol.decode_json(raw)); return len(raw)
            def recv(self, size): return protocol.encode_json(self.ready)
        ipc = IPC()
        class UDP:
            def __init__(self): self.queue = []; self.sent_count = 0
            def send(self, raw):
                _, seq, t1, _, _ = protocol.unpack(raw, SID)
                self.queue.append((t1+160_000, protocol.pack(2, SID, seq, t1,
                                                         t1+OFFSET+50_000, t1+OFFSET+60_000)))
                self.sent_count += 1
                return len(raw)
            def recv(self, size): return self.queue.pop(0)[1]
        udp = UDP()
        ctrl = object()
        def ready(readers, writers, errors, timeout):
            deadline = clock.at+round(timeout*1e9)
            if udp.queue and udp.queue[0][0] <= deadline:
                clock.at = max(clock.at, udp.queue[0][0])
                return [udp], [], []
            if schedule and schedule[0][0] <= deadline:
                at, kind, index = schedule.pop(0)
                clock.at = max(clock.at, at)
                ipc.ready = {'event': kind, 'local_ns': at}
                if index is not None: ipc.ready['call_id'] = call_id(index)
                return [ipc], [], []
            clock.at = deadline
            return [], [], []
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            with patch.object(worker.uuid, 'uuid4', return_value=types.SimpleNamespace(hex=SID)), \
                 patch.object(worker, 'handshake', return_value=(ctrl, udp, {})), \
                 patch.object(worker, 'send_control') as control, \
                 patch.object(worker.time, 'monotonic_ns', side_effect=lambda: clock.at), \
                 patch.object(worker.select, 'select', side_effect=ready), \
                 patch.object(worker.os, 'getppid', return_value=123):
                self.assertEqual(worker.run_worker(ipc, {}, out, 123), 0)
            result = protocol.decode_json((out/'worker_result.json').read_bytes())
            rows = list(protocol.read_jsonl(out/'calibrations.jsonl'))
            exchanges = list(protocol.read_jsonl(out/'exchanges.jsonl'))
            self.assertEqual(result['schema'], 'clock_recording_worker.v2')
            self.assertEqual(result['calibration_call_ids'], [call_id(0), call_id(1)])
            self.assertEqual(result['calibration_call_id'], call_id(0))
            self.assertEqual(result['invalid_after_ns'], None)
            self.assertEqual(len(exchanges), udp.sent_count)
            self.assertGreater(len(exchanges), 500)
            self.assertEqual([row['calibration']['status'] for row in rows], ['ok', 'ok'])
            self.assertEqual(protocol.decode_json((out/'calibration.json').read_bytes()), rows[0]['calibration'])
            for start, end in [(U0+6_000_000_000, U0+7_000_000_000),
                               (U0+13_000_000_000, U0+14_000_000_000)]:
                self.assertFalse(any(start < row['t1_ns'] < end for row in exchanges))
            control.assert_called_once_with(ctrl, {'op': 'done', 'session_id': SID})


if __name__ == '__main__':
    unittest.main()
