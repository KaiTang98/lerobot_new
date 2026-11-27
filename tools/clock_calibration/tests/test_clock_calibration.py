"""Offline tests: real sockets, subprocesses and native-library loads are blocked."""
from dataclasses import asdict, replace
import copy
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_calibration as cli
import clock_model as cm
import clock_protocol as cp


def deny_hardware(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind', 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('Offline test attempted external access: ' + event)


sys.addaudithook(deny_hardware)
SID = '1' * 32
OTHER = '2' * 32
U0, W0 = 537_000_000_000_000, 8_700_000_000_000_000
CUTOFF = U0 + cm.WINDOW_NS


def windows(u, rate=10., offset_us=100.):
    delta = u - U0
    return W0 + delta + round(delta * rate * 1e-6 + offset_us * 1000)


def samples(rate=10., d1=50_000, d2=100_000, offset_us=100.):
    result = []
    for seq in range(250):
        t1 = U0 + seq * 20_000_000
        t4 = t1 + d1 + 10_000 + d2
        result.append(cm.Exchange(SID, seq, t1, windows(t1+d1, rate, offset_us),
                                  windows(t1+d1+10_000, rate, offset_us), t4, t4+1000))
    return result


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.samples = samples()
        self.cal = cm.fit(self.samples, CUTOFF, SID)

    def test_known_affine_and_asymmetric_delay(self):
        self.assertEqual(self.cal['status'], 'ok')
        for dt in (0, 30, 60):
            u = CUTOFF + dt * 1_000_000_000
            error_ms = abs(cm.map_value(self.cal['model'], windows(u)) - u) / 1e6
            self.assertLessEqual(error_ms, cm.projection_ms(self.cal['model'], u) + .000001)

    def test_all_nominal_samples_retained(self):
        self.assertEqual(self.cal['sample_count'], 250)
        self.assertEqual(self.cal['sample_span_ns'], 4_980_000_000)
        cm.validate_calibration(self.cal)

    def test_neither_late_nor_future_sample_changes_fit(self):
        late = replace(self.samples[-1], seq=999, available_ns=CUTOFF+1)
        future = replace(self.samples[-1], seq=1000, t1_ns=CUTOFF,
                         t4_ns=CUTOFF+1000, available_ns=CUTOFF+1000)
        self.assertEqual(self.cal, cm.fit(self.samples+[late, future], CUTOFF, SID))

    def test_unavailable_exactly_at_cutoff_is_excluded(self):
        late = replace(self.samples[-1], available_ns=CUTOFF)
        other = cm.fit(self.samples[:-1]+[late], CUTOFF, SID)
        self.assertEqual(other['sample_count'], 249)

    def test_reordering_does_not_change_fit(self):
        self.assertEqual(self.cal, cm.fit(list(reversed(self.samples)), CUTOFF, SID))

    def test_duplicate_is_not_extra_evidence(self):
        self.assertEqual(cm.fit(self.samples+[self.samples[0]], CUTOFF, SID)['reason'], 'duplicate_sequence')

    def test_selected_other_session_rejected(self):
        changed = [replace(s, session_id=OTHER) if s.seq == 1 else s for s in self.samples]
        self.assertEqual(cm.fit(changed, CUTOFF, SID)['reason'], 'session_mismatch')

    def test_packet_loss_can_pass_with_coverage(self):
        retained = [s for s in self.samples if s.seq % 6 != 3]
        self.assertEqual(cm.fit(retained, CUTOFF, SID)['status'], 'ok')

    def test_insufficient_count_fails(self):
        self.assertEqual(cm.fit(self.samples[:199], CUTOFF, SID)['reason'], 'insufficient_samples')

    def test_short_span_fails(self):
        self.assertEqual(cm.fit(self.samples[20:], CUTOFF, SID)['reason'], 'insufficient_time_coverage')

    def test_interior_gap_fails(self):
        kept = [s for s in self.samples if not 100 <= s.seq <= 120]
        self.assertEqual(cm.fit(kept, CUTOFF, SID)['reason'], 'insufficient_time_coverage')

    def test_large_delay_is_reported_as_low_quality(self):
        cal = cm.fit(samples(d1=2_000_000, d2=2_000_000), CUTOFF, SID)
        self.assertNotEqual(cal['status'], 'ok')

    def test_clock_step_not_silently_fitted(self):
        changed = [replace(s, t2_ns=s.t2_ns+20_000_000, t3_ns=s.t3_ns+20_000_000)
                   if s.seq > 120 else s for s in self.samples]
        self.assertEqual(cm.fit(changed, CUTOFF, SID)['reason'], 'inconsistent_clock_relation')

    def test_excessive_rate_fails(self):
        self.assertNotEqual(cm.fit(samples(rate=3000), CUTOFF, SID)['status'], 'ok')

    def test_boolean_float_negative_and_rollback_rejected(self):
        for key, value in [('seq', True), ('t1_ns', 2.5), ('t2_ns', -1),
                           ('t3_ns', self.samples[0].t2_ns-1),
                           ('available_ns', self.samples[0].t4_ns-1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.samples[0], **{key: value})

    def test_overflow_horizon_rejected(self):
        with self.assertRaises(ValueError):
            cm.fit([], 2**63-1, SID)

    def test_expiry_uses_recorded_time_and_includes_wait(self):
        u = CUTOFF+60_000_000_000
        self.assertEqual(cm.convert(self.cal, windows(u-1_000_000), u, SID)['status'], 'ok')
        self.assertEqual(cm.convert(self.cal, windows(u), u+1, SID)['status'], 'expired')

    def test_session_change_and_known_invalidation(self):
        u = CUTOFF+1_000_000_000
        self.assertEqual(cm.convert(self.cal, windows(u), u, OTHER)['status'], 'session_mismatch')
        self.assertEqual(cm.convert(self.cal, windows(u), u, SID, invalid_after_ns=u)['status'], 'session_invalidated')

    def test_future_observation_not_used_to_refit(self):
        before = copy.deepcopy(self.cal)
        for i in range(60):
            u = CUTOFF+i*1_000_000_000
            cm.convert(self.cal, windows(u), u, SID)
        self.assertEqual(self.cal, before)

    def test_old_source_and_pre_recording_query_rejected(self):
        self.assertEqual(cm.convert(self.cal, windows(U0-1_000_000_000), CUTOFF, SID)['status'],
                         'source_timestamp_out_of_range')
        self.assertEqual(cm.convert(self.cal, windows(U0), CUTOFF-1, SID)['status'], 'before_recording_window')

    def test_checksum_detects_changed_model(self):
        changed = copy.deepcopy(self.cal)
        changed['model']['rate_ppm'] += 1
        with self.assertRaises(ValueError):
            cm.validate_calibration(changed)

    def test_nan_or_wrong_clock_file_rejected(self):
        for key, value in [('source_clock', 'utc'), ('model', float('nan'))]:
            changed = copy.deepcopy(self.cal)
            changed[key] = value
            with self.assertRaises(ValueError):
                cm.validate_calibration(changed)

    def test_large_epochs_preserve_nanoseconds(self):
        base = 2**60
        model = {'ubuntu_origin_ns': base, 'windows_origin_ns': base+10_000,
                 'rate_ppm': 0., 'offset_us': 0.}
        self.assertEqual(cm.map_value(model, base+10_001), base+1)


class BytesSocket:
    def __init__(self, raw=b'', chunk=1):
        self.raw = bytearray(raw)
        self.sent = bytearray()
        self.chunk = chunk
        self.closed = False
    def recv(self, count):
        count = min(count, self.chunk)
        value = bytes(self.raw[:count])
        del self.raw[:count]
        return value
    def sendall(self, data):
        self.sent.extend(data)
    def settimeout(self, value):
        self.timeout = value
    def setsockopt(self, level, option, value):
        self.option = (level, option, value)
    def close(self):
        self.closed = True
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.close()


def control_bytes(obj):
    s = BytesSocket()
    cp.send_control(s, obj)
    return bytes(s.sent)


class ProtocolTests(unittest.TestCase):
    def test_binary_roundtrip_integer_precision(self):
        raw = cp.pack(2, SID, 5, 2**60+1, 2**60+2, 2**60+3)
        self.assertEqual(cp.unpack(raw, SID), (2, 5, 2**60+1, 2**60+2, 2**60+3))

    def test_bad_datagrams_rejected(self):
        raw = cp.pack(1, SID, 1, 123)
        for bad in (raw[:-1], raw+b'x', b'BAD!'+raw[4:], raw[:-1]+b'x', cp.pack(1, OTHER, 1, 123)):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                cp.unpack(bad, SID)

    def test_invalid_request_and_rollback_rejected(self):
        for args in [(1, SID, 1, 2, 3, 4), (2, SID, 1, 2, 4, 3), (0, SID, 1)]:
            with self.assertRaises(ValueError):
                cp.pack(*args)

    def test_tcp_fragmentation(self):
        obj = {'op': 'done', 'session_id': SID}
        self.assertEqual(cp.receive_control(BytesSocket(control_bytes(obj))), obj)

    def test_tcp_combined_frames(self):
        s = BytesSocket(control_bytes({'a': 1})+control_bytes({'b': 2}), chunk=4096)
        self.assertEqual(cp.receive_control(s), {'a': 1})
        self.assertEqual(cp.receive_control(s), {'b': 2})

    def test_control_length_eof_and_deadline(self):
        with self.assertRaises(ValueError):
            cp.receive_control(BytesSocket(struct.pack('!I', 99999)))
        with self.assertRaises(EOFError):
            cp.receive_control(BytesSocket(b'\x00\x00'))
        ticks = iter((0., 6.))
        with self.assertRaises(TimeoutError):
            cp.receive_control(BytesSocket(control_bytes({'ok': True})), now=lambda: next(ticks))

    def test_nonfinite_duplicate_keys_and_nonobject(self):
        for raw in (b'{"n":NaN}', b'{"n":1,"n":2}'):
            with self.assertRaises(ValueError):
                cp.decode_json(raw)
        with self.assertRaises(ValueError):
            cp.receive_control(BytesSocket(control_bytes([1, 2])))

    def test_reserved_addresses_and_ports(self):
        for value in (0, 123, 12343, 12344, 12345, 65536, True):
            with self.assertRaises(ValueError):
                cp.port(value)
        for value in ('0.0.0.0', '224.0.0.1', '255.255.255.255'):
            with self.assertRaises(ValueError):
                cp.address(value)
        self.assertEqual(cp.port(33684), 33684)

    def test_wrong_peer_protocol_clock_or_port_rejected(self):
        good = cli.hello('windows', SID, 45000)
        cp.check_hello(good, 'windows')
        for change in ({'protocol': 'old'}, {'clock': {'domain': 'utc'}},
                       {'instance_id': 'bad'}, {'udp_port': 12345}, {'role': 'ubuntu'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cp.check_hello({**good, **change}, 'windows')

    def test_reply_reordering_duplicate_unknown_and_capacity(self):
        r = cp.Replies(SID)
        r.sent(0, 10); r.sent(1, 20)
        r.receive(cp.pack(2, SID, 1, 20, 30, 40), 100, 101)
        r.receive(cp.pack(2, SID, 0, 10, 20, 30), 110, 111)
        r.receive(cp.pack(2, SID, 1, 20, 30, 40), 120, 121)
        r.receive(cp.pack(2, SID, 8, 20, 30, 40), 120, 121)
        r.receive(b'x', 120, 121)
        self.assertEqual([s.seq for s in r.samples], [1, 0])
        self.assertEqual(r.counts, dict(invalid=1, duplicate=1, unknown=1))
        for i in range(2, 300):
            r.sent(i, i)
        with self.assertRaises(ValueError):
            r.sent(300, 300)

    def test_availability_stamped_after_decode(self):
        r = cp.Replies(SID); r.sent(0, 10)
        r.receive(cp.pack(2, SID, 0, 10, 20, 30), 100, lambda: 200)
        self.assertEqual(r.samples[0].available_ns, 200)


class Clock:
    def __init__(self, value=U0):
        self.value = value
    def now(self):
        return self.value
    def seconds(self):
        return self.value/1e9
    def sleep(self, dt):
        self.value += round(dt*1e9)


class SimulatedUdp:
    def __init__(self, clock):
        self.clock = clock
        self.queue = []
        self.sent_count = 0
    def send(self, raw):
        kind, seq, t1, _, _ = cp.unpack(raw, SID)
        self.queue.append(cp.pack(2, SID, seq, t1, windows(t1+50_000), windows(t1+60_000)))
        self.sent_count += 1
        return len(raw)
    def recv(self, size):
        return self.queue.pop(0)
    def ready(self, readers, writers, errors, timeout):
        if self.queue:
            self.clock.value += 160_000
            return [self], [], []
        self.clock.sleep(timeout)
        return [], [], []


class RuntimeTests(unittest.TestCase):
    def test_full_five_second_exchange_with_fake_io(self):
        clock = Clock(); udp = SimulatedUdp(clock); replies = cp.Replies(SID)
        cutoff, counts = cli.collect_window(object(), udp, replies, now=clock.now, ready=udp.ready)
        self.assertEqual(cutoff, CUTOFF)
        self.assertEqual(counts['sent'], 250)
        self.assertEqual(counts['missing'], 0)
        self.assertEqual(cm.fit(replies.samples, cutoff, SID)['status'], 'ok')

    def test_collector_scheduling_stall_has_no_catchup_burst(self):
        clock = Clock(); udp = SimulatedUdp(clock); calls = []
        def ready(*args):
            if not calls:
                clock.value += 400_000_000
            calls.append(clock.value)
            return udp.ready(*args)
        replies = cp.Replies(SID)
        _, counts = cli.collect_window(object(), udp, replies, now=clock.now, ready=ready)
        self.assertGreater(counts['skipped_slots'], 0)
        times = [s.t1_ns for s in replies.samples]
        self.assertGreater(min(b-a for a, b in zip(times, times[1:])), 1_000_000)

    def test_disconnect_during_sampling(self):
        clock = Clock(); udp = SimulatedUdp(clock); ctrl = object()
        with self.assertRaises(EOFError):
            cli.collect_window(ctrl, udp, cp.Replies(SID), now=clock.now,
                               ready=lambda *args: ([ctrl], [], []))

    def test_clock_rollback_during_sampling(self):
        ticks = iter((100_000_000_000, 99_000_000_000))
        with self.assertRaises(ValueError):
            cli.collect_window(object(), object(), cp.Replies(SID), now=lambda: next(ticks))

    def test_responder_does_not_wait_forever(self):
        clock = Clock()
        def ready(*args):
            clock.sleep(.25)
            return [], [], []
        with self.assertRaises(TimeoutError):
            cli.serve_replies(object(), object(), SID, now=clock.now, ready=ready)

    def test_responder_protocol_and_clean_completion(self):
        clock = Clock()
        ctrl = BytesSocket(control_bytes({'op': 'done', 'session_id': SID}))
        udp = BytesSocket(cp.pack(1, SID, 3, U0), chunk=cp.SIZE)
        udp.send = lambda raw: (udp.sent.extend(raw) or len(raw))
        calls = []
        def ready(*args):
            clock.sleep(.001)
            calls.append(1)
            return ([udp] if len(calls) == 1 else [ctrl]), [], []
        result = cli.serve_replies(ctrl, udp, SID, now=clock.now, ready=ready)
        self.assertEqual(result['replied'], 1)
        self.assertEqual(cp.unpack(bytes(udp.sent), SID)[:3], (2, 3, U0))

    def test_connect_retry_start_order_and_timeout_cleanup(self):
        clock = Clock(0); sockets = []
        class S(BytesSocket):
            def bind(self, value): pass
            def connect(self, value):
                if len(sockets) < 3:
                    raise ConnectionRefusedError()
        def factory(*args):
            s = S(); sockets.append(s); return s
        result = cli.connect_retry('a', 'b', 33684, 1, factory=factory, now=clock.seconds, sleep=clock.sleep)
        self.assertTrue(all(s.closed for s in sockets[:-1]))
        self.assertIs(result, sockets[-1])
        clock = Clock(0); sockets.clear()
        with self.assertRaises(TimeoutError):
            cli.connect_retry('a', 'b', 33684, .1, factory=factory, now=clock.seconds, sleep=clock.sleep)
        self.assertTrue(all(s.closed for s in sockets))

    def test_keyboard_interrupt_closes_owned_socket(self):
        s = BytesSocket()
        s.bind = lambda value: None
        s.connect = lambda value: (_ for _ in ()).throw(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            cli.connect_retry('a', 'b', 33684, 1, factory=lambda *args: s)
        self.assertTrue(s.closed)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='clock_offline_')
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_output_never_overwrites(self):
        path = self.root/'one.json'
        cp.write_json(path, {'value': 1})
        with self.assertRaises(FileExistsError): cp.write_json(path, {'value': 2})
        self.assertEqual(cp.decode_json(path.read_bytes()), {'value': 1})
        with self.assertRaises(FileExistsError): cp.new_output(self.root)

    def test_partial_and_oversized_lines_rejected(self):
        for name, raw in [('partial', b'{"a":1}'), ('big', b' '*65537+b'\n')]:
            path = self.root/name; path.write_bytes(raw)
            with self.assertRaises(ValueError): list(cp.read_jsonl(path))

    def test_full_offline_fit_and_conversion(self):
        inp = self.root/'samples.jsonl'
        cp.write_jsonl(inp, [asdict(s) for s in samples()])
        raw = inp.read_bytes()
        out = self.root/'fit'
        self.assertEqual(cli.main(['fit', '--input', str(inp), '--cutoff-ns', str(CUTOFF),
                                   '--session-id', SID, '--out', str(out)]), 0)
        queries = self.root/'queries.jsonl'
        cp.write_jsonl(queries, [dict(session_id=SID, windows_ns=windows(CUTOFF),
                                      observation_ns=CUTOFF+1_000_000, tag={'frame': 0}),
                                dict(session_id=OTHER, windows_ns=windows(CUTOFF), observation_ns=CUTOFF)])
        mapped = self.root/'mapped'
        self.assertEqual(cli.main(['convert', '--calibration', str(out/'calibration.json'),
                                   '--input', str(queries), '--out', str(mapped)]), 2)
        rows = list(cp.read_jsonl(mapped/'mapped_timestamps.jsonl'))
        self.assertEqual([r['status'] for r in rows], ['ok', 'session_mismatch'])
        self.assertEqual(rows[0]['tag'], {'frame': 0})
        self.assertEqual(inp.read_bytes(), raw)

    def test_failure_status_and_no_silent_success(self):
        inp = self.root/'bad.jsonl'; inp.write_bytes(b'bad\n')
        out = self.root/'out'
        with self.assertRaises(ValueError):
            cli.main(['fit', '--input', str(inp), '--cutoff-ns', str(CUTOFF),
                      '--session-id', SID, '--out', str(out)])
        self.assertEqual(cp.decode_json((out/'result.json').read_bytes())['status'], 'error')

    def test_interrupt_recorded_without_controlling_other_process(self):
        out = self.root/'out'
        with patch.object(cli, 'fit_file', side_effect=KeyboardInterrupt()), self.assertRaises(KeyboardInterrupt):
            cli.main(['fit', '--input', 'unused', '--cutoff-ns', str(CUTOFF), '--session-id', SID, '--out', str(out)])
        self.assertEqual(cp.decode_json((out/'result.json').read_bytes())['status'], 'interrupted')

    def test_disk_failure_preserves_original_exception(self):
        out = self.root/'out'
        real_write = cli.write_json
        def write(path, data):
            if path.name == 'result.json': raise OSError('disk full')
            real_write(path, data)
        with patch.object(cli, 'fit_file', side_effect=ValueError('original')), patch.object(cli, 'write_json', write):
            with self.assertRaisesRegex(ValueError, 'original'):
                cli.main(['fit', '--input', 'unused', '--cutoff-ns', str(CUTOFF), '--session-id', SID, '--out', str(out)])

    def test_live_functions_refuse_wrong_platform(self):
        args = type('Args', (), {})()
        with patch.object(cli, 'host_platform', return_value='Windows'), self.assertRaises(ValueError):
            cli.calibrate_live(args, self.root)
        with patch.object(cli, 'host_platform', return_value='Linux'), self.assertRaises(ValueError):
            cli.respond_live(args, self.root)

    def fake_calibration_sockets(self, peer='169.254.55.221', bind_error=None):
        remote = cli.hello('windows', OTHER, 45000)
        ctrl = BytesSocket(control_bytes(remote), chunk=4096)
        listener = BytesSocket()
        def bind(value):
            if bind_error: raise bind_error
        listener.bind = bind
        listener.listen = lambda count: None
        listener.accept = lambda: (ctrl, (peer, 50000))
        udp = BytesSocket(cp.pack(0, SID), chunk=cp.SIZE)
        udp.bind = lambda value: None
        udp.connect = lambda value: None
        udp.getsockname = lambda: ('169.254.55.222', 45001)
        return listener, ctrl, udp

    def test_live_calibration_handshake_output_and_owned_cleanup(self):
        listener, ctrl, udp = self.fake_calibration_sockets()
        args = type('Args', (), dict(bind='169.254.55.222', peer='169.254.55.221',
                                     port=33684, connect_timeout=1))()
        def collect(control, data, replies):
            replies.samples.extend(samples())
            return CUTOFF, {'sent': 250, 'missing': 0}
        with patch.object(cli, 'host_platform', return_value='Linux'), \
             patch.object(cli.uuid, 'uuid4', return_value=type('UUID', (), {'hex': SID})()), \
             patch.object(cli.socket, 'socket', side_effect=[listener, udp]), \
             patch.object(cli, 'collect_window', collect):
            self.assertTrue(cli.calibrate_live(args, self.root))
        self.assertTrue(all(s.closed for s in (listener, ctrl, udp)))
        self.assertEqual(len(list(cp.read_jsonl(self.root/'exchanges.jsonl'))), 250)
        self.assertEqual(cp.decode_json((self.root/'calibration.json').read_bytes())['status'], 'ok')

    def test_port_in_use_closes_owned_listener(self):
        listener, ctrl, udp = self.fake_calibration_sockets(bind_error=OSError('port in use'))
        args = type('Args', (), dict(bind='169.254.55.222', peer='169.254.55.221', port=33684))()
        with patch.object(cli, 'host_platform', return_value='Linux'), \
             patch.object(cli.socket, 'socket', return_value=listener), self.assertRaisesRegex(OSError, 'port in use'):
            cli.calibrate_live(args, self.root)
        self.assertTrue(listener.closed)
        self.assertFalse(ctrl.closed)  # Never accepted/owned by this operation.

    def test_unexpected_peer_rejected_and_closed(self):
        listener, ctrl, udp = self.fake_calibration_sockets(peer='169.254.55.223')
        args = type('Args', (), dict(bind='169.254.55.222', peer='169.254.55.221', port=33684, connect_timeout=1))()
        with patch.object(cli, 'host_platform', return_value='Linux'), \
             patch.object(cli.socket, 'socket', return_value=listener), self.assertRaises(ValueError):
            cli.calibrate_live(args, self.root)
        self.assertTrue(listener.closed and ctrl.closed)

    def test_interrupt_sampling_and_failed_partial_write_keep_original(self):
        listener, ctrl, udp = self.fake_calibration_sockets()
        args = type('Args', (), dict(bind='169.254.55.222', peer='169.254.55.221', port=33684, connect_timeout=1))()
        with patch.object(cli, 'host_platform', return_value='Linux'), \
             patch.object(cli.uuid, 'uuid4', return_value=type('UUID', (), {'hex': SID})()), \
             patch.object(cli.socket, 'socket', side_effect=[listener, udp]), \
             patch.object(cli, 'collect_window', side_effect=KeyboardInterrupt()), \
             patch.object(cli, 'write_jsonl', side_effect=OSError('disk full')), self.assertRaises(KeyboardInterrupt):
            cli.calibrate_live(args, self.root)
        self.assertTrue(all(s.closed for s in (listener, ctrl, udp)))

    def test_responder_full_handshake_fake_io(self):
        remote = cli.hello('ubuntu', OTHER, 45000, SID)
        ctrl = BytesSocket(control_bytes(remote), chunk=4096)
        udp = BytesSocket()
        udp.bind = lambda address: None
        udp.connect = lambda address: None
        udp.getsockname = lambda: ('169.254.55.221', 45001)
        udp.send = lambda data: (udp.sent.extend(data) or len(data))
        args = type('Args', (), dict(bind='169.254.55.221', peer='169.254.55.222',
                                     port=33684, connect_timeout=1, repeat=False))()
        with patch.object(cli, 'host_platform', return_value='Windows'), \
             patch.object(cli, 'connect_retry', return_value=ctrl), \
             patch.object(cli.socket, 'socket', return_value=udp), \
             patch.object(cli, 'serve_replies', return_value={'replied': 250, 'invalid': 0}):
            self.assertTrue(cli.respond_live(args, self.root))
        self.assertTrue(ctrl.closed and udp.closed)
        self.assertEqual(cp.unpack(bytes(udp.sent), SID), (0, 0, 0, 0, 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
