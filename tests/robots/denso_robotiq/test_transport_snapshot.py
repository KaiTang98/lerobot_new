"""Offline transport tests: only fake sockets, no LeRobot/device package loading."""
from collections import deque
import copy
import importlib
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[3] / 'src/lerobot/robots/denso_robotiq'
PACKAGE = '_denso_snapshot_test_package'
package = ModuleType(PACKAGE)
package.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = package
transport = importlib.import_module(PACKAGE + '.transport')


def packet(marker=1):
    return {'r_state_A': [float(marker+i) for i in range(25)],
            'r_state_B': [float(-marker-i) for i in range(25)],
            'r_action_A': [float(marker*100+i) for i in range(24)],
            'r_action_B': [float(-marker*100-i) for i in range(24)],
            'timestamp': 1700000000.0 + marker/100.,
            'future': {'marker': marker, 'nested': [True, None, {'integer': 2**60+1}]}}


def wire(msg):
    return (json.dumps(msg, separators=(',', ':'))+'\n').encode()


class FakeSocket:
    def __init__(self, chunks=(), stop=None, stop_on_last=True, send_error=None):
        self.chunks = deque(chunks)
        self.stop = stop
        self.stop_on_last = stop_on_last
        self.send_error = send_error
        self.sent = []
        self.shutdowns = []

    def recv(self, size):
        chunk = self.chunks.popleft() if self.chunks else b''
        if isinstance(chunk, BaseException):
            raise chunk
        if chunk and not self.chunks and self.stop_on_last:
            self.stop.set()
        return chunk

    def sendall(self, data):
        self.sent.append(data)
        if self.send_error:
            raise self.send_error

    def shutdown(self, how):
        self.shutdowns.append(how)


def new_transport():
    return transport.DensoTransport(SimpleNamespace(max_state_age_s=.5, io_timeout_s=.2))


def receive(robot, chunks, now=1_000_000_000, stop_on_last=True):
    robot.stop.clear()
    robot.sock = FakeSocket(chunks, robot.stop, stop_on_last)
    with patch.object(transport.time, 'monotonic_ns', return_value=now):
        robot._read()


class TransportSnapshotTests(unittest.TestCase):
    def snapshot(self, robot, now=1_050_000_000):
        with patch.object(transport.time, 'monotonic_ns', return_value=now):
            return robot.snapshot_with_telemetry()

    def test_latest_complete_packet_and_sequence(self):
        robot = new_transport()
        receive(robot, [wire(packet(1))+wire(packet(2))])
        result = self.snapshot(robot)
        self.assertEqual(set(result), {'state', 'raw_packet', 'telemetry', 'received_ns', 'sequence', 'age_s'})
        self.assertEqual(result['raw_packet'], packet(2))
        self.assertEqual(result['state']['curPos_J1_A'], 2.)
        self.assertEqual(result['telemetry']['desired_tew_pose_A'][0], 200.)
        self.assertEqual(result['received_ns'], 1_000_000_000)
        self.assertEqual(result['sequence'], 2)
        self.assertAlmostEqual(result['age_s'], .05)
        self.assertTrue(robot.ready.is_set())

    def test_fragmented_stream_keeps_complete_packet_count(self):
        robot = new_transport()
        blob = wire(packet(3))+wire(packet(4))
        receive(robot, [bytes([b]) for b in blob])
        result = self.snapshot(robot)
        self.assertEqual(result['sequence'], 2)
        self.assertEqual(result['raw_packet'], packet(4))

    def test_repeated_reads_preserve_original_receive_metadata(self):
        robot = new_transport()
        receive(robot, [wire(packet())])
        first, second = self.snapshot(robot), self.snapshot(robot, 1_100_000_000)
        self.assertEqual(first['received_ns'], second['received_ns'])
        self.assertEqual(first['sequence'], second['sequence'])
        self.assertAlmostEqual(second['age_s'], .1)
        self.assertEqual(robot.sequence, 1)

    def test_legacy_snapshot_contract_and_no_optional_work(self):
        robot = new_transport()
        receive(robot, [wire(packet(7))])
        with patch.object(transport.time, 'monotonic_ns', return_value=1_050_000_000), \
             patch.object(transport, 'deepcopy', side_effect=AssertionError('legacy raw copy')), \
             patch.object(transport, 'extract_controller_telemetry', side_effect=AssertionError('legacy extraction')):
            state, received, sequence, age = robot.snapshot()
        self.assertEqual(len(state), 18)
        self.assertEqual(state['curPos_J1_A'], 7.)
        self.assertEqual((received, sequence), (1_000_000_000, 1))
        self.assertAlmostEqual(age, .05)

    def test_returned_arrays_nested_values_and_state_do_not_alias(self):
        robot = new_transport()
        receive(robot, [wire(packet(7))])
        first = self.snapshot(robot)
        first['state']['curPos_J1_A'] = -999.
        first['raw_packet']['r_state_A'][0] = -888.
        first['raw_packet']['r_action_B'][0] = -777.
        first['raw_packet']['future']['nested'][2]['integer'] = -666
        first['telemetry']['desired_tew_pose_A'][0] = -555.
        second = self.snapshot(robot)
        self.assertEqual(second['raw_packet'], packet(7))
        self.assertEqual(second['state']['curPos_J1_A'], 7.)
        self.assertEqual(second['telemetry']['desired_tew_pose_A'][0], 700.)
        with patch.object(transport.time, 'monotonic_ns', return_value=1_050_000_000):
            old_state = robot.snapshot()[0]
            old_state['curPos_J1_A'] = -444.
            self.assertEqual(robot.snapshot()[0]['curPos_J1_A'], 7.)

    def test_invalid_optional_telemetry_does_not_disable_old_state(self):
        for missing in (False, True):
            msg = packet(5)
            if missing:
                del msg['r_action_A']
            else:
                msg['r_action_A'] = ['malformed', {'still': 'preserved'}]
                msg['timestamp'] = 'invalid'
            robot = new_transport()
            receive(robot, [wire(msg)])
            result = self.snapshot(robot)
            self.assertEqual(result['raw_packet'], msg)
            self.assertFalse(result['telemetry']['telemetry_valid'])
            self.assertIsNone(robot.error)
            with patch.object(transport.time, 'monotonic_ns', return_value=1_050_000_000):
                self.assertEqual(robot.snapshot()[0]['curPos_J1_A'], 5.)

    def test_current_record_is_stable_during_background_update(self):
        robot = new_transport()
        receive(robot, [wire(packet(10))])
        robot.stop.clear()
        robot.sock = FakeSocket([wire(packet(20))], robot.stop)
        go, done = threading.Event(), threading.Event()
        def writer():
            if go.wait(2):
                try:
                    robot._read()
                finally:
                    done.set()
        worker = threading.Thread(target=writer, daemon=True)
        worker.start()
        real_copy = copy.deepcopy
        def copying(raw):
            go.set()
            self.assertTrue(done.wait(2), 'Copy should not hold the receive lock')
            return real_copy(raw)
        try:
            with patch.object(transport.time, 'monotonic_ns', side_effect=[1_050_000_000, 2_000_000_000]), \
                 patch.object(transport, 'deepcopy', side_effect=copying):
                first = robot.snapshot_with_telemetry()
        finally:
            go.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(first['raw_packet'], packet(10))
        self.assertEqual(first['state']['curPos_J1_A'], 10.)
        self.assertEqual(first['telemetry']['desired_tew_pose_A'][0], 1000.)
        self.assertEqual((first['sequence'], first['received_ns']), (1, 1_000_000_000))
        second = self.snapshot(robot, 2_050_000_000)
        self.assertEqual(second['raw_packet'], packet(20))
        self.assertEqual((second['sequence'], second['received_ns']), (2, 2_000_000_000))

    def test_absent_stale_and_failed_state_checks_match_both_apis(self):
        for method in ('snapshot', 'snapshot_with_telemetry'):
            robot = new_transport()
            with self.assertRaisesRegex(RuntimeError, 'Denso state unavailable'):
                getattr(robot, method)()
            receive(robot, [wire(packet())])
            with patch.object(transport.time, 'monotonic_ns', return_value=1_500_000_000):
                getattr(robot, method)()  # Existing maximum age boundary is inclusive.
            with patch.object(transport.time, 'monotonic_ns', return_value=1_500_000_001):
                with self.assertRaisesRegex(TimeoutError, 'Windows state receive cache expired'):
                    getattr(robot, method)()
            original = ConnectionError('read failed')
            robot.error = original
            with self.assertRaisesRegex(RuntimeError, 'Denso state transport failed') as raised:
                getattr(robot, method)()
            self.assertIs(raised.exception.__cause__, original)

    def test_read_error_and_eof_still_fail_closed(self):
        bad = packet()
        bad['r_state_B'].pop()
        for chunks in ([wire(bad)], [b''], [OSError('read failure')]):
            robot = new_transport()
            receive(robot, chunks, stop_on_last=False)
            self.assertIsNotNone(robot.error)
            self.assertTrue(robot.ready.is_set())
            self.assertEqual(robot.sequence, 0)
            for method in ('snapshot', 'snapshot_with_telemetry'):
                with self.assertRaisesRegex(RuntimeError, 'Denso state transport failed'):
                    getattr(robot, method)()

    def test_socket_timeout_is_not_a_new_connection_failure(self):
        robot = new_transport()
        receive(robot, [transport.socket.timeout('no data yet'), wire(packet(6))])
        self.assertIsNone(robot.error)
        self.assertEqual(self.snapshot(robot)['raw_packet'], packet(6))

    def test_many_packets_keep_only_latest_snapshot(self):
        robot = new_transport()
        receive(robot, [wire(packet(i)) for i in range(1, 1001)])
        result = self.snapshot(robot)
        self.assertEqual(result['sequence'], 1000)
        self.assertEqual(result['raw_packet'], packet(1000))
        self.assertEqual(result['state']['curPos_J1_A'], 1000.)

    def test_send_bytes_and_failure_behavior_are_unchanged(self):
        robot = new_transport()
        robot.sock = FakeSocket()
        command = {'task': 'teleoperation', 'sm_A': {'action': [1., 2., 3., 0., 0., 0.],
                   'start_A': 1, 'end_A': 0, 'button_A': [0, 0]},
                   'sm_B': {'action': [0.]*6, 'start_B': 0, 'end_B': 1, 'button_B': [0, 0]}}
        robot.send(command)
        self.assertEqual(robot.sock.sent, [wire(command)])
        self.assertEqual(robot.sequence, 0)
        self.assertIsNone(robot.latest)
        robot.sock.send_error = TimeoutError('partial send possible')
        with self.assertRaisesRegex(ConnectionError, 'Send failed; controller adoption unknown'):
            robot.send(command)
        self.assertTrue(robot.stop.is_set())
        self.assertIsInstance(robot.error, TimeoutError)
        self.assertEqual(robot.sock.shutdowns, [transport.socket.SHUT_RDWR])
        with self.assertRaisesRegex(ConnectionError, 'Denso is disconnected'):
            robot.send(command)
        self.assertEqual(len(robot.sock.sent), 2)  # No automatic retry.


if __name__ == '__main__':
    with patch.object(transport.socket, 'socket', side_effect=AssertionError('Offline test: real socket forbidden')), \
         patch.object(transport.socket, 'create_connection', side_effect=AssertionError('Offline test: connection forbidden')):
        unittest.main(verbosity=2)
