"""Offline tests; run this file directly with python -B (no pytest fixtures)."""
import copy
import importlib.util
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch


# Load the pure module only: no LeRobot registration, sockets or device imports.
CORE_PATH = Path(__file__).resolve().parents[3] / 'src/lerobot/robots/denso_robotiq/core.py'
spec = importlib.util.spec_from_file_location('denso_core_offline', CORE_PATH)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

DATA_FIELDS = (
    'actual_wrench_A', 'controller_task_A', 'desired_tew_pose_A',
    'desired_twist_total_A', 'desired_twist_teleop_A', 'desired_wrench_A',
    'windows_wall_time_s',
)


def packet():
    return {
        'r_state_A': [float(i) for i in range(25)],
        'r_state_B': [float(i) for i in range(100, 125)],
        'r_action_A': [float(i) for i in range(200, 224)],
        'r_action_B': [float(i) for i in range(300, 324)],
        'timestamp': 1700000000.1234567,
    }


def wire(msg):
    return (json.dumps(msg, separators=(',', ':')) + '\n').encode()


class ControllerTelemetryTests(unittest.TestCase):
    def assert_unavailable(self, msg, field=None):
        result = core.extract_controller_telemetry(msg)
        self.assertIs(result['telemetry_valid'], False)
        self.assertIsInstance(result['telemetry_error'], str)
        self.assertTrue(result['telemetry_error'])
        if field is not None:
            self.assertIn(field, result['telemetry_error'])
        for key in DATA_FIELDS:
            self.assertIsNone(result[key], key)
        json.dumps(result, allow_nan=False)
        return result

    def test_exact_slices_and_robot_a_only(self):
        result = core.extract_controller_telemetry(packet())
        self.assertEqual(result, {
            'actual_wrench_A': [18., 19., 20., 21., 22., 23.],
            'controller_task_A': 24.,
            'desired_tew_pose_A': [200., 201., 202., 203., 204., 205.],
            'desired_twist_total_A': [206., 207., 208., 209., 210., 211.],
            'desired_twist_teleop_A': [212., 213., 214., 215., 216., 217.],
            'desired_wrench_A': [218., 219., 220., 221., 222., 223.],
            'windows_wall_time_s': packet()['timestamp'],
            'telemetry_valid': True, 'telemetry_error': None,
        })
        msg = packet()
        del msg['r_state_B']
        del msg['r_action_B']
        self.assertEqual(core.extract_controller_telemetry(msg), result)

    def test_missing_required_telemetry_fields(self):
        for key in ('r_state_A', 'r_action_A', 'timestamp'):
            with self.subTest(key=key):
                msg = packet()
                del msg[key]
                self.assert_unavailable(msg, key)

    def test_wrong_array_shapes_and_types(self):
        for key, size in (('r_state_A', 25), ('r_action_A', 24)):
            for value in (None, {}, '123', tuple(range(size)), [], [0.]*(size-1), [0.]*(size+1)):
                with self.subTest(key=key, value=value):
                    msg = packet()
                    msg[key] = value
                    self.assert_unavailable(msg, key)

    def test_every_array_element_rejects_invalid_numbers(self):
        for key, size in (('r_state_A', 25), ('r_action_A', 24)):
            for index in range(size):
                for value in (float('nan'), float('inf'), -float('inf'), True, '1', None, [], {}, 10**400):
                    with self.subTest(key=key, index=index, value=value):
                        msg = packet()
                        msg[key][index] = value
                        self.assert_unavailable(msg, key)

    def test_invalid_timestamps(self):
        for value in (None, True, False, '1700000000.25', [], {}, float('nan'), float('inf'), -float('inf'), 10**400):
            with self.subTest(value=value):
                msg = packet()
                msg['timestamp'] = value
                self.assert_unavailable(msg, 'timestamp')

    def test_timestamp_is_preserved_without_unit_conversion(self):
        for timestamp in (1700000000.1234567, 1700000000, 0.0):
            with self.subTest(timestamp=timestamp):
                msg = packet()
                msg['timestamp'] = timestamp
                result = core.extract_controller_telemetry(msg)
                self.assertIs(result['telemetry_valid'], True)
                actual = result['windows_wall_time_s']
                self.assertIs(type(actual), type(timestamp))
                self.assertEqual(actual, timestamp)
                if isinstance(timestamp, float):
                    self.assertEqual(struct.pack('!d', actual), struct.pack('!d', timestamp))

    def test_invalid_message_type(self):
        for msg in (None, [], 'not a packet', 1, True):
            with self.subTest(msg=msg):
                self.assert_unavailable(msg)

    def test_no_input_mutation_or_returned_array_aliases(self):
        msg = packet()
        before = copy.deepcopy(msg)
        first = core.extract_controller_telemetry(msg)
        second = core.extract_controller_telemetry(msg)
        self.assertEqual(msg, before)
        for key in DATA_FIELDS:
            if isinstance(first[key], list):
                first[key][0] = -9999.
                self.assertNotEqual(first[key], second[key])
        self.assertEqual(msg, before)
        msg['r_state_A'][18] = -8888.
        msg['r_action_A'][0] = -7777.
        self.assertEqual(second['actual_wrench_A'][0], 18.)
        self.assertEqual(second['desired_tew_pose_A'][0], 200.)

    def test_valid_zeros_are_distinct_from_unavailable(self):
        msg = {'r_state_A': [0.]*25, 'r_action_A': [0.]*24, 'timestamp': 0.}
        result = core.extract_controller_telemetry(msg)
        self.assertIs(result['telemetry_valid'], True)
        self.assertEqual(result['actual_wrench_A'], [0.]*6)
        self.assertEqual(result['controller_task_A'], 0.)
        self.assert_unavailable({})

    def test_invalid_packet_never_reuses_a_previous_result(self):
        valid = core.extract_controller_telemetry(packet())
        self.assert_unavailable({'r_state_A': packet()['r_state_A']}, 'r_action_A')
        self.assertIs(valid['telemetry_valid'], True)
        self.assertEqual(valid['desired_tew_pose_A'][0], 200.)

    def test_legacy_decoder_still_ignores_optional_telemetry(self):
        expected = dict(zip(core.STATE_KEYS_A, map(float, range(18))))
        for missing in (False, True):
            msg = packet()
            if missing:
                del msg['r_action_A']
                del msg['timestamp']
            else:
                msg['r_action_A'] = ['not numeric']
                msg['timestamp'] = 'not numeric'
            self.assertEqual(core.StateDecoder().feed(wire(msg)), [expected])
        self.assertEqual(len(core.STATE_KEYS_A), 18)
        self.assertEqual(core.ACTION_KEYS, ('deltapose_l_x', 'deltapose_l_y', 'deltapose_l_z', 'gripper_closed'))

    def test_legacy_decoder_fragmentation_and_required_validation(self):
        expected = dict(zip(core.STATE_KEYS_A, map(float, range(18))))
        decoder = core.StateDecoder()
        result = []
        for byte in wire(packet()):
            result.extend(decoder.feed(bytes([byte])))
        self.assertEqual(result, [expected])
        self.assertEqual(core.StateDecoder().feed(wire(packet())*2), [expected, expected])
        for key in ('r_state_A', 'r_state_B'):
            msg = packet()
            msg[key][0] = float('nan')
            with self.assertRaises(ValueError):
                core.StateDecoder().feed(wire(msg))


class RawPacketDecoderTests(unittest.TestCase):
    def test_complete_packet_and_unknown_nested_fields(self):
        msg = packet()
        msg['future'] = {'nested': [1, {'enabled': True, 'value': None}], 'id': 2**60 + 1}
        before = copy.deepcopy(msg)
        records = core.StateDecoder().feed_with_raw_packets(wire(msg))
        self.assertEqual(len(records), 1)
        state, raw = records[0]
        self.assertEqual(state, dict(zip(core.STATE_KEYS_A, map(float, range(18)))))
        self.assertEqual(raw, before)
        self.assertEqual(len(raw['r_state_A']), 25)
        self.assertEqual(len(raw['r_state_B']), 25)
        self.assertEqual(len(raw['r_action_A']), 24)
        self.assertEqual(len(raw['r_action_B']), 24)
        self.assertEqual(msg, before)

    def test_raw_packets_bytewise_and_coalesced(self):
        first, second = packet(), packet()
        second['r_state_A'][0] = 99.
        second['r_action_A'][0] = 999.
        second['future'] = {'packet': 2}
        for chunks in ([wire(first) + wire(second)], [bytes([b]) for b in wire(first) + wire(second)]):
            decoder = core.StateDecoder()
            records = []
            for chunk in chunks:
                records.extend(decoder.feed_with_raw_packets(chunk))
            self.assertEqual([raw for _, raw in records], [first, second])
            self.assertEqual([state['curPos_J1_A'] for state, _ in records], [0., 99.])

    def test_shared_partial_buffer_without_duplicate_records(self):
        blob = wire(packet())
        decoder = core.StateDecoder()
        self.assertEqual(decoder.feed(blob[:15]), [])
        self.assertEqual(len(decoder.feed_with_raw_packets(blob[15:])), 1)
        self.assertEqual(decoder.feed(b''), [])
        self.assertEqual(decoder.feed_with_raw_packets(b''), [])
        self.assertEqual(decoder.feed_with_raw_packets(blob[:15]), [])
        self.assertEqual(len(decoder.feed(blob[15:])), 1)

    def test_one_json_decode_per_complete_packet(self):
        for method in ('feed', 'feed_with_raw_packets'):
            with self.subTest(method=method):
                decoder = core.StateDecoder()
                with patch.object(core.json, 'loads', wraps=core.json.loads) as loads:
                    result = getattr(decoder, method)(wire(packet()) * 2)
                self.assertEqual(len(result), 2)
                self.assertEqual(loads.call_count, 2)

    def test_optional_invalid_values_remain_in_raw_packet(self):
        for missing in (False, True):
            msg = packet()
            if missing:
                del msg['r_action_A']
                del msg['timestamp']
            else:
                msg['r_action_A'] = ['invalid', {'future': 'preserve me'}]
                msg['timestamp'] = 'not a timestamp'
            state, raw = core.StateDecoder().feed_with_raw_packets(wire(msg))[0]
            self.assertEqual(len(state), 18)
            self.assertEqual(raw, msg)
            self.assertFalse(core.extract_controller_telemetry(raw)['telemetry_valid'])

    def test_required_state_and_buffer_errors_match_legacy(self):
        bad_shape = packet()
        bad_shape['r_state_B'].pop()
        nonfinite = packet()
        nonfinite['r_state_A'][4] = float('inf')
        for blob in (wire(bad_shape), wire(nonfinite), b'{broken}\n', b'\xff\n'):
            errors = []
            for method in ('feed', 'feed_with_raw_packets'):
                try:
                    getattr(core.StateDecoder(), method)(blob)
                except Exception as exc:
                    errors.append((type(exc), str(exc)))
            self.assertEqual(len(errors), 2)
            self.assertEqual(errors[0], errors[1])
        for method in ('feed', 'feed_with_raw_packets'):
            with self.assertRaisesRegex(ValueError, 'State buffer limit exceeded'):
                getattr(core.StateDecoder(limit=4), method)(b'12345')


if __name__ == '__main__':
    unittest.main(verbosity=2)
