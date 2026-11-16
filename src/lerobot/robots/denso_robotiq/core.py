"""Pure command/Quest logic. No hardware or LeRobot imports."""
import json
import math

ACTION_KEYS = ('deltapose_l_x', 'deltapose_l_y', 'deltapose_l_z', 'gripper_closed')
STATE_KEYS_A = tuple(
    [f'curPos_J{i}_A' for i in range(1, 7)] +
    [f'curVel_J{i}_A' for i in range(1, 7)] +
    [f'curPos_{axis}_A' for axis in ('x','y','z','roll','pitch','yaw')]
)


def finite(x):
    if isinstance(x, bool):
        raise ValueError('Boolean is not a continuous action')
    value = float(x)
    if not math.isfinite(value):
        raise ValueError('Nonfinite value')
    return value


def bit(x):
    value = float(x)
    if value not in (0.0, 1.0):
        raise ValueError('Expected 0/1 flag')
    return int(value)


def counter(value):
    if type(value) is not int or value < 0:
        raise ValueError('Expected nonnegative integer counter/time')
    return value


def build_payload(action, max_offset_mm, now_ns, max_age_s):
    """Only teleoperation pose packets; legacy B is ended, never activated.

    B fields are required by the old dual-arm DLL. They still write B shared
    fields: active_B=0 must be configured independently in INtime.
    """
    captured = counter(action['_captured_ns'])
    if now_ns < captured or now_ns - captured > max_age_s * 1e9:
        raise ValueError('Stale/future action')
    counter(action['_reference_id']); counter(action['_gripper_revision'])
    enabled = bit(action['_teleop_enabled'])
    xyz = [finite(action[k]) for k in ACTION_KEYS[:3]]
    if any(abs(x) > float(m) + 1e-9 for x, m in zip(xyz, max_offset_mm)):
        raise ValueError('Action must be bounded BEFORE recording/sending')
    if not enabled and any(x != 0 for x in xyz):
        raise ValueError('Disabled teleop must have zero relative target')
    bit(action['gripper_closed'])
    return {'task':'teleoperation',
            'sm_A':{'action':[*xyz, 0.0, 0.0, 0.0],
                    'start_A':enabled, 'end_A':1-enabled, 'button_A':[0,0]},
            'sm_B':{'action':[0.0]*6, 'start_B':0, 'end_B':1, 'button_B':[0,0]}}


def extract_controller_telemetry(msg):
    """Extract optional RobotA telemetry from a decoded Windows JSON packet.

    This function is not wired into StateDecoder or the control path. A complete
    valid record returns copied arrays. Otherwise all data fields remain None,
    with telemetry_valid=False and a reason; no missing value becomes zero.
    Numeric JSON values must be finite (booleans and numeric strings are rejected).
    Windows wall-clock seconds are preserved, not converted to device timestamps.
    Controller targets retain their TEW definitions and are not execution ACKs.
    """
    result = dict.fromkeys((
        'actual_wrench_A', 'controller_task_A', 'desired_tew_pose_A',
        'desired_twist_total_A', 'desired_twist_teleop_A', 'desired_wrench_A',
        'windows_wall_time_s',
    ))
    result.update(telemetry_valid=False, telemetry_error=None)
    if not isinstance(msg, dict):
        result['telemetry_error'] = 'Packet must be a JSON object'
        return result

    def number(value, label):
        if type(value) not in (int, float):
            raise ValueError(f'{label} must be a finite JSON number')
        try:
            valid = math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f'{label} must be a finite JSON number')
        return value

    def vector(key, length):
        values = msg[key]
        if not isinstance(values, list) or len(values) != length:
            raise ValueError(f'{key} must contain exactly {length} JSON numbers')
        return [number(value, f'{key}[{i}]') for i, value in enumerate(values)]

    try:
        state = vector('r_state_A', 25)
        action = vector('r_action_A', 24)
        timestamp = number(msg['timestamp'], 'timestamp')
    except KeyError as exc:
        result['telemetry_error'] = f'Missing field: {exc.args[0]}'
        return result
    except ValueError as exc:
        result['telemetry_error'] = str(exc)
        return result

    result.update(
        actual_wrench_A=state[18:24],
        controller_task_A=state[24],
        desired_tew_pose_A=action[0:6],
        desired_twist_total_A=action[6:12],
        desired_twist_teleop_A=action[12:18],
        desired_wrench_A=action[18:24],
        windows_wall_time_s=timestamp,
        telemetry_valid=True,
    )
    return result


class StateDecoder:
    """Bounded newline decoder, preserving TCP partial frames and strict state shapes."""
    def __init__(self, limit=1_048_576):
        self.buffer = b''
        self.limit = limit

    def feed(self, data):
        return self._feed(data, preserve_raw=False)

    def feed_with_raw_packets(self, data):
        """Return (legacy state, full decoded JSON) pairs from the same stream.

        Both entry points consume the shared buffer; feed each received chunk
        to one entry point only. The raw packet is not filtered by model fields.
        """
        return self._feed(data, preserve_raw=True)

    def _feed(self, data, *, preserve_raw):
        self.buffer += data
        if len(self.buffer) > self.limit:
            raise ValueError('State buffer limit exceeded')
        result = []
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if not line.strip():
                continue
            msg = json.loads(line.decode('utf-8'))
            arrays = []
            for key in ('r_state_A', 'r_state_B'):
                values = msg[key]
                if not isinstance(values, list) or len(values) != 25:
                    raise ValueError(f'{key} must contain exactly 25 scalars')
                arrays.append([finite(x) for x in values])
            state = dict(zip(STATE_KEYS_A, arrays[0][:18]))
            result.append((state, msg) if preserve_raw else state)
        return result


class QuestXYZMapper:
    """Left X anchors/enables, Y releases, left index trigger toggles gripper.

    Rotations, both force buttons and all right-hand controls are omitted.
    No rotation-quaternion math is used, but a valid current quaternion is
    required to reject the old Quest adapter's zero-filled missing-pose branch.
    This cannot detect stale poses cached by the underlying Oculus reader.
    """
    def __init__(self, *, gain_xyz=(1,1,1), max_offset_mm=(100,100,100),
                 deadzone_mm=1.0, debounce_s=.1, initial_gripper_closed=False):
        self.gains = tuple(finite(x) for x in gain_xyz)
        self.limits = tuple(finite(x) for x in max_offset_mm)
        if len(self.gains)!=3 or len(self.limits)!=3 or min(*self.gains,*self.limits)<=0:
            raise ValueError('Need 3 positive gains and bounds')
        self.deadzone = finite(deadzone_mm)
        self.debounce_ns = int(finite(debounce_s)*1e9)
        if self.deadzone<0 or self.debounce_ns<0:
            raise ValueError('Negative deadzone/debounce')
        self.closed = bit(initial_gripper_closed)
        self.anchor = None
        self.reference_id = 0
        self.gripper_revision = 0
        self.prev_x = None
        self.prev_trigger = None
        self.last_toggle_ns = None
        self.last_ns = None

    def map(self, raw, now_ns):
        counter(now_ns)
        if self.last_ns is not None and now_ns <= self.last_ns:
            raise ValueError('Non-increasing monotonic time')
        x, y, trigger = (bit(raw[k]) for k in ('l_X','l_Y','l_trigger_down_press'))
        pos = [finite(raw[k]) for k in ('l_x','l_y','l_z')]
        q = [finite(raw[k]) for k in ('l_qx','l_qy','l_qz','l_qw')]
        valid = .5 <= sum(v*v for v in q) <= 1.5
        if not valid:
            self.anchor = None
            self.prev_x = x
            raise ValueError('Invalid/missing Quest pose; release X and re-anchor after recovery')
        # Robot frame from existing Denso force processor; Quest metres -> mm.
        position = [-pos[0]*1000, pos[2]*1000, pos[1]*1000]
        if y:
            self.anchor = None
        elif x and self.prev_x == 0:
            self.anchor = position[:]
            self.reference_id += 1
        target = [0.0]*3
        if self.anchor is not None:
            target = [(p-a)*g for p,a,g in zip(position,self.anchor,self.gains)]
            target = [0.0 if abs(v)<self.deadzone else max(-m,min(m,v))
                      for v,m in zip(target,self.limits)]
        if trigger and self.prev_trigger == 0 and (
            self.last_toggle_ns is None or now_ns-self.last_toggle_ns >= self.debounce_ns
        ):
            self.closed = 1-self.closed
            self.gripper_revision += 1
            self.last_toggle_ns = now_ns
        self.prev_x, self.prev_trigger, self.last_ns = x, trigger, now_ns
        return dict(zip(ACTION_KEYS, [*target, float(self.closed)]),
                    _teleop_enabled=int(self.anchor is not None),
                    _reference_id=self.reference_id,
                    _gripper_revision=self.gripper_revision,
                    _captured_ns=now_ns)
