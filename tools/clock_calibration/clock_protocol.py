"""Small, bounded protocol and exclusive output helpers for clock probes."""
from dataclasses import asdict
import ipaddress
import json
from pathlib import Path
import struct
import time

from clock_model import Exchange, integer, session

PROTOCOL = 'clock_probe.v1'
HEADER = struct.Struct('!4sB3x16sQQQQ')
SIZE = 256
MAX_CONTROL_BYTES = 4096
MAX_JSON_LINE_BYTES = 65536
FORBIDDEN_PORTS = {123, 12343, 12344, 12345}


def _no_constant(value):
    raise ValueError('Nonfinite JSON number: ' + value)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('Duplicate JSON key: ' + key)
        obj[key] = value
    return obj


def decode_json(raw):
    return json.loads(raw, parse_constant=_no_constant, object_pairs_hook=_unique_object)


def encode_json(obj):
    return json.dumps(obj, allow_nan=False, separators=(',', ':'), sort_keys=True).encode('utf-8')


def write_json(path, obj):
    data = encode_json(obj) + b'\n'
    with Path(path).open('xb') as stream:
        stream.write(data)


def write_jsonl(path, rows):
    with Path(path).open('xb') as stream:
        for row in rows:
            stream.write(encode_json(row) + b'\n')


def read_jsonl(path):
    with Path(path).open('rb') as stream:
        while True:
            raw = stream.readline(MAX_JSON_LINE_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_JSON_LINE_BYTES or not raw.endswith(b'\n'):
                raise ValueError('Oversized or incomplete JSONL record')
            yield decode_json(raw)


def new_output(path):
    target = Path(path)
    target.mkdir(parents=True, exist_ok=False)
    return target


def address(value):
    ip = ipaddress.IPv4Address(value)
    if ip.is_unspecified or ip.is_multicast or str(ip) == '255.255.255.255':
        raise ValueError('Use an explicit unicast interface address')
    return str(ip)


def port(value, *, ephemeral=False):
    if type(value) is not int or value in FORBIDDEN_PORTS:
        raise ValueError('Invalid/reserved clock-probe port')
    if not (1024 <= value <= 65535 or ephemeral and value == 0):
        raise ValueError('Clock-probe port must be 1024..65535')
    return value


def pack(kind, session_id, seq=0, t1=0, t2=0, t3=0):
    if kind not in (0, 1, 2) or type(kind) is not int or not session(session_id):
        raise ValueError('Invalid packet kind/session')
    if any(not integer(v) for v in (seq, t1, t2, t3)):
        raise ValueError('Invalid packet integer')
    if kind == 0 and any((seq, t1, t2, t3)) or kind == 1 and (t2 or t3):
        raise ValueError('Unexpected fields for packet kind')
    if kind == 2 and t3 < t2:
        raise ValueError('Responder clock rollback')
    raw = HEADER.pack(b'CC01', kind, bytes.fromhex(session_id), seq, t1, t2, t3)
    return raw + bytes(SIZE - len(raw))


def unpack(raw, expected_session):
    if len(raw) != SIZE:
        raise ValueError('Incorrect datagram length')
    magic, kind, token, seq, t1, t2, t3 = HEADER.unpack(raw[:HEADER.size])
    sid = token.hex()
    if magic != b'CC01' or sid != expected_session or any(raw[HEADER.size:]):
        raise ValueError('Unexpected packet magic/session/padding')
    # Reuse all semantic/range checks, including unsigned values >= 2**63.
    pack(kind, sid, seq, t1, t2, t3)
    return kind, seq, t1, t2, t3


def send_control(sock, obj):
    raw = encode_json(obj)
    if not 0 < len(raw) <= MAX_CONTROL_BYTES:
        raise ValueError('Oversized control message')
    sock.sendall(struct.pack('!I', len(raw)) + raw)


def receive_control(sock, timeout=5.0, now=time.monotonic):
    deadline = now() + timeout
    def exact(size):
        data = bytearray()
        while len(data) < size:
            remaining = deadline - now()
            if remaining <= 0:
                raise TimeoutError('Control message deadline exceeded')
            sock.settimeout(remaining)
            part = sock.recv(size - len(data))
            if not part:
                raise EOFError('Clock control peer disconnected')
            data.extend(part)
        return bytes(data)
    length, = struct.unpack('!I', exact(4))
    if not 0 < length <= MAX_CONTROL_BYTES:
        raise ValueError('Invalid control message length')
    obj = decode_json(exact(length))
    if not isinstance(obj, dict):
        raise ValueError('Control message must be an object')
    return obj


def check_hello(obj, role):
    if obj.get('protocol') != PROTOCOL or obj.get('role') != role:
        raise ValueError('Clock protocol/role mismatch')
    if not session(obj.get('instance_id')) or not isinstance(obj.get('clock'), dict):
        raise ValueError('Missing peer identity/clock description')
    expected = 'windows_qpc' if role == 'windows' else 'ubuntu_monotonic'
    if obj['clock'].get('domain') != expected:
        raise ValueError('Wrong peer clock domain')
    port(obj.get('udp_port'))
    if role == 'ubuntu' and not session(obj.get('session_id')):
        raise ValueError('Missing exchange session')


class Replies:
    """Bounded one-window sample store. Duplicates cannot improve a fit."""
    def __init__(self, session_id, capacity=300):
        if not session(session_id):
            raise ValueError('Invalid session')
        if type(capacity) is not int or not 300 <= capacity <= 2000:
            raise ValueError('Invalid bounded probe capacity')
        self.capacity = capacity
        self.session_id = session_id
        self.pending = {}
        self.samples = []
        self.accepted = set()
        self.expired_pending = 0
        self.counts = dict(invalid=0, duplicate=0, unknown=0)

    def prune(self, before_ns):
        """Keep a bounded recent window; expired replies cannot enter a fit."""
        if not integer(before_ns):
            raise ValueError('Invalid probe retention cutoff')
        self.samples[:] = [s for s in self.samples if s.t1_ns >= before_ns]
        self.accepted.intersection_update(s.seq for s in self.samples)
        expired = [seq for seq, stamp in self.pending.items() if stamp < before_ns]
        for seq in expired:
            del self.pending[seq]
        self.expired_pending += len(expired)

    def sent(self, seq, stamp):
        if not integer(seq) or not integer(stamp) or seq in self.pending or seq in self.accepted:
            raise ValueError('Invalid/duplicate sent sequence')
        if len(self.pending) + len(self.samples) >= self.capacity:
            raise ValueError('Probe window capacity exceeded')
        self.pending[seq] = stamp

    def receive(self, raw, received_ns, available_ns):
        try:
            kind, seq, t1, t2, t3 = unpack(raw, self.session_id)
            if kind != 2:
                raise ValueError('Expected a reply')
            if seq in self.accepted:
                self.counts['duplicate'] += 1
                return
            if self.pending.get(seq) != t1:
                self.counts['unknown'] += 1
                return
            available = available_ns() if callable(available_ns) else available_ns
            sample = Exchange(self.session_id, seq, t1, t2, t3, received_ns, available)
        except (ValueError, TypeError):
            self.counts['invalid'] += 1
            return
        self.samples.append(sample)
        self.accepted.add(seq)
        del self.pending[seq]
        return sample

    def records(self):
        return [asdict(s) for s in self.samples]
