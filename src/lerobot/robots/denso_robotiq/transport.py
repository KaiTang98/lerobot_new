import json
import socket
import threading
import time
from copy import deepcopy
from .core import StateDecoder, extract_controller_telemetry


class DensoTransport:
    """Compatible with v6 JSON lines; checks local receive freshness, not INtime source age."""
    def __init__(self, config):
        self.config = config
        self.sock = None
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.thread = None
        self.latest = None  # (state, raw_packet, received_ns, sequence); replace as a whole
        self.error = None
        self.sequence = 0

    def connect(self):
        self.sock = socket.create_connection((self.config.server_ip,self.config.server_port),
                                             self.config.connect_timeout_s)
        self.sock.settimeout(self.config.io_timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.thread = threading.Thread(target=self._read,daemon=True,name='denso-state')
        self.thread.start()
        if not self.ready.wait(self.config.connect_timeout_s):
            self.close()
            raise TimeoutError('No complete valid Windows state packet')
        self.snapshot()

    def _read(self):
        decoder = StateDecoder()
        try:
            while not self.stop.is_set():
                try:
                    data = self.sock.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    raise ConnectionError('Windows disconnected')
                for state, raw_packet in decoder.feed_with_raw_packets(data):
                    with self.lock:
                        self.sequence += 1
                        self.latest = (state, raw_packet, time.monotonic_ns(), self.sequence)
                    self.ready.set()
        except Exception as exc:
            if not self.stop.is_set():
                with self.lock:
                    self.error = exc
            self.ready.set()

    def snapshot(self):
        state, _, received_ns, seq, age = self._snapshot_record()
        return dict(state), received_ns, seq, age

    def snapshot_with_telemetry(self):
        """Copy one complete receive record; this is not a packet history or ACK."""
        state, raw_packet, received_ns, seq, age = self._snapshot_record()
        # The receiver replaces records without mutating their contents. Copy
        # outside the receive lock and never expose the internal nested objects.
        raw_packet = deepcopy(raw_packet)
        return {
            'state': dict(state),
            'raw_packet': raw_packet,
            'telemetry': extract_controller_telemetry(raw_packet),
            'received_ns': received_ns,
            'sequence': seq,
            'age_s': age,
        }

    def _snapshot_record(self):
        with self.lock:
            if self.error:
                raise RuntimeError('Denso state transport failed') from self.error
            if self.latest is None:
                raise RuntimeError('Denso state unavailable')
            state, raw_packet, received_ns, seq = self.latest
        age = (time.monotonic_ns()-received_ns)/1e9
        if age>self.config.max_state_age_s:
            raise TimeoutError('Windows state receive cache expired')
        return state, raw_packet, received_ns, seq, age

    def send(self, packet):
        encoded = (json.dumps(packet,allow_nan=False,separators=(',',':'))+'\n').encode()
        with self.send_lock:
            if self.sock is None or self.stop.is_set():
                raise ConnectionError('Denso is disconnected')
            try:
                self.sock.sendall(encoded)
            except Exception as exc:
                # A timeout may follow partial transmission: do not resume the JSON
                # stream or report success. Existing server has no application ACK.
                with self.lock:
                    self.error = exc
                self.stop.set()
                try: self.sock.shutdown(socket.SHUT_RDWR)
                except OSError: pass
                raise ConnectionError('Send failed; controller adoption unknown') from exc

    def close(self):
        self.stop.set()
        if self.sock:
            try: self.sock.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            self.sock.close()
        if self.thread:
            self.thread.join(timeout=self.config.io_timeout_s+1)
        self.sock = None
