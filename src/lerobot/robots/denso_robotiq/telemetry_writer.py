"""Frame-linked sidecar, independent of robot I/O and the main dataset schema.

Startup errors are raised before devices connect. Runtime metadata errors latch
failure and disable further records; finish() reports them after normal device
cleanup, without replacing an existing control exception. A valid completion.json
AND its matching log checksum are required to consider this recording complete.
No fsync/power-loss guarantee, worker thread, or packet-history queue is provided.
"""
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import logging
import operator
import os
from pathlib import Path
import time
import uuid


class TelemetryRecordingError(RuntimeError):
    """The dataset may exist, but its additional telemetry is incomplete."""


def _json_default(value):
    # Dataset labels can be NumPy/Torch arrays. Do not stringify unknown values
    # or silently replace non-finite numbers; original packet ints stay ints.
    if type(value).__module__.split('.')[0] in ('numpy', 'torch') and hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(f'Unsupported telemetry value: {type(value).__name__}')


def _index(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not an episode/frame index')
    result = operator.index(value)
    if result < 0:
        raise ValueError('Negative episode/frame index')
    return result


def _record_only(method):
    """Confine failure suppression to metadata operations, never control calls."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if not self.enabled:
            return
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            self.fail(exc)
    return guarded


class TelemetryWriter:
    def __init__(self, dataset_root, repo_id, fps):
        self.run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ_') + uuid.uuid4().hex[:8]
        self.path = Path(dataset_root) / 'telemetry' / self.run_id / 'telemetry.jsonl'
        self.failure = None
        self.closed = False
        self._attempt = None
        self._checked_size = None
        self._camera_sessions = {}
        self._frames = self._saved_episodes = self._bytes = 0
        self._hash = hashlib.sha256()
        self.path.parent.mkdir(parents=True, exist_ok=False)
        self._file = self.path.open('xb', buffering=65536)
        try:
            self._emit('run_start', dataset_root=str(Path(dataset_root).resolve()),
                       repo_id=repo_id, fps=fps, source_record_schema=1,
                       time_contract={
                           'version': 1,
                           'clock': 'Ubuntu time.monotonic_ns',
                           'observation_time_ns': 'telemetry.observation.read_end_ns: raw observation '
                                                  'assembly complete, before preprocessing/inference',
                           'episode_origin_ns': 'First recorded observation in this attempt; '
                                                'stored once in episode_time_origin',
                           'observation_time_s': '(observation_time_ns - episode_origin_ns) / 1e9',
                           'dataset_timestamp_s': 'Nominal dataset/video time, normally frame_index / fps',
                           'recorded_ns': 'Log serialization time, not observation time',
                           'send_start_ns/send_end_ns': 'send_action processing interval, including '
                                                       'validation, TCP send and gripper enqueue; '
                                                       'not wire transmission or controller execution',
                           'action._captured_ns': 'Quest mapping time, not device sampling time',
                       },
                       time_note='Local ns: Ubuntu monotonic. Raw Windows timestamp: wall seconds. '
                                 'Read/send API times are not device sampling times or execution ACKs.')
            self._file.flush()  # Detect initial write failures before device connection.
        except BaseException:
            try:
                self._file.close()
            except Exception:
                pass
            raise

    @property
    def enabled(self):
        return self.failure is None and not self.closed

    def fail(self, exc):
        if self.failure is None:
            self.failure = f'{type(exc).__name__}: {exc}'
            try:
                logging.error('TELEMETRY INCOMPLETE: %s | %s | Control flow unchanged; '
                              'end operation normally and inspect this run.', self.failure, self.path)
            except Exception:
                pass  # A broken log destination must not interrupt robot control.

    def _emit(self, event, **fields):
        record = dict(schema_version=1, event=event, run_id=self.run_id,
                      recorded_ns=time.monotonic_ns(), **fields)
        data = (json.dumps(record, ensure_ascii=False, allow_nan=False,
                           separators=(',', ':'), default=_json_default)+'\n').encode('utf-8')
        if self._file.write(data) != len(data):
            raise OSError('Short telemetry write')
        self._hash.update(data)
        self._bytes += len(data)

    def _attempt_fields(self):
        if self._attempt is None:
            raise ValueError('No active recording attempt')
        return dict(episode_attempt_id=self._attempt['id'], episode_index=self._attempt['index'])

    @_record_only
    def phase(self, name, status):
        if status not in ('start', 'end'):
            raise ValueError('Invalid phase status')
        self._emit('phase_'+status, phase=name)

    @_record_only
    def begin_episode(self, episode_index):
        if self._attempt is not None:
            raise ValueError('Previous recording attempt was not saved/discarded')
        self._attempt = dict(id=uuid.uuid4().hex, index=_index(episode_index),
                             frames=0, last_observation_id=None,
                             origin_ns=None, last_observation_time_ns=None)
        self._checked_size = None
        self._emit('episode_start', **self._attempt_fields())

    @_record_only
    def frame_added(self, episode_buffer, telemetry, dataset_action, sent_action):
        """Called only after add_frame succeeds; reads metadata, never images."""
        fields = self._attempt_fields()
        size = _index(episode_buffer['size'])
        frame_index = _index(episode_buffer['frame_index'][-1])
        if (_index(episode_buffer['episode_index']) != fields['episode_index']
                or size != self._attempt['frames']+1 or frame_index != size-1):
            raise ValueError('Dataset/telemetry frame association mismatch')
        observation, action = telemetry['observation'], telemetry['action']
        if telemetry['schema_version'] != 1 or observation is None or action is None:
            raise ValueError('No complete per-cycle observation/action record')
        observation_id = _index(observation['observation_id'])
        if action['observation_id'] != observation_id:
            raise ValueError('Action belongs to a different observation')
        previous = self._attempt['last_observation_id']
        if previous is not None and observation_id <= previous:
            raise ValueError('Observation record reused across dataset frames')
        observation_time_ns = _index(observation['read_end_ns'])
        previous_time_ns = self._attempt['last_observation_time_ns']
        if previous_time_ns is not None and observation_time_ns < previous_time_ns:
            raise ValueError('Observation time moved backwards within an episode attempt')
        origin_ns = self._attempt['origin_ns']
        if origin_ns is None:
            origin_ns = observation_time_ns
            self._emit('episode_time_origin', **fields, episode_origin_ns=origin_ns,
                       observation_id=observation_id)
        # Deduplicate only at disk write, so warmup cannot consume the descriptor.
        for camera, info in observation.get('camera_streams', {}).items():
            session = info.get('stream_session_id') if info is not None else None
            if session is not None and self._camera_sessions.get(camera) != session:
                self._emit('camera_stream', camera=camera, stream_info=info)
                self._camera_sessions[camera] = session
        if 'camera_streams' in observation:
            telemetry = {**telemetry, 'observation': {
                k: v for k, v in observation.items() if k != 'camera_streams'
            }}
        self._emit('frame', **fields, frame_index=frame_index,
                   dataset_timestamp_s=episode_buffer['timestamp'][-1],
                   observation_time_ns=observation_time_ns,
                   observation_time_s=(observation_time_ns-origin_ns)/1e9,
                   telemetry=telemetry, dataset_action=dataset_action, sent_action=sent_action)
        self._attempt['frames'] = size
        self._attempt['last_observation_id'] = observation_id
        self._attempt['origin_ns'] = origin_ns
        self._attempt['last_observation_time_ns'] = observation_time_ns
        self._frames += 1

    @_record_only
    def check_episode_buffer(self, episode_buffer):
        fields = self._attempt_fields()
        if (_index(episode_buffer['episode_index']) != fields['episode_index']
                or _index(episode_buffer['size']) != self._attempt['frames']):
            raise ValueError('Episode frame count does not match telemetry')
        self._checked_size = self._attempt['frames']

    @_record_only
    def episode_saved(self):
        """Call after dataset.save_episode returns, not after add_frame."""
        fields = self._attempt_fields()
        if self._checked_size is None or self._checked_size != self._attempt['frames']:
            raise ValueError('Episode was not checked before save')
        self._emit('episode_saved', **fields, frame_count=self._checked_size)
        self._file.flush()
        self._saved_episodes += 1
        self._attempt = None
        self._checked_size = None

    @_record_only
    def discard_episode(self, reason="rerecord"):
        fields = self._attempt_fields()
        self._emit('episode_discarded', **fields, frame_count=self._attempt['frames'], reason=reason)
        self._file.flush()
        self._attempt = None
        self._checked_size = None

    def _write_completion(self):
        # Commit the completion marker only AFTER the data log closes normally.
        marker = self.path.with_name('completion.json')
        temporary = self.path.with_name('completion.json.tmp')
        if marker.exists():
            raise FileExistsError(marker)
        data = dict(schema_version=1, run_id=self.run_id, telemetry_complete=True,
                    log_file=self.path.name, log_bytes=self._bytes, log_sha256=self._hash.hexdigest(),
                    frame_records=self._frames, saved_episodes=self._saved_episodes)
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temporary, marker)  # Private, newly-created session directory.

    def finish(self, error=None):
        """Close only our file; preserve a pre-existing caller exception."""
        if not self.closed:
            if self.enabled:
                try:
                    if error is not None:
                        fields = self._attempt_fields() if self._attempt is not None else {}
                        self._emit('run_aborted', error=f'{type(error).__name__}: {error}', **fields)
                    elif self._attempt is not None:
                        raise ValueError('Recording ended with an unresolved episode attempt')
                    else:
                        self._emit('run_end', status='complete', frame_records=self._frames,
                                   saved_episodes=self._saved_episodes)
                except Exception as exc:
                    self.fail(exc)
            try:
                self._file.close()
            except Exception as exc:
                self.fail(exc)
            self.closed = True
            if error is None and self.failure is None:
                try:
                    self._write_completion()
                except Exception as exc:
                    self.fail(exc)
        if error is None and self.failure is not None:
            raise TelemetryRecordingError(f'Additional telemetry incomplete: {self.path} | {self.failure}')
