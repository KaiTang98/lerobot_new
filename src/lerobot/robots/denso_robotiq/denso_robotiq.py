"""RobotA xyz + one Robotiq, compatible with the inspected LeRobot Robot API.

Uses the DensoDeltaPoseForce wire/state layout; deliberately does not inherit
its force/inference send_action, swallowed send errors or permissive state parser.
"""
import json
import logging
import time
from copy import deepcopy
from pathlib import Path
from lerobot.robots.robot import Robot
from lerobot.cameras.utils import make_cameras_from_configs
from .config_denso_robotiq import DensoRobotiqConfig
from .core import ACTION_KEYS, STATE_KEYS_A, build_payload, bit
from .transport import DensoTransport
from .gripper import GripperWorker


class DensoRobotiq(Robot):
    config_class = DensoRobotiqConfig
    name = 'denso_robotiq'

    def __init__(self, config, *, transport_factory=None, gripper_factory=None):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._transport_factory = transport_factory or (lambda: DensoTransport(config))
        self._gripper_factory = gripper_factory or (lambda: GripperWorker(config))
        self._transport = None
        self._gripper = None
        self._connected = False
        self._cleanup_failed = False
        self._diag = None
        self._sequence = 0
        self._last_gripper_revision = 0
        self._last_gripper_goal = int(config.initial_gripper_closed)
        self._last_captured_ns = None
        self._last_reference_id = 0
        self._reset_record_telemetry()

    @property
    def action_features(self):
        return dict.fromkeys(ACTION_KEYS, float)

    @property
    def observation_features(self):
        return {**dict.fromkeys(STATE_KEYS_A,float),
                'state_receive_age_s':float, 'gripper_position_raw':float,
                'gripper_position_fraction':float, 'gripper_request_echo_raw':float,
                'gripper_object_status':float, 'gripper_feedback_age_s':float,
                **{k:(v.height,v.width,3) for k,v in self.config.cameras.items()}}

    @property
    def is_connected(self):
        return self._connected and all(c.is_connected for c in self.cameras.values())

    @property
    def is_calibrated(self):
        # Pose offset and raw gripper counts do not require auto-calibration.
        return True

    def calibrate(self):
        raise RuntimeError('No automatic motion calibration in the combined class')

    def configure(self):
        return None

    def connect(self, calibrate=True):
        if self._connected:
            raise RuntimeError('Already connected')
        if self._cleanup_failed:
            raise RuntimeError('Previous cleanup failed; resolve old I/O thread before reconnecting')
        if not self.config.hardware_enabled:
            raise RuntimeError('Review candidate: explicit hardware_enabled is required for device I/O')
        if self.config.gripper_speed is None or self.config.gripper_force is None:
            raise ValueError('Explicit reviewed gripper_speed and gripper_force are required')
        self._reset_record_telemetry()
        try:
            if self.config.diagnostics_path:
                # Never overwrite an earlier session. Caller chooses a new path.
                self._diag = Path(self.config.diagnostics_path).open('x',encoding='utf-8')
            # Finish camera startup before polling threads: RealSense start can hold the GIL.
            for cam in self.cameras.values():
                cam.connect()
            self._transport = self._transport_factory()
            self._transport.connect()
            self._gripper = self._gripper_factory()
            self._gripper.connect()  # reads status; no resetActivate/calibrate/open/close
            self._last_captured_ns = None
            self._last_gripper_revision = 0
            self._last_gripper_goal = int(self.config.initial_gripper_closed)
            self._last_reference_id = 0
            self._connected = True
        except Exception:
            self._cleanup()
            raise

    def _event(self, event):
        if self._diag:
            self._diag.write(json.dumps(event,allow_nan=False,separators=(',',':'))+'\n')
            self._diag.flush()

    def get_observation(self):
        # Invalidate the previous pair even if this read fails partway through.
        self._last_observation_record = None
        self._last_action_record = None
        if not self.is_connected:
            raise RuntimeError('Robot is not connected')
        self._observation_sequence += 1
        observation_start_ns = time.monotonic_ns()
        snapshot = self._transport.snapshot_with_telemetry()
        state = snapshot['state']
        received_ns, seq, age = snapshot['received_ns'], snapshot['sequence'], snapshot['age_s']
        grip, start_ns, done_ns, grip_age, written = self._gripper.snapshot()
        obs = {**state, 'state_receive_age_s':age,
               'gripper_position_raw':float(grip['position_raw']),
               'gripper_position_fraction':grip['position_raw']/255.0,
               'gripper_request_echo_raw':float(grip['request_echo_raw']),
               'gripper_object_status':float(grip['object_status']),
               'gripper_feedback_age_s':grip_age}
        camera_read_intervals = {}
        camera_metadata, camera_streams = {}, {}
        for key,cam in self.cameras.items():
            t0 = time.monotonic_ns()
            paired_read = getattr(cam, 'async_read_with_metadata', None)
            if callable(paired_read):
                obs[key], metadata = paired_read()
            else:
                obs[key], metadata = cam.async_read(), None
            camera_read_intervals[key] = [t0,time.monotonic_ns()]
            if obs[key] is None:
                raise RuntimeError(f'Camera {key} returned no image')
            if metadata is not None:
                metadata = deepcopy(metadata)
                stream_info = metadata.pop('stream_info', None)
                session, number = metadata.get('stream_session_id'), metadata.get('frame_number')
                previous = self._last_camera_frames.get(key)
                identity = (session, number) if session is not None and number is not None else None
                metadata['repeated_frame'] = (
                    identity == previous
                    if identity is not None and previous is not None and previous[0] == session else None
                )
                self._last_camera_frames[key] = identity
                if stream_info is not None:
                    camera_streams[key] = stream_info
            camera_metadata[key] = metadata
        observation_end_ns = time.monotonic_ns()
        self._event({'event':'observation','local_ns':observation_end_ns,
                     'state_receive_ns':received_ns,'state_sequence':seq,
                     'gripper_read_start_ns':start_ns,'gripper_read_end_ns':done_ns,
                     'gripper_written_revision':written,'camera_read_intervals':camera_read_intervals,
                     'note':'Receive/read timestamps, NOT source acquisition timestamps'})
        self._last_observation_record = {
            'observation_id': self._observation_sequence,
            'read_start_ns': observation_start_ns,
            'read_end_ns': observation_end_ns,
            'transport': snapshot,
            'gripper': {
                'state': deepcopy(grip),
                'read_start_ns': start_ns,
                'read_end_ns': done_ns,
                'age_s': grip_age,
                'written_revision': written,
            },
            'camera_read_intervals': camera_read_intervals,
            'cameras': camera_metadata,
            'camera_streams': camera_streams,
        }
        return obs

    def send_action(self, action, is_infer=False):
        # A rejected attempt must not expose an earlier action as this attempt.
        self._last_action_record = None
        if not self.is_connected:
            raise RuntimeError('Robot is not connected')
        if is_infer:
            raise ValueError('Velocity/policy inference is not enabled in this pose-teleop class')
        now = time.monotonic_ns()
        packet = build_payload(action,self.config.max_offset_mm,now,self.config.max_action_age_s)
        if self._last_captured_ns is not None and action['_captured_ns'] <= self._last_captured_ns:
            raise ValueError('Replayed action timestamp')
        revision, goal = action['_gripper_revision'], bit(action['gripper_closed'])
        if revision < self._last_gripper_revision:
            raise ValueError('Gripper revision moved backwards')
        if revision == self._last_gripper_revision and goal != self._last_gripper_goal:
            raise ValueError('Gripper target changed without a trigger revision')
        if action['_reference_id'] < self._last_reference_id:
            raise ValueError('Reference counter moved backwards')
        self._transport.snapshot()  # fail before sending if state stale/unavailable
        self._gripper.snapshot()
        self._sequence += 1
        event = {'event':'action','sequence':self._sequence,'send_start_ns':now,
                 'action':dict(action), 'tcp_sent':False,'gripper_enqueued':False,
                 'controller_adoption_known':False}
        try:
            self._transport.send(packet)
            event['tcp_sent'] = True
            self._gripper.submit(revision,goal)
            event['gripper_enqueued'] = revision > self._last_gripper_revision
            self._last_captured_ns = action['_captured_ns']
            self._last_gripper_revision, self._last_gripper_goal = revision,goal
            self._last_reference_id = action['_reference_id']
        except Exception as exc:
            event['error'] = str(exc)
            raise
        finally:
            event['send_end_ns'] = time.monotonic_ns()
            self._last_action_record = deepcopy({
                **event,
                'packet': packet,
                'observation_id': (self._last_observation_record['observation_id']
                                   if self._last_observation_record is not None else None),
            })
            self._event(event)
        # Exactly the normalized values used to create the packet; return no force labels.
        return {k:float(action[k]) for k in ACTION_KEYS}

    def _reset_record_telemetry(self):
        self._observation_sequence = 0
        self._last_camera_frames = {}
        self._last_observation_record = None
        self._last_action_record = None

    def get_record_telemetry(self):
        """Copy the latest control-loop records without reading any device.

        Call on the same thread as get_observation/send_action. A new observation
        clears the previous action; None means no completed observation or no
        action reached the send attempt. A failed send can have an action record:
        inspect tcp_sent/gripper_enqueued/error, never treat it as an RT ACK.
        Times are Ubuntu monotonic nanoseconds (ages in seconds); the raw packet
        retains its original Windows wall-clock timestamp. Camera intervals are
        API read times, not exposure times. Paired camera metadata retains its
        original device clock domain; host frame age starts at SDK read return.
        The writer saves camera stream descriptions once per recording session.
        Only the latest pair is retained, and cleanup clears it.
        """
        return deepcopy({
            'schema_version': 1,
            'observation': self._last_observation_record,
            'action': self._last_action_record,
        })

    def disconnect(self):
        if self._connected and self._transport:
            # Best-effort release, not an emergency stop or guarantee of no impedance motion.
            try:
                self._transport.send({'task':'teleoperation',
                    'sm_A':{'action':[0.0]*6,'start_A':0,'end_A':1,'button_A':[0,0]},
                    'sm_B':{'action':[0.0]*6,'start_B':0,'end_B':1,'button_B':[0,0]}})
            except Exception:
                logging.exception('Could not deliver teleop release; use the site stopping procedure')
        self._cleanup()

    def _cleanup(self):
        self._connected = False
        self._reset_record_telemetry()
        failures = []
        for obj in [*self.cameras.values(),self._gripper,self._transport]:
            if obj is None: continue
            try:
                if hasattr(obj,'disconnect'):
                    if obj.is_connected: obj.disconnect()
                else: obj.close()
            except Exception as exc:
                failures.append(exc)
        if self._diag:
            self._diag.close()
            self._diag = None
        if failures:
            self._cleanup_failed = True
            raise RuntimeError('Device cleanup failed; do not start another session yet') from failures[0]
