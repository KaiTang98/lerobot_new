"""Offline RGB/metadata tests with a fake SDK; no device discovery or USB access."""
from contextlib import redirect_stdout
from enum import Enum
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
from threading import Event, Thread
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]/'src/lerobot/cameras/realsense/camera_realsense.py'


def forbidden(*args, **kwargs):
    raise AssertionError('Real SDK/device/socket access is forbidden')


class ColorMode(Enum):
    RGB = 'rgb'
    BGR = 'bgr'


class DeviceNotConnectedError(RuntimeError):
    pass


def load_camera():
    name = '_offline_camera_metadata'
    deps = {}
    for pkg in (name, name+'.cameras', name+'.cameras.realsense'):
        mod = ModuleType(pkg)
        mod.__path__ = []
        deps[pkg] = mod
    base = ModuleType(name+'.cameras.camera')
    class Camera:
        def __init__(self, config):
            self.width, self.height = config.width, config.height
    base.Camera = Camera
    deps[base.__name__] = base
    configs = ModuleType(name+'.cameras.configs')
    configs.ColorMode = ColorMode
    deps[configs.__name__] = configs
    utils = ModuleType(name+'.cameras.utils')
    utils.get_cv2_rotation = lambda rotation: rotation
    deps[utils.__name__] = utils
    conf = ModuleType(name+'.cameras.realsense.configuration_realsense')
    conf.RealSenseCameraConfig = object
    deps[conf.__name__] = conf
    errors = ModuleType('lerobot.utils.errors')
    errors.DeviceAlreadyConnectedError = type('DeviceAlreadyConnectedError', (RuntimeError,), {})
    errors.DeviceNotConnectedError = DeviceNotConnectedError
    deps[errors.__name__] = errors
    sdk = ModuleType('pyrealsense2')
    sdk.pipeline = sdk.pipeline_profile = sdk.config = sdk.context = sdk.align = forbidden
    sdk.stream = SimpleNamespace(color='color')
    sdk.frame_metadata_value = SimpleNamespace(sensor_timestamp=1, actual_exposure=2)
    sdk.camera_info = SimpleNamespace(name='name')
    deps[sdk.__name__] = sdk
    spec = importlib.util.spec_from_file_location(name+'.cameras.realsense.camera_realsense', SOURCE)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(mod)
    return mod


camera_module = load_camera()


class Frame:
    def __init__(self, number, timestamp=None, optional=None):
        self.number = number
        self.timestamp = number*33.3 if timestamp is None else timestamp
        self.image = np.full((3, 4, 3), number % 256, dtype=np.uint8)
        self.optional = optional or {}
        self.metadata_calls = []

    def get_frame_number(self): return self.number
    def get_timestamp(self): return self.timestamp
    def get_frame_timestamp_domain(self): return 'timestamp_domain.hardware_clock'
    def get_data(self): return self.image
    def supports_frame_metadata(self, option): return option in self.optional
    def get_frame_metadata(self, option):
        self.metadata_calls.append(option)
        return self.optional[option]


class Frames:
    def __init__(self, color, depth=None): self.color, self.depth = color, depth
    def get_color_frame(self): return self.color
    def get_depth_frame(self): return self.depth


class Pipeline:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.calls = []
        self.on_return = None
        self.profile = None
    def try_wait_for_frames(self, timeout_ms):
        self.calls.append(timeout_ms)
        try:
            result = next(self.frames)
        except StopIteration:
            raise DeviceNotConnectedError('End of synthetic input')
        if self.on_return: self.on_return()
        return True, result
    def start(self, config): return self.profile
    def stop(self): self.calls.append('stop')


def fixture(frames=(), depth=False):
    config = SimpleNamespace(serial_number_or_name='042', fps=30, width=4, height=3,
        color_mode=ColorMode.RGB, use_depth=depth, warmup_s=0, rotation=None)
    with patch.object(camera_module.RealSenseCamera, 'find_cameras', return_value=[{'id':'042'}]):
        cam = camera_module.RealSenseCamera(config)
    cam.rs_pipeline = Pipeline(frames)
    cam.rs_profile = object()
    cam._stream_session_id = 'stream-one'
    cam._stream_info = dict(stream_session_id='stream-one', serial_number='042', fps=30)
    cam.thread = SimpleNamespace(is_alive=lambda: True)
    cam.stop_event = Event()
    if depth:
        cam._align_to_color = SimpleNamespace(process=lambda frame: frame)
    return cam


class CameraMetadataTests(unittest.TestCase):
    def setUp(self):
        for name in ('socket', 'create_connection'):
            p = patch.object(socket, name, forbidden)
            p.start()
            self.addCleanup(p.stop)

    def publish(self, cam):
        cam._read_loop()  # The fake pipeline ends with DeviceNotConnectedError.

    def test_same_sdk_frame_supplies_image_number_time_and_domain(self):
        cam = fixture([Frames(Frame(17))])
        self.publish(cam)
        image, meta = cam.async_read_with_metadata()
        self.assertTrue(np.all(image == 17))
        self.assertEqual(meta['frame_number'], 17)
        self.assertEqual(meta['camera_timestamp_ms'], 17*33.3)
        self.assertEqual(meta['timestamp_domain'], 'hardware_clock')
        self.assertEqual(meta['stream_session_id'], 'stream-one')
        self.assertGreaterEqual(meta['host_read_ns'], meta['host_receive_ns'])
        self.assertEqual(meta, json.loads(json.dumps(meta, allow_nan=False)))

    def test_receive_time_precedes_processing_and_lookup_age_includes_processing(self):
        now = [1_000_000_000]
        cam = fixture([Frames(Frame(1))])
        def process(image, color_mode):
            now[0] += 20_000_000
            return image
        cam._postprocess_image = process
        clock = SimpleNamespace(monotonic_ns=lambda: now[0], perf_counter=time.perf_counter)
        with patch.object(camera_module, 'time', clock):
            self.publish(cam)
            _, meta = cam.async_read_with_metadata()
        self.assertEqual(meta['host_receive_ns'], 1_000_000_000)
        self.assertEqual(meta['host_read_ns'], 1_020_000_000)
        self.assertEqual(meta['host_frame_age_ms'], 20.)

    def test_supported_and_unsupported_optional_metadata(self):
        for optional in ({}, {1:123_000, 2:166}):
            with self.subTest(optional=optional):
                frame = Frame(5, optional=optional)
                cam = fixture([Frames(frame)])
                self.publish(cam)
                _, meta = cam.async_read_with_metadata()
                self.assertEqual(meta['sensor_timestamp_us'], optional.get(1))
                self.assertEqual(meta['actual_exposure_us'], optional.get(2))
                self.assertEqual(meta['metadata_support']['sensor_timestamp'], 1 in optional)
                self.assertEqual(frame.metadata_calls, list(optional))
                self.assertEqual(meta['metadata_errors'], {})

    def test_failed_metadata_does_not_discard_image_or_fabricate_zero(self):
        frame = Frame(9, timestamp=float('nan'))
        frame.get_frame_number = lambda: (_ for _ in ()).throw(RuntimeError('Unavailable number'))
        frame.supports_frame_metadata = lambda _: (_ for _ in ()).throw(RuntimeError('Unavailable support'))
        cam = fixture([Frames(frame)])
        self.publish(cam)
        image, meta = cam.async_read_with_metadata()
        self.assertTrue(np.all(image == 9))
        self.assertIsNone(meta['frame_number'])
        self.assertIsNone(meta['camera_timestamp_ms'])
        self.assertIsNone(meta['metadata_support']['sensor_timestamp'])
        self.assertIn('frame_number', meta['metadata_errors'])
        json.dumps(meta, allow_nan=False)

    def test_existing_read_returns_only_image_and_keeps_buffer_reference(self):
        frame = Frame(3)
        cam = fixture([Frames(frame)])
        image = cam.read()
        self.assertIs(image, frame.image)
        self.assertIsInstance(image, np.ndarray)

    def test_existing_color_depth_interfaces_are_unchanged(self):
        depth = SimpleNamespace(get_data=lambda: np.full((3,4), 101, dtype=np.uint16))
        cam = fixture([Frames(Frame(8), depth)], depth=True)
        both = cam.read()
        self.assertEqual(set(both), {'color','depth'})
        self.assertTrue(np.all(both['color'] == 8))
        self.assertTrue(np.all(both['depth'] == 101))
        cam.rs_pipeline = Pipeline([Frames(Frame(10), depth)])
        self.publish(cam)
        self.assertEqual(set(cam.async_read_both()), {'color','depth'})
        self.assertTrue(np.all(cam.async_read() == 10))
        self.assertEqual(cam.async_read_with_metadata()[1]['frame_number'], 10)

    def test_slow_consumer_gets_latest_without_replaying_old_frames(self):
        cam = fixture([Frames(Frame(n)) for n in range(1, 21)])
        self.publish(cam)
        image, meta = cam.async_read_with_metadata()
        self.assertTrue(np.all(image == 20))
        self.assertEqual(meta['frame_number'], 20)
        self.assertEqual(cam.rs_pipeline.calls[:20], [500]*20)

    def test_stopped_producer_returns_same_image_with_increasing_age(self):
        cam = fixture([Frames(Frame(4))])
        now = [1_000_000_000]
        with patch.object(camera_module, 'time', SimpleNamespace(
                monotonic_ns=lambda: now[0], perf_counter=time.perf_counter)):
            self.publish(cam)
            first, a = cam.async_read_with_metadata(timeout_ms=0)
            now[0] += 300_000_000
            second, b = cam.async_read_with_metadata(timeout_ms=0)
        self.assertIs(first, second)
        self.assertEqual(a['frame_number'], b['frame_number'])
        self.assertEqual(a['host_receive_ns'], b['host_receive_ns'])
        self.assertEqual(b['host_frame_age_ms']-a['host_frame_age_ms'], 300.)

    def test_no_frame_keeps_first_frame_timeout_and_disconnected_error(self):
        cam = fixture()
        with self.assertRaises(TimeoutError): cam.async_read_with_metadata(timeout_ms=0)
        cam.rs_profile = None
        with self.assertRaises(DeviceNotConnectedError): cam.async_read_with_metadata()

    def test_metadata_return_is_independent_and_image_is_not_copied(self):
        cam = fixture([Frames(Frame(7))])
        self.publish(cam)
        image, meta = cam.async_read_with_metadata()
        meta['frame_number'] = -1
        meta['stream_info']['fps'] = 999
        meta['metadata_support']['actual_exposure'] = True
        again, second = cam.async_read_with_metadata()
        self.assertIs(again, image)
        self.assertEqual(second['frame_number'], 7)
        self.assertEqual(second['stream_info']['fps'], 30)
        self.assertFalse(second['metadata_support']['actual_exposure'])

    def test_concurrent_publication_never_pairs_image_with_another_frame(self):
        cam = fixture([Frames(Frame(n)) for n in range(1, 1001)])
        cam.rs_pipeline.on_return = lambda: time.sleep(.0001)
        worker = Thread(target=cam._read_loop)
        worker.start()
        reads = 0
        deadline = time.monotonic()+5
        while worker.is_alive() and time.monotonic() < deadline:
            image, meta = cam.async_read_with_metadata(timeout_ms=500)
            self.assertTrue(np.all(image == meta['frame_number'] % 256))
            reads += 1
            time.sleep(.0001)
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertGreater(reads, 100)
        self.assertEqual(cam.async_read_with_metadata()[1]['frame_number'], 1000)

    def test_disconnect_and_connect_clear_old_cache_and_change_stream_identity(self):
        cam = fixture([Frames(Frame(2))])
        self.publish(cam)
        old = cam.async_read_with_metadata()[1]['stream_session_id']
        cam.thread = None
        cam.disconnect()
        self.assertIsNone(cam.latest_frame)
        self.assertIsNone(cam._latest_frame_metadata)
        self.assertFalse(cam.new_frame_event.is_set())
        profile = SimpleNamespace(
            fps=lambda:30, width=lambda:4, height=lambda:3,
            get_intrinsics=lambda:SimpleNamespace(fx=1.,fy=1.,ppx=0.,ppy=0.))
        device = SimpleNamespace(query_sensors=lambda:[],
            first_depth_sensor=lambda:SimpleNamespace(get_depth_scale=lambda:.00025))
        pipe = Pipeline([Frames(Frame(1))])
        pipe.profile = SimpleNamespace(get_device=lambda:device,
            get_stream=lambda _:SimpleNamespace(as_video_stream_profile=lambda:profile))
        cam._configure_rs_pipeline_config = lambda _:None
        cam._configure_capture_settings = lambda:None
        with patch.object(camera_module.rs, 'pipeline', return_value=pipe), \
             patch.object(camera_module.rs, 'config', return_value=object()), redirect_stdout(io.StringIO()):
            cam.connect(warmup=False)
        self.assertIsNone(cam.latest_frame)
        self.assertNotEqual(cam._stream_session_id, old)
        cam.thread = SimpleNamespace(is_alive=lambda:True)
        cam.stop_event = Event()
        self.publish(cam)
        image, meta = cam.async_read_with_metadata()
        self.assertTrue(np.all(image == 1))
        self.assertEqual(meta['stream_info']['stream_session_id'], cam._stream_session_id)


if __name__ == '__main__':
    unittest.main(verbosity=2)
