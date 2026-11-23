# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Provides the RealSenseCamera class for capturing frames from Intel RealSense cameras.
"""

import logging
import math
import time
import uuid
from copy import deepcopy
from importlib.metadata import version
from threading import Event, Lock, Thread
from typing import Any

import cv2  # type: ignore  # TODO: add type stubs for OpenCV
import numpy as np  # type: ignore  # TODO: add type stubs for numpy
from numpy.typing import NDArray  # type: ignore  # TODO: add type stubs for numpy.typing

try:
    import pyrealsense2 as rs  # type: ignore  # TODO: add type stubs for pyrealsense2
except Exception as e:
    logging.info(f"Could not import realsense: {e}")

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..camera import Camera
from ..configs import ColorMode
from ..utils import get_cv2_rotation
from .configuration_realsense import RealSenseCameraConfig

logger = logging.getLogger(__name__)


class RealSenseCamera(Camera):
    """
    Manages interactions with Intel RealSense cameras for frame and depth recording.

    This class provides an interface similar to `OpenCVCamera` but tailored for
    RealSense devices, leveraging the `pyrealsense2` library. It uses the camera's
    unique serial number for identification, offering more stability than device
    indices, especially on Linux. It also supports capturing depth maps alongside
    color frames.

    Use the provided utility script to find available camera indices and default profiles:
    ```bash
    lerobot-find-cameras realsense
    ```

    A `RealSenseCamera` instance requires a configuration object specifying the
    camera's serial number or a unique device name. If using the name, ensure only
    one camera with that name is connected.

    The camera's default settings (FPS, resolution, color mode) from the stream
    profile are used unless overridden in the configuration.

    Example:
        ```python
        from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
        from lerobot.cameras import ColorMode, Cv2Rotation

        # Basic usage with serial number
        config = RealSenseCameraConfig(serial_number_or_name="0123456789") # Replace with actual SN
        camera = RealSenseCamera(config)
        camera.connect()

        # Read 1 frame synchronously
        color_image = camera.read()
        print(color_image.shape)

        # Read 1 frame asynchronously
        async_image = camera.async_read()

        # When done, properly disconnect the camera using
        camera.disconnect()

        # Example with depth capture and custom settings
        custom_config = RealSenseCameraConfig(
            serial_number_or_name="0123456789", # Replace with actual SN
            fps=30,
            width=1280,
            height=720,
            color_mode=ColorMode.BGR, # Request BGR output
            rotation=Cv2Rotation.NO_ROTATION,
            use_depth=True
        )
        depth_camera = RealSenseCamera(custom_config)
        depth_camera.connect()

        # Read 1 depth frame
        depth_map = depth_camera.read_depth()

        # Example using a unique camera name
        name_config = RealSenseCameraConfig(serial_number_or_name="Intel RealSense D435") # If unique
        name_camera = RealSenseCamera(name_config)
        # ... connect, read, disconnect ...
        ```
    """

    def __init__(self, config: RealSenseCameraConfig):
        """
        Initializes the RealSenseCamera instance.

        Args:
            config: The configuration settings for the camera.
        """

        super().__init__(config)

        self.config = config

        # The user may pass either a serial number (which can be numeric or
        # alphanumeric depending on the camera) or a human-readable device name.
        # Old logic used `str.isdigit()` to detect a serial number which fails for
        # alphanumeric serials (e.g. 'f1181599'). Try to resolve the value
        # robustly by checking if it matches any discovered device `id` first,
        # then fall back to treating it as a numeric-only serial, and finally as
        # a device name.
        provided = config.serial_number_or_name

        resolved_serial = None
        try:
            # try to find a device whose reported serial (stored as 'id') equals the provided string
            camera_infos = self.find_cameras()
            matching = [cam for cam in camera_infos if str(cam.get("id")) == str(provided)]
            if matching:
                resolved_serial = str(matching[0].get("id"))
        except Exception:
            # If pyrealsense2 isn't available or find_cameras fails, we'll fall back
            # to the other resolution heuristics below.
            resolved_serial = None

        if resolved_serial is not None:
            self.serial_number = resolved_serial
        elif str(provided).isdigit():
            # purely numeric string — assume it's a serial
            self.serial_number = str(provided)
        else:
            # treat provided string as a device "name" and look up its serial
            self.serial_number = self._find_serial_number_from_name(config.serial_number_or_name)

        self.fps = config.fps
        self.color_mode = config.color_mode
        self.use_depth = config.use_depth
        self.warmup_s = config.warmup_s

        self.rs_pipeline: rs.pipeline | None = None
        self.rs_profile: rs.pipeline_profile | None = None
        # When depth is enabled, align depth to the color stream so the returned
        # depth map shares the same pixel grid as RGB.
        self._align_to_color: Any | None = None

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: NDArray[Any] | None = None
        self.latest_depth_frame: NDArray[Any] | None = None
        self.new_frame_event: Event = Event()
        self._latest_frame_metadata: dict[str, Any] | None = None
        self._stream_session_id: str | None = None
        self._stream_info: dict[str, Any] = {}

        self.rotation: int | None = get_cv2_rotation(config.rotation)

        if self.height and self.width:
            self.capture_width, self.capture_height = self.width, self.height
            if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                self.capture_width, self.capture_height = self.height, self.width

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.serial_number})"

    @property
    def is_connected(self) -> bool:
        """Checks if the camera pipeline is started and streams are active."""
        return self.rs_pipeline is not None and self.rs_profile is not None

    def connect(self, warmup: bool = True) -> None:
        """
        Connects to the RealSense camera specified in the configuration.

        Initializes the RealSense pipeline, configures the required streams (color
        and optionally depth), starts the pipeline, and validates the actual stream settings.

        Raises:
            DeviceAlreadyConnectedError: If the camera is already connected.
            ValueError: If the configuration is invalid (e.g., missing serial/name, name not unique).
            ConnectionError: If the camera is found but fails to start the pipeline or no RealSense devices are detected at all.
            RuntimeError: If the pipeline starts but fails to apply requested settings.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        self.rs_pipeline = rs.pipeline()
        rs_config = rs.config()
        self._configure_rs_pipeline_config(rs_config)

        try:
            self.rs_profile = self.rs_pipeline.start(rs_config)
        except RuntimeError as e:
            self.rs_profile = None
            self.rs_pipeline = None
            raise ConnectionError(
                f"Failed to open {self}.Run `lerobot-find-cameras realsense` to find available cameras."
            ) from e

        self._configure_capture_settings()
        self._reset_frame_cache()
        self._stream_session_id = uuid.uuid4().hex
        try:
            sdk_version = version("pyrealsense2")
        except Exception:
            sdk_version = None
        self._stream_info = {
            "stream_session_id": self._stream_session_id,
            "serial_number": self.serial_number,
            "stream": "color",
            "width": self.capture_width,
            "height": self.capture_height,
            "fps": self.fps,
            "color_mode": str(self.color_mode),
            "sdk_version": sdk_version,
            "host_clock": "Ubuntu monotonic_ns",
            "host_receive_boundary": "pipeline.try_wait_for_frames return",
        }

        # Align depth to color (if enabled) so downstream consumers can assume
        # depth and RGB are in the same pixel coordinate frame.
        self._align_to_color = rs.align(rs.stream.color) if self.use_depth else None

        # Optional: configure RGB sensor exposure and white-balance options
        try:
            dev = self.rs_profile.get_device()  # type: ignore[union-attr]
            sensors = dev.query_sensors()
            color_sensor = None
            for s in sensors:
                try:
                    if s.get_info(rs.camera_info.name) == "RGB Camera":  # type: ignore[name-defined]
                        color_sensor = s
                        break
                except Exception:
                    continue

            if color_sensor is not None:
                # Auto-exposure toggle
                try:
                    if color_sensor.supports(rs.option.enable_auto_exposure):  # type: ignore[name-defined]
                        color_sensor.set_option(
                            rs.option.enable_auto_exposure, 1.0 if self.config.enable_auto_exposure else 0.0
                        )
                    if not self.config.enable_auto_exposure:
                        if self.config.exposure is not None and color_sensor.supports(rs.option.exposure):
                            color_sensor.set_option(rs.option.exposure, float(self.config.exposure))
                            print(f"Manual Exposure:  {self.config.exposure}")
                        if self.config.gain is not None and color_sensor.supports(rs.option.gain):
                            color_sensor.set_option(rs.option.gain, float(self.config.gain))
                            print(f"Manual Gain:  {self.config.gain}")
                except Exception:
                    # Non-fatal: continue without forcing exposure options
                    pass

                # Auto white-balance toggle
                try:
                    if color_sensor.supports(rs.option.enable_auto_white_balance):  # type: ignore[name-defined]
                        color_sensor.set_option(
                            rs.option.enable_auto_white_balance,
                            1.0 if self.config.enable_auto_white_balance else 0.0,
                        )
                    if not self.config.enable_auto_white_balance:
                        if self.config.white_balance is not None and color_sensor.supports(rs.option.white_balance):
                            # Some devices require values in steps of 100; driver will clamp if needed.
                            color_sensor.set_option(rs.option.white_balance, float(self.config.white_balance))
                            print(f"Manual WB:  {self.config.white_balance}K")
                except Exception:
                    # Non-fatal
                    pass
        except Exception:
            # If sensor inspection fails, do not block camera usage.
            pass

        if warmup:
            time.sleep(
                1
            )  # NOTE(Steven): RS cameras need a bit of time to warm up before the first read. If we don't wait, the first read from the warmup will raise.
            start_time = time.time()
            while time.time() - start_time < self.warmup_s:
                self.read()
                time.sleep(0.1)

        # get the configs
        color_stream = self.rs_profile.get_stream(rs.stream.color)
        color_profile = color_stream.as_video_stream_profile()
        actual_fps = color_profile.fps()
        actual_width = color_profile.width()
        actual_height = color_profile.height()
        print(f"Actual fps: {actual_fps}")
        print(f"Actual width: {actual_width}")
        print(f"Actual height: {actual_height}")

        # query the depth sensor’s scale (in meters per unit)
        depth_sensor = dev.first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        # Mirror runtime calibration into config for convenient access.
        self.config.depth_scale = self.depth_scale
        print(f"Depth-unit = {self.depth_scale:.6f} m")  # typically 0.001 m for L515
        # print(f"Clipping range: {self.clipping_range_meter[0]}m - {self.clipping_range_meter[1]}m")
        # self.clipping_range_pixel = [int(self.clipping_range_meter[0] / self.depth_scale),
        #                              int(self.clipping_range_meter[1] / self.depth_scale)]
        
        # print the camera intrinsics
        intrinsics = color_profile.get_intrinsics()
        self.camera_intrinsics = np.array(
            [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        # Mirror runtime calibration into config for convenient access.
        self.config.camera_intrinsics = self.camera_intrinsics.astype(float).tolist()
        print(f"Camera intrinsics: {self.camera_intrinsics}")

        logger.info(f"{self} connected.")


    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """
        Detects available Intel RealSense cameras connected to the system.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries,
            where each dictionary contains 'type', 'id' (serial number), 'name',
            firmware version, USB type, and other available specs, and the default profile properties (width, height, fps, format).

        Raises:
            OSError: If pyrealsense2 is not installed.
            ImportError: If pyrealsense2 is not installed.
        """
        found_cameras_info = []
        context = rs.context()
        devices = context.query_devices()

        for device in devices:
            camera_info = {
                "name": device.get_info(rs.camera_info.name),
                "type": "RealSense",
                "id": device.get_info(rs.camera_info.serial_number),
                "firmware_version": device.get_info(rs.camera_info.firmware_version),
                "usb_type_descriptor": device.get_info(rs.camera_info.usb_type_descriptor),
                "physical_port": device.get_info(rs.camera_info.physical_port),
                "product_id": device.get_info(rs.camera_info.product_id),
                "product_line": device.get_info(rs.camera_info.product_line),
            }

            # Get stream profiles for each sensor
            sensors = device.query_sensors()
            for sensor in sensors:
                profiles = sensor.get_stream_profiles()

                for profile in profiles:
                    if profile.is_video_stream_profile() and profile.is_default():
                        vprofile = profile.as_video_stream_profile()
                        stream_info = {
                            "stream_type": vprofile.stream_name(),
                            "format": vprofile.format().name,
                            "width": vprofile.width(),
                            "height": vprofile.height(),
                            "fps": vprofile.fps(),
                        }
                        camera_info["default_stream_profile"] = stream_info

            found_cameras_info.append(camera_info)

        return found_cameras_info

    def _find_serial_number_from_name(self, name: str) -> str:
        """Finds the serial number for a given unique camera name."""
        camera_infos = self.find_cameras()

        # Find devices whose human-readable name matches the provided name
        found_devices = [cam for cam in camera_infos if str(cam.get("name")) == name]

        if not found_devices:
            available_names = [cam.get("name") for cam in camera_infos]
            raise ValueError(
                f"No RealSense camera found with name '{name}'. Available camera names: {available_names}"
            )

        if len(found_devices) > 1:
            ids = [dev.get("id") for dev in found_devices]
            raise ValueError(
                f"Multiple RealSense cameras found with name '{name}'. "
                f"Please use a unique serial number instead. Found ids: {ids}"
            )

        serial_number = str(found_devices[0].get("id"))
        return serial_number

    def _configure_rs_pipeline_config(self, rs_config: Any) -> None:
        """Creates and configures the RealSense pipeline configuration object."""
        rs.config.enable_device(rs_config, self.serial_number)

        if self.width and self.height and self.fps:
            rs_config.enable_stream(
                rs.stream.color, self.capture_width, self.capture_height, rs.format.rgb8, self.fps
            )
            if self.use_depth:
                rs_config.enable_stream(
                    rs.stream.depth, self.capture_width, self.capture_height, rs.format.z16, self.fps
                )
        else:
            rs_config.enable_stream(rs.stream.color)
            if self.use_depth:
                rs_config.enable_stream(rs.stream.depth)

    def _configure_capture_settings(self) -> None:
        """Sets fps, width, and height from device stream if not already configured.

        Uses the color stream profile to update unset attributes. Handles rotation by
        swapping width/height when needed. Original capture dimensions are always stored.

        Raises:
            DeviceNotConnectedError: If device is not connected.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"Cannot validate settings for {self} as it is not connected.")

        if self.rs_profile is None:
            raise RuntimeError(f"{self}: rs_profile must be initialized before use.")

        stream = self.rs_profile.get_stream(rs.stream.color).as_video_stream_profile()

        if self.fps is None:
            self.fps = stream.fps()

        if self.width is None or self.height is None:
            actual_width = int(round(stream.width()))
            actual_height = int(round(stream.height()))
            if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                self.width, self.height = actual_height, actual_width
                self.capture_width, self.capture_height = actual_width, actual_height
            else:
                self.width, self.height = actual_width, actual_height
                self.capture_width, self.capture_height = actual_width, actual_height

    def read_depth(self, timeout_ms: int = 200) -> NDArray[Any]:
        """
        Reads a single frame (depth) synchronously from the camera.

        This is a blocking call. It waits for a coherent set of frames (depth)
        from the camera hardware via the RealSense pipeline.

        Args:
            timeout_ms (int): Maximum time in milliseconds to wait for a frame. Defaults to 200ms.

        Returns:
            np.ndarray: The depth map as a NumPy array (height, width)
                  of type `np.uint16` (raw depth values in millimeters) and rotation.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If reading frames from the pipeline fails or frames are invalid.
        """

        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        if not self.use_depth:
            raise RuntimeError(
                f"Failed to capture depth frame '.read_depth()'. Depth stream is not enabled for {self}."
            )

        start_time = time.perf_counter()

        if self.rs_pipeline is None:
            raise RuntimeError(f"{self}: rs_pipeline must be initialized before use.")

        ret, frame = self.rs_pipeline.try_wait_for_frames(timeout_ms=timeout_ms)

        if not ret or frame is None:
            raise RuntimeError(f"{self} read_depth failed (status={ret}).")

        depth_frame = frame.get_depth_frame()
        depth_map = np.asanyarray(depth_frame.get_data())

        depth_map_processed = self._postprocess_image(depth_map, depth_frame=True)

        read_duration_ms = (time.perf_counter() - start_time) * 1e3
        logger.debug(f"{self} read took: {read_duration_ms:.1f}ms")

        return depth_map_processed

    def read(self, color_mode: ColorMode | None = None, timeout_ms: int = 200) -> NDArray[Any] | dict[str, NDArray[Any]]:
        """
        Reads a single frame (color) synchronously from the camera.

        This is a blocking call. It waits for a coherent set of frames (color)
        from the camera hardware via the RealSense pipeline.

        Args:
            timeout_ms (int): Maximum time in milliseconds to wait for a frame. Defaults to 200ms.

        Returns:
            np.ndarray: The captured color frame as a NumPy array
              (height, width, channels), processed according to `color_mode` and rotation.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If reading frames from the pipeline fails or frames are invalid.
            ValueError: If an invalid `color_mode` is requested.
        """

        return self._read_with_metadata(color_mode=color_mode, timeout_ms=timeout_ms)[0]

    def _read_with_metadata(self, color_mode=None, timeout_ms=200):
        """Read one frame; metadata describes RGB, including when depth is enabled."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        start_time = time.perf_counter()

        if self.rs_pipeline is None:
            raise RuntimeError(f"{self}: rs_pipeline must be initialized before use.")

        ret, frames = self.rs_pipeline.try_wait_for_frames(timeout_ms=timeout_ms)
        host_receive_ns = time.monotonic_ns()

        if not ret or frames is None:
            raise RuntimeError(f"{self} read failed (status={ret}).")

        # If depth is enabled, align frames to the color stream so depth is
        # returned at the color resolution and aligned pixelwise.
        if self.use_depth:
            if self._align_to_color is None:
                raise RuntimeError(f"{self}: depth is enabled but align-to-color is not initialized.")
            frames = self._align_to_color.process(frames)

        color_frame = frames.get_color_frame()
        metadata = self._color_frame_metadata(color_frame, host_receive_ns)
        color_image_raw = np.asanyarray(color_frame.get_data())
        color_image_processed = self._postprocess_image(color_image_raw, color_mode)

        # Optional depth capture when enabled
        if self.use_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame is None:
                raise RuntimeError(f"{self} depth frame is None despite use_depth=True.")
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_processed = self._postprocess_image(depth_raw, depth_frame=True)

            read_duration_ms = (time.perf_counter() - start_time) * 1e3
            logger.debug(f"{self} read (color+depth) took: {read_duration_ms:.1f}ms")

            # Return both color and depth in a dict to keep backward compatibility for color-only users.
            return {"color": color_image_processed, "depth": depth_processed}, metadata

        read_duration_ms = (time.perf_counter() - start_time) * 1e3
        logger.debug(f"{self} read took: {read_duration_ms:.1f}ms")

        return color_image_processed, metadata

    def _color_frame_metadata(self, frame, host_receive_ns):
        """Read from this exact SDK frame; unavailable metadata never rejects its image."""
        errors = {}

        def query(name, getter):
            try:
                value = getter()
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("Non-finite metadata")
                return value
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                return None

        result = {
            "stream_session_id": self._stream_session_id,
            "frame_number": query("frame_number", lambda: int(frame.get_frame_number())),
            "camera_timestamp_ms": query("camera_timestamp_ms", lambda: float(frame.get_timestamp())),
            "timestamp_domain": query(
                "timestamp_domain", lambda: str(frame.get_frame_timestamp_domain()).rsplit(".", 1)[-1]
            ),
            "host_receive_ns": host_receive_ns,
            "stream_info": self._stream_info,
            "metadata_support": {},
            "metadata_errors": errors,
        }
        for name in ("sensor_timestamp", "actual_exposure"):
            option = getattr(rs.frame_metadata_value, name, None)
            supported = query(name + "_supported", lambda: bool(
                option is not None and frame.supports_frame_metadata(option)
            ))
            result["metadata_support"][name] = supported
            result[name + "_us"] = query(name, lambda: int(frame.get_frame_metadata(option))) if supported else None
        return result

    def _reset_frame_cache(self):
        """Discard the previous stream's image and metadata together."""
        with self.frame_lock:
            self.latest_frame = None
            self.latest_depth_frame = None
            self._latest_frame_metadata = None
            self.new_frame_event.clear()
        self._stream_session_id = None
        self._stream_info = {}

    def _postprocess_image(
        self, image: NDArray[Any], color_mode: ColorMode | None = None, depth_frame: bool = False
    ) -> NDArray[Any]:
        """
        Applies color conversion, dimension validation, and rotation to a raw color frame.

        Args:
            image (np.ndarray): The raw image frame (expected RGB format from RealSense).
            color_mode (Optional[ColorMode]): The target color mode (RGB or BGR). If None,
                                             uses the instance's default `self.color_mode`.

        Returns:
            np.ndarray: The processed image frame according to `self.color_mode` and `self.rotation`.

        Raises:
            ValueError: If the requested `color_mode` is invalid.
            RuntimeError: If the raw frame dimensions do not match the configured
                          `width` and `height`.
        """

        if color_mode and color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid requested color mode '{color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )

        if depth_frame:
            h, w = image.shape
        else:
            h, w, c = image.shape

            if c != 3:
                raise RuntimeError(f"{self} frame channels={c} do not match expected 3 channels (RGB/BGR).")

        # NOTE: Some RealSense devices (e.g. L515) may stream depth at a lower
        # resolution than color (e.g. 320x240 depth with 640x480 color). For
        # webcam-like usage we enforce expected capture dimensions for *color*
        # to catch misconfiguration, but we accept native depth resolution.
        if not depth_frame and (h != self.capture_height or w != self.capture_width):
            raise RuntimeError(
                f"{self} frame width={w} or height={h} do not match configured width={self.capture_width} or height={self.capture_height}."
            )

        processed_image = image
        # Never apply color conversions to depth frames.
        if not depth_frame and self.color_mode == ColorMode.BGR:
            processed_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]:
            processed_image = cv2.rotate(processed_image, self.rotation)

        # Guardrail: depth should remain a single-channel image.
        if depth_frame and processed_image.ndim != 2:
            raise RuntimeError(
                f"{self} expected depth frame to be 2D (H,W) but got shape={processed_image.shape}. "
                "Depth must be raw (uint16/float) not colorized."
            )

        return processed_image

    def _read_loop(self) -> None:
        """
        Internal loop run by the background thread for asynchronous reading.

        On each iteration:
        1. Reads a color frame with 500ms timeout
        2. Stores result in latest_frame (thread-safe)
        3. Sets new_frame_event to notify listeners

        Stops on DeviceNotConnectedError, logs other errors and continues.
        """
        if self.stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")

        while not self.stop_event.is_set():
            try:
                frame, metadata = self._read_with_metadata(timeout_ms=500)

                # For async_read compatibility, store only the color image, but also
                # keep depth in a separate buffer when available.
                if isinstance(frame, dict):
                    color_image = frame.get("color")
                    depth_image = frame.get("depth")
                else:
                    color_image = frame
                    depth_image = None

                with self.frame_lock:
                    self.latest_frame = color_image
                    self._latest_frame_metadata = metadata
                    if depth_image is not None:
                        self.latest_depth_frame = depth_image
                self.new_frame_event.set()

            except DeviceNotConnectedError:
                break
            except Exception as e:
                logger.warning(f"Error reading frame in background thread for {self}: {e}")

    def _start_read_thread(self) -> None:
        """Starts or restarts the background read thread if it's not running."""
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.1)
        if self.stop_event is not None:
            self.stop_event.set()

        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, args=(), name=f"{self}_read_loop")
        self.thread.daemon = True
        self.thread.start()

    def _stop_read_thread(self) -> None:
        """Signals the background read thread to stop and waits for it to join."""
        if self.stop_event is not None:
            self.stop_event.set()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        self.thread = None
        self.stop_event = None

    # NOTE(Steven): Missing implementation for depth for now
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        """
        Reads the latest available frame data (color) asynchronously.

        This method retrieves the most recent color frame captured by the background
        read thread. It does not block waiting for the camera hardware directly,
        but may wait up to timeout_ms for the background thread to provide a frame.

        Args:
            timeout_ms (float): Maximum time in milliseconds to wait for a frame
                to become available. Defaults to 200ms (0.2 seconds).

        Returns:
            np.ndarray:
            The latest captured frame data (color image), processed according to configuration.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            TimeoutError: If no frame data becomes available within the specified timeout.
            RuntimeError: If the background thread died unexpectedly or another error occurs.
        """
        return self.async_read_with_metadata(timeout_ms=timeout_ms)[0]

    def async_read_with_metadata(self, timeout_ms: float = 200):
        """Return the latest RGB image and its matching metadata in one locked lookup.

        Existing images are returned immediately, even if repeated or old. Timeout
        applies only to obtaining the first image. Age starts at SDK read return,
        not at exposure. Metadata is copied; the image retains its SDK buffer owner
        through get_data()'s keep-alive binding and must not be modified in place.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.thread is None or not self.thread.is_alive():
            self._start_read_thread()

        with self.frame_lock:
            frame, metadata = self.latest_frame, self._latest_frame_metadata
            host_read_ns = time.monotonic_ns()
        if frame is None:
            if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
                thread_alive = self.thread is not None and self.thread.is_alive()
                raise TimeoutError(
                    f"Timed out waiting for first frame from camera {self} after {timeout_ms} ms. "
                    f"Read thread alive: {thread_alive}."
                )
            with self.frame_lock:
                frame, metadata = self.latest_frame, self._latest_frame_metadata
                host_read_ns = time.monotonic_ns()
            if frame is None:
                raise RuntimeError(f"Internal error: Event set but no frame available for {self}.")

        result = deepcopy(metadata) if metadata is not None else {}
        result["host_read_ns"] = host_read_ns
        received_ns = result.get("host_receive_ns")
        result["host_frame_age_ms"] = (
            (host_read_ns - received_ns) / 1_000_000 if received_ns is not None else None
        )
        return frame, result

    def async_read_both(self, timeout_ms: float = 200) -> dict[str, NDArray[Any]]:
        """Asynchronously read the latest color and (optionally) depth frames.

        Returns a dict with keys "color" and, when `use_depth` is True and a
        depth frame has been captured, "depth".

        This method uses the same background thread as `async_read` but exposes
        the secondary depth buffer as well.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.thread is None or not self.thread.is_alive():
            self._start_read_thread()

        # Fast path: return the most recent frames immediately if available.
        with self.frame_lock:
            color = self.latest_frame
            depth = self.latest_depth_frame if self.use_depth else None
        if color is not None and (not self.use_depth or depth is not None):
            result: dict[str, NDArray[Any]] = {"color": color}
            if depth is not None:
                result["depth"] = depth
            return result

        # First-frame fallback: wait up to timeout for the background thread to populate.
        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            thread_alive = self.thread is not None and self.thread.is_alive()
            raise TimeoutError(
                f"Timed out waiting for first frame from camera {self} after {timeout_ms} ms. "
                f"Read thread alive: {thread_alive}."
            )

        with self.frame_lock:
            color = self.latest_frame
            depth = self.latest_depth_frame if self.use_depth else None

        if color is None:
            raise RuntimeError(f"Internal error: Event set but no color frame available for {self}.")

        # If depth is required but not available, surface a TimeoutError so callers
        # know the read failed to deliver a coherent color+depth pair. Previously we
        # returned only color in this case which led to inconsistent observation
        # dictionaries (color present but no depth key).
        if self.use_depth and depth is None:
            thread_alive = self.thread is not None and self.thread.is_alive()
            raise TimeoutError(
                f"Timed out waiting for depth frame from camera {self} after {timeout_ms} ms. "
                f"Read thread alive: {thread_alive}."
            )

        result = {"color": color}
        if depth is not None:
            result["depth"] = depth
        return result

    def disconnect(self) -> None:
        """
        Disconnects from the camera, stops the pipeline, and cleans up resources.

        Stops the background read thread (if running) and stops the RealSense pipeline.

        Raises:
            DeviceNotConnectedError: If the camera is already disconnected (pipeline not running).
        """

        if not self.is_connected and self.thread is None:
            raise DeviceNotConnectedError(
                f"Attempted to disconnect {self}, but it appears already disconnected."
            )

        if self.thread is not None:
            self._stop_read_thread()

        if self.rs_pipeline is not None:
            self.rs_pipeline.stop()
            self.rs_pipeline = None
            self.rs_profile = None

        self._reset_frame_cache()
        logger.info(f"{self} disconnected.")
