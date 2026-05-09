import threading
import numpy as np
import pyspacemouse
from typing import Tuple, Optional
import time
from collections import deque
from dataclasses import dataclass

from lerobot.common.robot_devices.operators.configs_operators import SpacemouseConfig
from lerobot.common.robot_devices.utils import precise_sleep_simple

@dataclass
class SpacemouseReading:
    """Timestamped SpaceMouse reading."""
    action: np.ndarray
    timestamp: float
    
class SpacemouseOperator:
    def __init__(
        self, 
        config: SpacemouseConfig,
        fps: int | None = None,
        buffer_size: int = 1,  # Set to 1 for minimal latency
        debug: bool = False
    ):
        self.config = config
        self.device_path = config.device_path
        self.fps = fps
        if self.fps < 100:
            self.fps = 100
        self.target_period = 1.0 / self.fps
        self.debug = debug
        
        # Use a buffer for readings
        self.buffer_size = buffer_size
        self.data_buffer = deque(maxlen=buffer_size)
        
        # Threading components
        self.is_connected = False
        self.thread = None
        self.stop_event = None
        self.data_lock = threading.Lock()
        self.new_data_event = threading.Event()
        
        # Performance tracking
        self.last_read_time = 0
        self.read_count = 0
        self.total_latency = 0
        
    def _read_spacemouse(self):
        """Reader thread that continuously reads from SpaceMouse."""
        try:
            mouse = pyspacemouse.open(path=self.device_path)
            print(f"SpaceMouse reader thread started for device {self.device_path}")
            
            last_loop_time = time.perf_counter()
            loop_count = 0
            
            while not self.stop_event.is_set():
                loop_start = time.perf_counter()
                
                # Read from device
                state = mouse.read()
                read_time = time.perf_counter()
                
                # Create reading FORCE BASED
                # reading = SpacemouseReading(
                #     action=np.array([
                #         -state.x, -state.y, -state.z,
                #         state.pitch, -state.roll, state.yaw,
                #         state.buttons[0], state.buttons[1]
                #     ], dtype=np.float64),
                #     timestamp=read_time
                # )

                # Create reading VELOCITY BASED
                reading = SpacemouseReading(
                    action=np.array([
                        state.x, state.y, state.z,
                        -state.pitch, state.roll, -state.yaw,
                        state.buttons[0], state.buttons[1]
                    ], dtype=np.float64),
                    timestamp=read_time
                )
                
                # Store in buffer
                with self.data_lock:
                    self.data_buffer.append(reading)
                    self.new_data_event.set()
                
                # Calculate timing
                processing_time = time.perf_counter() - loop_start
                sleep_time = self.target_period - processing_time
                
                if self.debug and loop_count % self.fps == 0:  # Print every second
                    actual_fps = 1.0 / (loop_start - last_loop_time) if last_loop_time else 0
                    print(f"SpaceMouse {self.device_path} - "
                          f"FPS: {actual_fps:.1f}, "
                          f"Processing: {processing_time*1000:.2f}ms, "
                          f"Sleep: {sleep_time*1000:.2f}ms")
                
                # Precise sleep if there's time
                if sleep_time > 0:
                    precise_sleep_simple(sleep_time)
                else:
                    if self.debug:
                        print(f"Warning: SpaceMouse read loop running behind by {-sleep_time*1000:.2f}ms")
                
                last_loop_time = loop_start
                loop_count += 1
                
        except Exception as e:
            print(f"Error in SpaceMouse reader thread: {e}")
        finally:
            print(f"SpaceMouse reader thread stopped for device {self.device_path}")

    def connect(self):
        """Connect to the SpaceMouse device."""
        if self.device_path is None:
            raise ValueError("Device number must be specified")
        
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError(f"SpaceMouse {self.device_path} is already connected")
        
        # Initialize thread components
        self.stop_event = threading.Event()
        self.new_data_event = threading.Event()
        self.data_buffer.clear()
        
        # Start reader thread
        self.thread = threading.Thread(target=self._read_spacemouse)
        self.thread.daemon = True
        self.thread.start()
        
        # Wait for first reading
        if self.new_data_event.wait(timeout=2.0):
            self.is_connected = True
            print(f"Connected to SpaceMouse device {self.device_path}")
        else:
            self.disconnect()
            raise RuntimeError(f"Failed to get initial reading from SpaceMouse {self.device_path}")

    def read(self, timeout: Optional[float] = None) -> np.ndarray:
        """
        Get the latest SpaceMouse data.
        Args:
            timeout: Maximum time to wait for new data (None = don't wait)
        Returns:
            Latest action array
        """
        if not self.is_connected:
            raise RuntimeError(f"SpaceMouse {self.device_path} is not connected")
        
        # Wait for new data if requested
        if timeout is not None:
            self.new_data_event.wait(timeout=timeout)
        
        # Get latest reading
        with self.data_lock:
            if not self.data_buffer:
                return np.zeros(8)  # Return zeros if no data
            
            reading = self.data_buffer[-1]  # Get most recent
            self.new_data_event.clear()
            
            # Track latency
            current_time = time.perf_counter()
            latency = current_time - reading.timestamp
            
            if self.debug:
                self.read_count += 1
                self.total_latency += latency
                if self.read_count % self.fps == 0:  # Print every second
                    avg_latency = self.total_latency / self.read_count
                    print(f"SpaceMouse {self.device_path} - "
                          f"Avg latency: {avg_latency*1000:.2f}ms, "
                          f"Current: {latency*1000:.2f}ms")
            
            return reading.action

    def read_with_info(self) -> Tuple[np.ndarray, list, float]:
        """Get data with buttons and latency information."""
        if not self.is_connected:
            raise RuntimeError(f"SpaceMouse {self.device_path} is not connected")
        
        with self.data_lock:
            if not self.data_buffer:
                return np.zeros(8), float('inf')
            
            reading = self.data_buffer[-1]
            latency = time.perf_counter() - reading.timestamp
            return reading.action, latency

    def disconnect(self):
        """Disconnect from the SpaceMouse device."""
        if self.thread is not None and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=2.0)
            
        self.thread = None
        self.stop_event = None
        self.data_buffer.clear()
        self.is_connected = False
        
        print(f"Disconnected from SpaceMouse device {self.device_path}")