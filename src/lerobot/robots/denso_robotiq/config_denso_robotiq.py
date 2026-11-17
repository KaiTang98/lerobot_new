from dataclasses import dataclass, field
from lerobot.robots.config import RobotConfig
from lerobot.cameras.configs import CameraConfig
from .core import finite


@RobotConfig.register_subclass('denso_robotiq')
@dataclass(kw_only=True)
class DensoRobotiqConfig(RobotConfig):
    server_ip: str = '169.254.55.221'
    server_port: int = 12345
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    gripper_port: str = '/dev/ttyXRUSB0'
    # Explicit values required for live use; no silent full-speed/full-force defaults.
    gripper_speed: int | None = None
    gripper_force: int | None = None
    initial_gripper_closed: bool = False  # software target only; no startup motion
    gripper_poll_hz: float = 20.0
    hardware_enabled: bool = False
    gain_xyz: tuple[float,float,float] = (1.0,1.0,1.0)
    max_offset_mm: tuple[float,float,float] = (500.0,500.0,100.0)
    deadzone_mm: float = 1.0
    trigger_debounce_s: float = .1
    max_action_age_s: float = .25
    max_state_age_s: float = .5
    max_gripper_age_s: float = .5
    connect_timeout_s: float = 3.0
    io_timeout_s: float = .2
    # Optional JSONL sidecar: local monotonic capture/send/read times + reference events.
    diagnostics_path: str | None = None
    # Record full per-frame metadata beside the dataset; no device behavior changes.
    record_telemetry: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.gripper_port == 'auto' or not self.gripper_port:
            raise ValueError('Explicit gripper serial port required')
        for v in (self.gripper_speed,self.gripper_force):
            if v is not None and (type(v) is not int or not 0<=v<=255):
                raise ValueError('Gripper speed/force must be integers in [0,255]')
        for v in (self.gripper_poll_hz,self.max_action_age_s,self.max_state_age_s,
                  self.max_gripper_age_s,self.connect_timeout_s,self.io_timeout_s):
            if finite(v)<=0:
                raise ValueError('Timing parameters must be positive')
        if len(self.gain_xyz)!=3 or len(self.max_offset_mm)!=3:
            raise ValueError('Need three XYZ gains/bounds')
        if any(finite(v)<=0 for v in (*self.gain_xyz,*self.max_offset_mm)):
            raise ValueError('XYZ gains/bounds must be positive')
        if finite(self.deadzone_mm)<0 or finite(self.trigger_debounce_s)<0:
            raise ValueError('Negative deadzone/debounce')
