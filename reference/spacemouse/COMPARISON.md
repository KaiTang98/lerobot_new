# SpaceMouse 新旧版本对比

> 对比旧版 `reference/spacemouse/`（原 lerobot 项目中的实现）与新版 `src/lerobot/teleoperators/spacemouse/` 和 `src/lerobot/teleoperators/bi_spacemouse/`（当前项目中的实现）。

---

## 1. 文件结构对比

### 旧版（reference/spacemouse/）

```
reference/spacemouse/
├── spacemouse.py          # SpacemouseOperator 类（读取+处理全部在一个类中）
└── configs_operators.py   # SpacemouseConfig 配置（OperatorConfig 子类）
```

- 仅支持**单个** SpaceMouse 设备
- 2 个文件，结构简单

### 新版（src/lerobot/teleoperators/）

```
src/lerobot/teleoperators/
├── spacemouse/                    # 单设备版
│   ├── __init__.py
│   ├── spacemouse.py              # SpacemouseTeleop（继承 Teleoperator 基类）
│   ├── config_spacemouse.py       # SpacemouseConfig（TeleoperatorConfig 子类）
│   └── utils_spacemouse.py        # 命令行调试工具
│
└── bi_spacemouse/                 # 双设备（双手）版 ← 新增
    ├── __init__.py
    ├── bi_spacemouse.py           # BiSpacemouseTeleop（继承 Teleoperator 基类）
    ├── config_bi_spacemouse.py    # BiSpacemouseConfig
    └── utils_bi_spacemouse.py     # 命令行调试工具
```

- 支持**单设备**和**双设备（双手）**两种模式
- 遵循 LeRobot 新架构的模块化结构（config / teleop / utils 分离）
- 提供独立的命令行调试工具（`utils_*.py`）

---

## 2. 架构设计对比

| 维度 | 旧版 | 新版 |
|------|------|------|
| **基类** | 无基类，独立 `SpacemouseOperator` 类 | 继承 `Teleoperator` 抽象基类 |
| **配置注册** | `OperatorConfig.register_subclass("spacemouse")` | `TeleoperatorConfig.register_subclass("spacemouse")` / `"bi_spacemouse"` |
| **类名** | `SpacemouseOperator` | `SpacemouseTeleop` / `BiSpacemouseTeleop` |
| **返回值** | `np.ndarray`（8 长度数组） | `dict[str, Any]`（命名键值对） |
| **错误处理** | 手动 `raise RuntimeError/ValueError` | 使用框架标准异常 `DeviceAlreadyConnectedError` / `DeviceNotConnectedError` |
| **依赖导入** | 顶层 `import pyspacemouse` | 延迟导入（`connect()` 时才 import），未安装时给出友好提示 |
| **双设备支持** | ❌ 无 | ✅ `BiSpacemouseTeleop` 支持左右两台 SpaceMouse |

### 旧版接口

```python
class SpacemouseOperator:
    def connect(self) -> None
    def read(self, timeout=None) -> np.ndarray          # 8-length array
    def read_with_info(self) -> Tuple[np.ndarray, float] # array + latency
    def disconnect(self) -> None
```

### 新版接口（符合 Teleoperator 抽象基类）

```python
class SpacemouseTeleop(Teleoperator):
    # 必须实现的 Teleoperator 接口
    @property action_features -> dict
    @property feedback_features -> dict
    @property is_connected -> bool
    @property is_calibrated -> bool
    def connect(self, calibrate=True) -> None
    def calibrate(self) -> None
    def configure(self) -> None
    def get_action(self) -> dict[str, Any]           # 命名字典
    def send_feedback(self, feedback) -> None
    def disconnect(self) -> None
    # 额外
    def get_teleop_events(self) -> dict[str, Any]    # 干预检测
```

---

## 3. 配置项对比

### 旧版 SpacemouseConfig

```python
@dataclass
class SpacemouseConfig(OperatorConfig):
    device_path: str       # 必填
    fps: int | None = None # 可选
```

- 仅 2 个参数
- `device_path` 为**必填**
- 无轴翻转、缩放、死区等配置
- 轴方向在代码中**硬编码**

### 新版 SpacemouseConfig

```python
@dataclass(kw_only=True)
class SpacemouseConfig(TeleoperatorConfig):
    device_path: str | None = None    # 可选，None 用默认设备
    fps: int = 100

    translation_scale: float = 1.0    # 平移缩放
    rotation_scale: float = 1.0       # 旋转缩放

    invert_vx: bool = False           # X 轴翻转
    invert_vy: bool = False           # Y 轴翻转
    invert_vz: bool = False           # Z 轴翻转
    invert_ox: bool = True            # 俯仰翻转（默认翻转）
    invert_oy: bool = False           # 横滚翻转
    invert_oz: bool = True            # 偏航翻转（默认翻转）

    deadzone: float = 0.0             # 死区阈值
```

### 新版 BiSpacemouseConfig（双设备）

```python
@dataclass(kw_only=True)
class BiSpacemouseConfig(TeleoperatorConfig):
    left_device_path: str | None = None
    right_device_path: str | None = None
    fps: int = 100

    # 独立的左/右缩放
    translation_scale_left: float = 1.0
    translation_scale_right: float = 1.0
    rotation_scale_left: float = 1.0
    rotation_scale_right: float = 1.0

    # 独立的左/右轴翻转（平移+旋转各6个）
    invert_left_vx/vy/vz: bool
    invert_left_ox/oy/oz: bool
    invert_right_vx/vy/vz: bool
    invert_right_ox/oy/oz: bool

    # 独立死区
    deadzone_left: float = 0.0
    deadzone_right: float = 0.0
```

**配置改进总结**：
- `device_path` 从必填变为可选（None 时使用默认设备）
- 新增 12 个轴翻转开关（可在 YAML 中配置，无需改代码）
- 新增平移/旋转独立缩放系数
- 新增死区阈值
- 双设备版本所有参数都是左右独立的

---

## 4. 轴映射与信号处理

### 旧版

轴映射和符号翻转**硬编码在读取线程中**：

```python
# 旧版 _read_spacemouse() 中的速度模式映射
reading = SpacemouseReading(
    action=np.array([
        state.x, state.y, state.z,            # 平移
        -state.pitch, state.roll, -state.yaw,  # 旋转（pitch/yaw 取反）
        state.buttons[0], state.buttons[1]
    ], dtype=np.float64),
    timestamp=read_time
)
```

- 符号翻转在**读取时**完成，存入 buffer 的已经是处理后的值
- 使用 `float64` 精度
- 如需更改轴方向，必须**修改代码**

### 新版

读取线程存储**原始值**，轴翻转/缩放/死区在 `get_action()` 中**按配置处理**：

```python
# 新版 _reader_loop() - 存储原始值
vx = float(state.x); vy = float(state.y); vz = float(state.z)
ox = float(state.pitch); oy = float(state.roll); oz = float(state.yaw)
vec = np.array([vx, vy, vz, ox, oy, oz, b0, b1], dtype=np.float32)

# 新版 get_action() - 按配置处理
def get_action(self):
    reading = self._latest_reading()
    vec = reading.action
    # 1. 死区过滤
    # 2. 按配置翻转各轴（invert_vx, invert_ox 等）
    # 3. 按配置缩放（translation_scale, rotation_scale）
    return {"vx": ..., "vy": ..., ...}  # 命名字典
```

- 使用 `float32` 精度（与 PyTorch 一致）
- 翻转/缩放通过配置控制，**无需改代码**
- 原始值与处理逻辑**解耦**

---

## 5. 返回值格式对比

### 旧版

```python
# read() 返回 np.ndarray，调用者需要记住索引含义
action = spacemouse.read()
# action[0]=vx, action[1]=vy, ..., action[6]=button0, action[7]=button1
```

### 新版

```python
# get_action() 返回命名字典，自文档化
action = spacemouse.get_action()
# {'vx': 0.1, 'vy': -0.02, 'vz': 0.0, 'ox': 0.0, 'oy': 0.0, 'oz': 0.0, 'b1': 0.0, 'b2': 1.0}

# 双设备版
action = bi_spacemouse.get_action()
# {'left_vx': ..., 'left_vy': ..., ..., 'right_vx': ..., 'right_vy': ..., ...}
```

**改进**：命名键值对更易读、不易出错，且与 LeRobot processor 管道兼容。

---

## 6. 功能对比总结

| 功能 | 旧版 | 新版 spacemouse | 新版 bi_spacemouse |
|------|------|-----------------|-------------------|
| 单设备支持 | ✅ | ✅ | — |
| 双设备（双手）支持 | ❌ | — | ✅ |
| 继承 Teleoperator 基类 | ❌ | ✅ | ✅ |
| Draccus 配置注册 | ✅ (OperatorConfig) | ✅ (TeleoperatorConfig) | ✅ (TeleoperatorConfig) |
| 轴翻转配置化 | ❌ (硬编码) | ✅ (6 个 bool) | ✅ (12 个 bool) |
| 平移/旋转独立缩放 | ❌ | ✅ | ✅ |
| 死区 | ❌ | ✅ | ✅ |
| 延迟导入 pyspacemouse | ❌ | ✅ | ✅ |
| 标准错误类 | ❌ | ✅ | ✅ |
| action_features 声明 | ❌ | ✅ (8 维) | ✅ (16 维) |
| get_teleop_events() | ❌ | ✅ (干预检测) | ✅ (干预检测) |
| send_feedback() | ❌ | ✅ (空实现) | ✅ (空实现) |
| calibrate() | ❌ | ✅ (空实现) | ✅ (空实现) |
| 返回命名字典 | ❌ (np.ndarray) | ✅ (dict) | ✅ (dict) |
| 性能跟踪 (延迟打印) | ✅ (debug 模式) | ❌ | ❌ |
| read_with_info() 延迟信息 | ✅ | ❌ | ❌ |
| 高精度定时 | ✅ (precise_sleep_simple) | ❌ (time.sleep) | ❌ (time.sleep) |
| 独立调试工具 | ❌ | ✅ (utils_spacemouse.py) | ✅ (utils_bi_spacemouse.py) |
| buffer_size 可配置 | ✅ | ❌ (固定 1) | ❌ (固定 1) |

---

## 7. 使用方式对比

### 旧版使用

```python
from lerobot.common.robot_devices.operators.configs_operators import SpacemouseConfig
from lerobot.common.robot_devices.operators.spacemouse import SpacemouseOperator

config = SpacemouseConfig(device_path="/dev/hidraw5", fps=100)
sm = SpacemouseOperator(config)
sm.connect()

action = sm.read()           # np.ndarray shape (8,)
action, latency = sm.read_with_info()

sm.disconnect()
```

### 新版使用（单设备）

```python
from lerobot.teleoperators.spacemouse import SpacemouseConfig, SpacemouseTeleop

config = SpacemouseConfig(
    device_path="/dev/hidraw5",
    fps=100,
    translation_scale=1.5,
    invert_vx=True,
    deadzone=0.02,
)
sm = SpacemouseTeleop(config)
sm.connect()

action = sm.get_action()     # dict: {'vx': ..., 'vy': ..., ...}
events = sm.get_teleop_events()  # dict: {'is_intervention': True/False, ...}

sm.disconnect()
```

### 新版使用（双设备）

```python
from lerobot.teleoperators.bi_spacemouse import BiSpacemouseConfig, BiSpacemouseTeleop

config = BiSpacemouseConfig(
    left_device_path="/dev/hidraw5",
    right_device_path="/dev/hidraw6",
    fps=100,
    translation_scale_left=1.5,
    translation_scale_right=1.2,
    deadzone_left=0.02,
    deadzone_right=0.02,
)
bsm = BiSpacemouseTeleop(config)
bsm.connect()

action = bsm.get_action()   # dict: {'left_vx': ..., 'right_vx': ..., ...}

bsm.disconnect()
```

### 新版命令行调试工具

```bash
# 单设备
python -m lerobot.teleoperators.spacemouse.utils_spacemouse \
    --device_path /dev/hidraw5 --fps 100 --duration 10 --deadzone 0.02

# 双设备
python -m lerobot.teleoperators.bi_spacemouse.utils_bi_spacemouse \
    --left_device_path /dev/hidraw5 --right_device_path /dev/hidraw6 \
    --fps 100 --duration 10
```

---

## 8. 旧版中保留但新版中移除的功能

以下旧版功能在新版中**不再存在**，如需要可考虑后续补充：

1. **`read_with_info()` 方法**：返回延迟信息。新版没有直接暴露延迟数据。
2. **`debug` 模式**：旧版可在构造时传入 `debug=True`，自动打印 FPS 和延迟统计。新版需使用 `utils_*.py` 工具脚本。
3. **`precise_sleep_simple()`**：旧版使用自定义高精度 sleep 函数，新版使用标准 `time.sleep()`。
4. **可配置 `buffer_size`**：旧版可设置缓冲区大小（`deque(maxlen=buffer_size)`），新版固定为 1。
5. **性能统计**：旧版内置了 `read_count`、`total_latency` 等累计统计变量，新版无此功能。

---

## 9. 总结

新版 SpaceMouse 实现是对旧版的**全面重构**，主要改进包括：

1. **标准化**：遵循 LeRobot `Teleoperator` 基类接口，与框架其他遥操作器（Quest、Phone、Keyboard 等）保持一致的 API。
2. **可配置性**：轴翻转、缩放、死区全部通过配置项控制，无需修改代码即可适配不同机器人。
3. **双手支持**：新增 `BiSpacemouseTeleop`，支持两台 SpaceMouse 设备分别控制左右手。
4. **健壮性**：延迟导入、标准错误类、更安全的线程管理。
5. **工具链**：提供独立的命令行调试脚本，方便快速验证设备连接。

代价是移除了旧版的一些调试便利功能（延迟统计、debug 模式、高精度定时），但这些可在需要时通过外部工具或后续扩展补回。
