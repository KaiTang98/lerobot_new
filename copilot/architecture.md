# 项目功能架构文档

> 本文件是 AI 开发助手的上下文输入文档，详细描述了整个项目的功能架构、模块关系、数据流和代码规范。

---

## 1. 系统概览

本项目基于 HuggingFace LeRobot 框架，扩展为面向**布料操作**的机器人学习系统。系统支持：
- **遥操作数据采集**：通过 Quest 3 VR 手柄控制 Denso 工业臂，录制操作数据集
- **布料感知**：实时 SAM2 分割 + 点云投影 + MeshGAT 网格预测
- **模仿学习训练**：基于采集数据训练策略模型（ACT, Diffusion 等）
- **策略推理部署**：加载训练好的模型，自主执行布料操作任务

### 系统架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        用户层 (CLI Scripts)                         │
│  lerobot-record  lerobot-train  lerobot-eval  lerobot-teleoperate  │
└───────────┬─────────────┬──────────────┬──────────────┬────────────┘
            │             │              │              │
┌───────────▼─────────────▼──────────────▼──────────────▼────────────┐
│                     Processor Pipeline                              │
│  RobotObservation → EnvTransition → ProcessorSteps → EnvTransition │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐               │
│  │ FabricPCL    │ │ MeshGAT      │ │ Normalizer   │  ...          │
│  │ Processor    │ │ Processor    │ │ Processor    │               │
│  └──────────────┘ └──────────────┘ └──────────────┘               │
└───────────┬─────────────┬──────────────┬──────────────┬────────────┘
            │             │              │              │
┌───────────▼─────────────▼──────────────▼──────────────▼────────────┐
│                        核心模块层                                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │ Robots   │ │ Cameras  │ │ Teleop   │ │ Policies │ │ Datasets │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ │
└───────────┬─────────────┬──────────────┬──────────────┬────────────┘
            │             │              │              │
┌───────────▼─────────────▼──────────────▼──────────────▼────────────┐
│                      外部依赖层                                      │
│  PyTorch  HuggingFace  SAM2(external/)  MeshGAT(external/)  placo │
└────────────────────────────────────────────────────────────────────┘
```

---

## 2. 目录结构与模块职责

### 2.1 `src/lerobot/` — 主代码库

| 子目录 | 职责 | 关键文件 |
|--------|------|----------|
| `robots/` | 机器人硬件抽象层，每种机器人一个子目录 | `robot.py`(基类), `config.py`(配置基类) |
| `cameras/` | 相机抽象层，支持 OpenCV 和 RealSense | `camera.py`(基类), `realsense/`, `opencv/` |
| `teleoperators/` | 遥操作设备抽象层 | `teleoperator.py`(基类), `quest_haptics/`, `spacemouse/` |
| `processor/` | 数据处理流水线，核心抽象 | `pipeline.py`, `factory.py`, 各种 `*_processor.py` |
| `policies/` | 策略模型（ACT, Diffusion, TDMPC, VQ-BeT 等） | `factory.py`, `pretrained.py`, 各策略子目录 |
| `datasets/` | LeRobotDataset 数据集管理 | `lerobot_dataset.py`, `factory.py`, `utils.py` |
| `configs/` | 配置数据类和解析器 | `types.py`, `train.py`, `eval.py`, `parser.py` |
| `scripts/` | CLI 入口脚本 | `lerobot_train.py`, `lerobot_record.py`, `lerobot_eval.py` 等 |
| `model/` | 通用模型工具 | `kinematics.py`(正/逆运动学) |
| `envs/` | Gymnasium 仿真环境 | `factory.py`, `configs.py` |
| `optim/` | 优化器和学习率调度器 | `factory.py`, `optimizers.py`, `schedulers.py` |
| `utils/` | 通用工具函数 | `control_utils.py`, `train_utils.py`, `constants.py` |
| `async_inference/` | 异步推理（gRPC 服务） | `policy_server.py`, `robot_client.py` |
| `transport/` | gRPC 通信协议 | `services.proto`, `services_pb2.py` |

### 2.2 `mesh_detection/` — 独立 Mesh 检测系统

独立于 LeRobot 框架的实时布料检测系统，用于开发测试。

| 文件 | 职责 |
|------|------|
| `main.py` | 主循环，模块编排，配置管理 |
| `camera_manager.py` | RealSense 相机封装，异步 RGB-D 采集 |
| `mesh_pipeline.py` | 核心流水线：SAM2 分割 → 点云投影 → 世界坐标变换 → MeshGAT 推理 |
| `fabric_detector.py` | 智能布料检测（深度过滤、颜色过滤、静态掩码） |
| `visualizer.py` | 2D/3D 可视化（OpenCV + Open3D） |
| `config.yaml` | 系统配置文件 |
| `create_static_mask.py` | 静态遮罩生成工具 |

### 2.3 `external/` — Git 子模块

| 子模块 | 说明 | API 封装 |
|--------|------|----------|
| `sam2/` | Meta Segment Anything 2 | `external/sam2_api.py` — `SAM2CameraRunner` 类 |
| `mesh_gat/` | 自研 MeshGAT 网格预测模型 | `external/mesh_gat/api.py` — `load_meshgat_model()` |

**重要**：不直接修改子模块内部代码，通过 API 封装文件调用。

### 2.4 `configs/` — 录制/训练配置

| 文件 | 用途 |
|------|------|
| `denso_deltapose_force_meshgat.yaml` | 启用 MeshGAT 的布料操作录制配置 |
| `denso_deltapose_force_standard.yaml` | 标准录制配置（无 MeshGAT） |

---

## 3. 核心模块详述

### 3.1 Robots 模块 (`src/lerobot/robots/`)

**基类**: `Robot` (`robot.py`)
- 抽象方法: `connect()`, `disconnect()`, `get_observation()`, `send_action()`, `calibrate()`
- 属性: `observation_features`, `action_features`, `is_connected`

**配置基类**: `RobotConfig` (`config.py`)
- 使用 `@RobotConfig.register_subclass("type_name")` 装饰器注册子类
- 支持通过 Draccus 从 YAML/CLI 解析

**本项目自定义机器人**:

| 类 | type | 说明 |
|----|------|------|
| `DensoDeltaPoseForce` | `denso_deltapose_force` | Denso 双臂，DeltaPose + 力反馈，TCP 连接 Windows 控制器 |
| `DensoDeltaPose` | `denso_deltapose` | Denso 双臂，DeltaPose（无力反馈） |
| `DensoWindows` | `denso_windows` | Denso 双臂，Windows 直连模式 |

**DensoDeltaPoseForce 数据流**:
```
Windows Server (Denso控制器)
    ↕ TCP JSON (r_state_A/B, r_action_A/B)
Linux Client (DensoDeltaPoseForce)
    → get_observation(): 51个状态标量 + 相机帧(RGB/Depth)
    ← send_action(): 12个DeltaPose + 按钮/标志位
```

**观测特征** (51 个标量):
- 每臂: 6关节位置 + 6关节速度 + 6笛卡尔位姿 + 6力/力矩 + 1任务状态 = 25
- 双臂 A+B: 25×2 + 1(curTask_B 单独) = 51

**动作特征** (68 维):
- Quest 遥操作: 12 (左右各6 DeltaPose) + 4 (start/end 标志) + 4 (按钮)
- Intime 反馈: 48 (左右各24: desPos/desVel/desVelPure/desFT)

### 3.2 Cameras 模块 (`src/lerobot/cameras/`)

**基类**: `Camera` (`camera.py`)
- 方法: `connect()`, `disconnect()`, `read()`, `async_read()`

**RealSense 扩展** (`realsense/camera_realsense.py`):
- `async_read()`: 返回 RGB 图像 `(H, W, 3) uint8`
- `async_read_both()`: 返回 `{"color": (H, W, 3), "depth": (H, W) uint16}`
- 配置 `use_depth: true` 启用深度流
- `depth_scale`: 深度单位到米的转换因子（L515 默认 0.00025）
- `camera_intrinsics`: 连接后自动获取的内参矩阵

### 3.3 Teleoperators 模块 (`src/lerobot/teleoperators/`)

**基类**: `Teleoperator` (`teleoperator.py`)
- 方法: `connect()`, `get_action()`, `send_feedback()`, `disconnect()`

**本项目使用**: `BiQuestHapticsTeleop` (`quest_haptics/`)
- 连接 Meta Quest 3 VR 手柄
- `get_action()`: 返回左右手位姿（位置+四元数旋转）和按钮状态
- `send_feedback()`: 发送触觉反馈给 VR 手柄
- type: `bi_quest_haptics`

### 3.4 Processor 模块 (`src/lerobot/processor/`) ⭐ 核心

Processor 是连接硬件层和模型层的核心抽象，负责数据格式转换和处理。

#### 3.4.1 核心抽象

**`EnvTransition`** (`core.py`): 统一数据载体
```python
EnvTransition = {
    "observation": dict[str, Any],  # 观测数据
    "action": PolicyAction | RobotAction,  # 动作数据
    "reward": float,
    "done": bool,
    "truncated": bool,
    "info": dict,
    "complementary_data": dict,
}
```

**`ProcessorStep`** (`pipeline.py`): 单步处理器基类
- `__call__(transition) → transition`: 处理数据
- `transform_features(features) → features`: 描述特征变换
- `get_config() → dict`: 序列化配置
- `state_dict() / load_state_dict()`: 状态持久化

**`DataProcessorPipeline`** (`pipeline.py`): 流水线容器
- 链式执行多个 ProcessorStep
- 支持 HuggingFace Hub 序列化/反序列化
- `save_pretrained()` / `from_pretrained()`

**`ProcessorStepRegistry`**: 步骤注册表
- `@ProcessorStepRegistry.register("name")` 装饰器注册
- 支持通过名称反序列化

#### 3.4.2 三条流水线

录制和推理时使用三条并行流水线：

| 流水线 | 输入 → 输出 | 用途 |
|--------|-------------|------|
| `robot_observation_processor` | `RobotObservation → RobotObservation` | 处理原始观测（添加点云、mesh 等） |
| `teleop_action_processor` | `(RobotAction, RobotObservation) → RobotAction` | 将遥操作原始动作转换为机器人动作 |
| `robot_action_processor` | `(RobotAction, RobotObservation) → RobotAction` | 最终动作处理（发送给机器人前） |

训练时使用另外两条流水线：

| 流水线 | 输入 → 输出 | 用途 |
|--------|-------------|------|
| `preprocessor` (PolicyProcessorPipeline) | `batch → batch` | 训练前预处理（归一化、设备转移等） |
| `postprocessor` (PolicyProcessorPipeline) | `PolicyAction → PolicyAction` | 推理后后处理（反归一化等） |

#### 3.4.3 本项目自定义 ProcessorStep

| 步骤 | 注册名 | 功能 |
|------|--------|------|
| `FabricPointCloudProcessorStep` | `fabric_pointcloud_processor` | SAM2 分割 → 深度投影 → 点云居中重采样 |
| `MeshGATObservationProcessorStep` | `meshgat_observation_processor` | 输入点云 → MeshGAT 推理 → 输出网格顶点 |
| `DensoDeltaPoseStripRemoteActionStep` | — | 从观测中移除 `_last_remote_action` 内部字段 |
| `DensoDeltaPoseTeleopFusionStep` | — | 合并遥操作动作与观测中的 intime 字段 |
| `QuestHapticsDensoDeltaPoseForceRobotActionStep` | — | Quest 手柄动作 → DeltaPose 动作转换 |

#### 3.4.4 工厂函数 (`factory.py`)

`make_teleop_robot_processors(robotConfig, teleopConfig)` 是核心工厂函数：
- 根据机器人类型和遥操作器类型自动选择正确的三条流水线组合
- 如果 `enable_meshgat=True`，自动集成 SAM2 + FabricPointCloud + MeshGAT 步骤

### 3.5 Policies 模块 (`src/lerobot/policies/`)

**基类**: `PreTrainedPolicy` (`pretrained.py`)
- 继承 `nn.Module` + `HubMixin`
- 核心方法: `forward(batch)`, `select_action(batch)`, `predict_action_chunk(batch)`

**策略工厂** (`factory.py`):
- `make_policy(cfg, ds_meta)`: 根据配置创建策略模型
- `make_pre_post_processors(policy_cfg, ...)`: 创建训练/推理用的前后处理流水线

**支持的策略**:
| 策略 | 名称 | 特点 |
|------|------|------|
| ACT | `act` | Action Chunking with Transformers |
| Diffusion | `diffusion` | 扩散策略 |
| TDMPC | `tdmpc` | 基于模型的在线规划 |
| VQ-BeT | `vqbet` | 向量量化行为 Transformer |
| SAC | `sac` | 强化学习（Soft Actor-Critic） |
| SmolVLA | `smolvla` | 视觉语言动作模型 |
| Pi0/Pi05 | `pi0`/`pi05` | 基于 Transformer 的策略 |

### 3.6 Datasets 模块 (`src/lerobot/datasets/`)

**核心类**: `LeRobotDataset` (`lerobot_dataset.py`)
- 支持本地和 HuggingFace Hub 存储
- Parquet 格式存储标量/向量数据
- MP4 格式存储视频数据
- 支持 `delta_timestamps` 时序查询

**数据特征类型** (`configs/types.py`):
```python
class FeatureType(str, Enum):
    STATE = "STATE"      # 标量状态（关节角、力等）
    VISUAL = "VISUAL"    # 视觉数据（RGB图像）
    ACTION = "ACTION"    # 动作数据
    PCL = "PCL"          # 点云 (N, 3) float32 ← 本项目新增
    MESH = "MESH"        # 网格顶点 (N, 3) float32 ← 本项目新增
```

### 3.7 Scripts 模块 (`src/lerobot/scripts/`)

CLI 入口脚本，通过 `pyproject.toml` 注册为命令行工具：

| 命令 | 脚本 | 功能 |
|------|------|------|
| `lerobot-train` | `lerobot_train.py` | 训练策略模型 |
| `lerobot-eval` | `lerobot_eval.py` | 评估策略模型 |
| `lerobot-record` | `lerobot_record.py` | 录制数据集 |
| `lerobot-replay` | `lerobot_replay.py` | 回放数据集动作 |
| `lerobot-teleoperate` | `lerobot_teleoperate.py` | 遥操作（不录制） |
| `lerobot-dataset-viz` | `lerobot_dataset_viz.py` | 数据集可视化（rerun） |
| `lerobot-calibrate` | `lerobot_calibrate.py` | 电机校准 |
| `lerobot-find-cameras` | `lerobot_find_cameras.py` | 查找可用相机 |
| `lerobot-find-port` | `lerobot_find_port.py` | 查找串口设备 |
| `lerobot-info` | `lerobot_info.py` | 系统信息 |

---

## 4. 数据流详述

### 4.1 录制流程 (lerobot-record)

```
                    ┌──────────────────────────────────┐
                    │           record_loop()           │
                    └──────────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────────┐
                    │    robot.get_observation()         │
                    │    → 51 标量 + RGB + Depth         │
                    └───────────────┬───────────────────┘
                                    │
                    ┌───────────────▼───────────────────┐
                    │ robot_observation_processor        │
                    │ Step1: StripRemoteAction           │
                    │ Step2: FabricPointCloud (可选)      │
                    │ Step3: MeshGAT (可选)              │
                    │ → 添加 pcl(1024,3) + mesh(N,3)    │
                    └───────────────┬───────────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
    ┌─────────▼─────────┐ ┌────────▼────────┐           │
    │ teleop.get_action()│ │ predict_action()│           │
    │ Quest VR → 原始动作 │ │ 策略推理        │           │
    └─────────┬─────────┘ └────────┬────────┘           │
              │                     │                     │
    ┌─────────▼─────────┐          │                     │
    │teleop_action_proc │          │                     │
    │Quest→DeltaPose转换 │          │                     │
    └─────────┬─────────┘          │                     │
              └──────────┬─────────┘                     │
                         │                               │
              ┌──────────▼──────────┐                    │
              │robot_action_processor│                    │
              └──────────┬──────────┘                    │
                         │                               │
              ┌──────────▼──────────┐                    │
              │ robot.send_action()  │                    │
              │ → TCP 发送到 Denso   │                    │
              └──────────┬──────────┘                    │
                         │                               │
              ┌──────────▼──────────┐                    │
              │ dataset.add_frame() │◄───────────────────┘
              │ 保存观测+动作到数据集│
              └─────────────────────┘
```

### 4.2 训练流程 (lerobot-train)

```
┌────────────────┐
│ TrainPipelineConfig │
└───────┬────────┘
        │
        ├─ make_dataset(cfg) → LeRobotDataset (含 stats)
        ├─ make_policy(cfg, ds_meta) → PreTrainedPolicy
        ├─ make_pre_post_processors(...) → preprocessor + postprocessor
        ├─ make_optimizer_and_scheduler(cfg, policy)
        │
        ▼
   Training Loop:
        batch = next(dataloader)
        batch = preprocessor(batch)       ← 归一化 + 设备转移
        loss, output = policy.forward(batch)
        accelerator.backward(loss)
        optimizer.step()
        │
        ├─ 每 eval_freq 步: eval_policy()
        ├─ 每 save_freq 步: save_checkpoint()
        └─ 每 log_freq 步: wandb/logging
```

### 4.3 布料感知流水线

```
RealSense RGB-D
    │
    ▼
┌─────────────────────────────────────────────┐
│ FabricPointCloudProcessorStep               │
│                                             │
│ 1. SAM2 分割: RGB → mask (H,W) bool        │
│ 2. 深度投影: depth × mask → 3D点 (N,3)     │
│    x = (u - cx) × z / fx                   │
│    y = (v - cy) × z / fy                   │
│ 3. 居中: points -= mean                    │
│ 4. 重采样: N → 1024 (random 或 FPS)        │
│                                             │
│ 输出: observation["pcl"] = (1024, 3) float32│
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│ MeshGATObservationProcessorStep             │
│                                             │
│ 1. 加载 MeshGAT 模型 (懒加载)              │
│ 2. 输入: pcl (1, 1024, 3) torch tensor     │
│ 3. 推理: model({"points": tensor})          │
│ 4. 输出: vertices (V, 3) numpy             │
│                                             │
│ 输出: observation["mesh_vertices"] = (V, 3) │
└─────────────────────────────────────────────┘
```

---

## 5. 配置系统

### 5.1 Draccus 配置

LeRobot 使用 Draccus 将数据类（dataclass）作为配置，支持：
- YAML 文件加载
- CLI 参数覆盖
- 嵌套配置

**核心配置类**:
- `TrainPipelineConfig` (`configs/train.py`): 训练全配置
- `RecordConfig` (`scripts/lerobot_record.py`): 录制配置
- `RobotConfig` (`robots/config.py`): 机器人配置基类
- `TeleoperatorConfig` (`teleoperators/config.py`): 遥操作器配置基类

### 5.2 YAML 配置示例

```yaml
# configs/denso_deltapose_force_meshgat.yaml
robot:
  type: denso_deltapose_force
  enable_meshgat: true
  meshgat_camera_key: camera_l515
  meshgat_checkpoint_path: /path/to/meshgat.pt
  meshgat_config_path: /path/to/config.yaml
  sam2_checkpoint_path: external/sam2/checkpoints/sam2.1_hiera_tiny.pt
  sam2_initial_point: [320, 240]
  cameras:
    camera_l515:
      type: intelrealsense
      use_depth: true

teleop:
  type: bi_quest_haptics

dataset:
  repo_id: user/dataset_name
  single_task: "Fold the fabric"
  fps: 30
```

---

## 6. 注册机制与可用性列表

### 6.1 `src/lerobot/__init__.py`

维护全局可用性列表，新增任何模块都必须更新：
- `available_policies`: 策略列表
- `available_robots`: 机器人列表
- `available_cameras`: 相机列表
- `available_motors`: 电机列表
- `available_envs`: 环境列表

### 6.2 Robot/Teleoperator 注册

```python
@RobotConfig.register_subclass("denso_deltapose_force")
@dataclass
class DensoDeltaPoseForceConfig(RobotConfig):
    ...
```

### 6.3 ProcessorStep 注册

```python
@ProcessorStepRegistry.register("fabric_pointcloud_processor")
@dataclass
class FabricPointCloudProcessorStep(ObservationProcessorStep):
    ...
```

---

## 7. 代码规范与开发约定

### 7.1 通用规范

- **语言**: 代码和注释用英文，文档用中文
- **行宽**: 110 字符 (Ruff 配置)
- **Python**: 3.10+
- **类型注解**: 逐步启用 mypy，优先在 configs、envs、cameras、model 模块
- **格式化**: Ruff (E/W/F/I/B/C4/UP/SIM 规则)

### 7.2 模块化原则

- 按职责拆模块，禁止单体巨文件
- 接口先行，实现后补
- 一次只改一个模块
- 每次修改同步更新文档

### 7.3 开发流程

1. 阅读 `copilot/dev-plan.md` 了解当前进度
2. 每完成一步，更新 `dev-plan.md`（移到 TODO 前，加完成标记）
3. 如有新命令行用法，更新 `README_new.md`
4. 可自动化测试的内容合并到 `test.py`
5. 最小实现原则，有需求再增功能

### 7.4 文件修改规则

- `copilot/dev-plan.md`: 记录进度，TODO 前面是已完成项
- `README_new.md`: 记录命令行用法
- `.github/copilot-instructions.md`: AI 编码助手指南
- `external/`: 不修改子模块内部，可写 API 封装文件
- `mesh_detection/`: 独立测试系统，可独立修改

---

## 8. 外部依赖与子模块

### 8.1 核心依赖

| 包 | 版本 | 用途 |
|----|------|------|
| `torch` | ≥2.2 | 深度学习框架 |
| `datasets` | ≥4.0 | HuggingFace 数据集 |
| `huggingface-hub` | ≥0.34 | 模型/数据集 Hub |
| `accelerate` | ≥1.10 | 分布式训练 |
| `draccus` | 0.10.0 | 配置解析 |
| `gymnasium` | ≥1.1 | 仿真环境 |
| `rerun-sdk` | ≥0.24 | 数据可视化 |

### 8.2 可选依赖

| 标签 | 包 | 用途 |
|------|---|------|
| `intelrealsense` | pyrealsense2 | RealSense 相机 |
| `kinematics` | placo | 机器人运动学 |
| `aloha` | gym-aloha | ALOHA 仿真 |
| `pusht` | gym-pusht | PushT 仿真 |
| `smolvla` | transformers | SmolVLA 策略 |

### 8.3 Git 子模块

```bash
# 初始化子模块
git submodule update --init --recursive

# SAM2 安装
cd external/sam2 && pip install -e .

# MeshGAT 通过 api.py 调用，无需单独安装
```

---

## 9. 常见定位指南

| 需求 | 查看位置 |
|------|----------|
| 添加新机器人 | `src/lerobot/robots/` 新建子目录，注册 config |
| 添加新 Processor | `src/lerobot/processor/` 新建文件，注册到 Registry |
| 修改录制逻辑 | `src/lerobot/scripts/lerobot_record.py` → `record_loop()` |
| 修改训练逻辑 | `src/lerobot/scripts/lerobot_train.py` → `train()` |
| 修改数据集特征 | `src/lerobot/configs/types.py` → `FeatureType` |
| 修改 Processor 工厂 | `src/lerobot/processor/factory.py` |
| 调试布料检测 | `mesh_detection/main.py` 独立运行 |
| 查看数据流设计 | `docs/DATA_STRUCTURE_DESIGN.md` |
| 修改相机行为 | `src/lerobot/cameras/realsense/camera_realsense.py` |
| Quest 遥操作映射 | `src/lerobot/processor/quest_haptics_denso_*_robot_action_step.py` |
