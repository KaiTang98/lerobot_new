# Denso Manipulator: 旧版与新版实现对比

本文对比：
- 旧版实现：[denso_manipulator.py](denso_manipulator.py)
- 新版实现：
  - [src/lerobot/robots/denso_deltapose/denso_deltapose.py](../../src/lerobot/robots/denso_deltapose/denso_deltapose.py)
  - [src/lerobot/robots/denso_deltapose_force/denso_deltapose_force.py](../../src/lerobot/robots/denso_deltapose_force/denso_deltapose_force.py)
  - [src/lerobot/robots/denso_windows/denso_windows.py](../../src/lerobot/robots/denso_windows/denso_windows.py)

## 1. 总体架构差异

### 旧版（单体）
- 以 `DensoManipulator` 单类承载全部职责：
  - 机器人 TCP 通信
  - 遥操作设备读取（spacemouse/operators）
  - 相机读取
  - 录制数据拼装
  - 推理动作下发
  - mesh 可视化相关缓存
- 典型调用以 `teleop_step()` / `capture_observation()` 驱动，强耦合于旧工程的 `common.robot_devices.*` 体系。

### 新版（分层 + 可组合）
- 按机器人类型拆为 3 个明确实现：
  - `DensoWindows`：兼容 Windows 代理控制语义
  - `DensoDeltaPose`：DeltaPose 基础版本
  - `DensoDeltaPoseForce`：DeltaPose + 力反馈扩展
- 遵循 LeRobot `Robot` 抽象，机器人本体只负责：
  - `connect/get_observation/send_action/disconnect`
  - Feature schema 描述
- 遥操作映射、融合逻辑、MeshGAT 流程下沉到 `processor` 管线，职责清晰。

## 2. 配置与注册机制

### 旧版
- 配置依赖旧命名空间 `lerobot.common.robot_devices.*`。
- 单一机器人类型，扩展依赖修改主类。

### 新版
- 通过 dataclass 配置注册：
  - `denso_windows`
  - `denso_deltapose`
  - `denso_deltapose_force`
- `denso_deltapose_force` 配置内建 MeshGAT 参数校验（checkpoint/config/sam2 prompt/camera key/depth 能力）。
- 新增类型无需改单体主类，可沿 `RobotConfig.register_subclass` 扩展。

## 3. 观测数据（Observation）差异

### 旧版
- 录制侧常用 `observation.state`（拼接状态向量），并可附加：
  - `observation.mesh.pose`
  - `observation.mesh.desired`
  - 顶部相机 RGB/depth/seg_depth/mesh_tracking
- mesh 相关张量和可视化字段直接耦合在机器人类内。

### 新版
- 以命名标量字段输出 Denso 状态（A/B 的关节、笛卡尔、FT、task）。
- `DensoDeltaPose` / `DensoDeltaPoseForce` 会在观测里注入 `_last_remote_action`（desPos/desVel/desVelPure/desFT），供处理器融合动作；随后由 `DensoDeltaPoseStripRemoteActionStep` 剥离，避免污染最终数据集。
- `DensoDeltaPoseForce` 针对深度相机输出 `camera_key` 和 `camera_key_depth` 双键，便于后续点云与 MeshGAT。
- `DensoWindows` 可选输出 `OBS_STATE` 扁平向量（`include_flat_obs_state`）。

## 4. 动作语义（Action）差异

### 旧版
- 遥操作直接读取双 spacemouse（`sm_A/sm_B`）并下发。
- 推理动作 `send_action(action)` 约定强（按固定索引解包数组）。
- teleop 与 infer 两种 payload 格式都在同一个类中硬编码。

### 新版
- `send_action` 接收结构化字典字段（如 `deltapose_l_x`, `start_A`, `button_A_1`）。
- `is_infer` 明确区分推理与遥操作逻辑，包含独立裁剪范围：
  - infer：更保守
  - teleop：更宽容并附带按钮/开始结束信号
- `DensoDeltaPoseForce` 增加按钮字段（A/B 各 2）并打平为 `ACTION` 向量回传，兼容数据集记录。

## 5. 通信与可靠性差异

### 旧版
- 后台线程 + 队列缓存状态，基本可用。
- 连接重试无上限，可能在异常网络下无限等待。

### 新版
- 统一采用后台 reader 线程 + 非阻塞 socket + JSON line 协议。
- `DensoDeltaPoseForce` 增加 30 秒连接超时与清晰错误提示，降低“静默卡死”风险。
- `disconnect()` 逻辑更完整：停止 reader、shutdown socket、回收相机连接。

## 6. Mesh / 点云能力差异

### 旧版
- mesh 处理逻辑嵌在机器人类里（含 `desMesh`、分割深度等），与硬件 I/O 强耦合。

### 新版
- MeshGAT 能力从机器人类解耦到 `processor`：
  - `FabricPointCloudProcessorStep`：RGB-D + SAM2 -> 点云
  - `MeshGATObservationProcessorStep`：点云 -> 网格顶点
- 通过 `make_teleop_robot_processors()` 自动按配置拼接流程。
- 开关式启用：`enable_meshgat=True` 即可注入完整观测增强链路。

## 7. 遥操作链路差异

### 旧版
- 遥操作读取、转换、下发都在机器人主循环中完成。

### 新版
- 机器人类只处理底层发包/收包。
- Quest 3 到 Denso 的动作映射由专用处理步骤完成：
  - `QuestHapticsDensoWindowsRobotActionStep`
  - `QuestHapticsDensoDeltaPoseRobotActionStep`
  - `QuestHapticsDensoDeltaPoseForceRobotActionStep`
- `DensoDeltaPoseTeleopFusionStep` 负责融合观测中的 intime 字段，动作链路可复用可测试。

## 8. 迁移结论

- 旧版是“功能集中、迭代快”的实验型实现；新版是“模块化、可维护、可扩展”的工程化实现。
- 对于布料任务与 MeshGAT，建议优先使用 `denso_deltapose_force` + processor 工厂组合，而不是在机器人类里继续堆叠感知逻辑。
- 如果需要兼容老策略/老数据，可先启用 `DensoWindows(include_flat_obs_state=True)` 作为过渡，再逐步迁移到 DeltaPose/Force schema。

## 9. 快速映射表

| 维度 | 旧版 `DensoManipulator` | 新版 Denso 系列 |
|---|---|---|
| 架构形态 | 单类聚合 | 按类型拆分 + processor 组合 |
| 遥操作输入 | 内置 operators/spacemouse | Teleoperator + ProcessorStep |
| 动作表示 | 索引数组为主 | 命名字段字典 + ACTION 向量 |
| 观测表示 | `observation.state` 主导 | 命名标量 + 相机键 + 可选 OBS_STATE |
| MeshGAT 集成 | 机器人类内耦合 | 处理器流水线解耦 |
| 连接容错 | 重试但无全局超时 | force 版含 30s 超时与错误提示 |
| 可扩展性 | 改动易牵一发而动全身 | 新增功能可在 config/processor 层扩展 |
| 可测试性 | 主循环耦合较强 | 分层后更易单测与替换 |
