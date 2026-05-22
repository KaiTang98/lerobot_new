---
name: 项目复盘与重启路径
overview: 先恢复现有 Quest→Denso 遥操作与录制闭环，再在不影响采集训练主线的前提下，新增“Denso双臂+双Robotiq夹爪”的组合机器人实现（采用你选择的 Linux 分开控制方案）。
todos:
  - id: a1-quest-denso-smoke
    content: 恢复并验证 Quest→Denso 标准遥操作与录制闭环（无 mesh）
    status: pending
  - id: a2-ops-doc
    content: 补充重启 quickstart 到 README_new.md（连接检查、录制命令、常见故障）
    status: pending
  - id: b1-new-robot-scaffold
    content: 新建 denso_bimanual_robotiq 机器人目录与配置类，组合 Denso + 双 Robotiq driver
    status: pending
  - id: b2-register-and-tests
    content: 更新 robots 导出、available_robots 与 tests/test_available.py
    status: pending
  - id: c1-processor-mapping
    content: 实现 Quest 按钮到 left/right gripper 的动作映射 step 并接入 processor factory
    status: pending
  - id: d1-training-smoke
    content: 基于新 schema 数据集跑最小训练闭环（ACT优先）
    status: pending
  - id: d2-mesh-reentry
    content: 回到 mesh_detection，先修点云预处理与训练分布对齐问题
    status: pending
isProject: false
---

# 项目当前进度与重启开发计划

## 你离开后项目进度（已完成项）

根据 [`/home/ktang/ws/lerobot_new/copilot/dev-plan.md`](/home/ktang/ws/lerobot_new/copilot/dev-plan.md)，当前计划里 **步骤 1-5 全部已完成，TODO 为空**，重点包括：

- 已完成项目级架构文档与命令文档整理：[`/home/ktang/ws/lerobot_new/copilot/architecture.md`](/home/ktang/ws/lerobot_new/copilot/architecture.md)、`README_new.md`。
- 已完成 Denso 新旧实现对比文档：[`/home/ktang/ws/lerobot_new/reference/denso/DENSO_OLD_VS_NEW_COMPARISON.md`](/home/ktang/ws/lerobot_new/reference/denso/DENSO_OLD_VS_NEW_COMPARISON.md)。
- 已具备 Quest→Denso 的完整处理链（processor 工厂已接线）：[`/home/ktang/ws/lerobot_new/src/lerobot/processor/factory.py`](/home/ktang/ws/lerobot_new/src/lerobot/processor/factory.py)。
- 已有标准录制配置（不带 mesh）：[`/home/ktang/ws/lerobot_new/configs/denso_deltapose_force_standard.yaml`](/home/ktang/ws/lerobot_new/configs/denso_deltapose_force_standard.yaml)。
- `mesh_detection` 独立系统可运行，但仍有关键技术债（Mesh 预测偏差）：[`/home/ktang/ws/lerobot_new/mesh_detection/CURRENT_PIPELINE.md`](/home/ktang/ws/lerobot_new/mesh_detection/CURRENT_PIPELINE.md)。

## 现状判断（与你的记忆对齐）

- 你记忆中的两条主线都还在：
  - Quest 控制 Denso：可用，且在 `lerobot-record` 中已有流水线接入。
  - `mesh_detection`：独立流水线已经跑通，但预测质量问题待修（输入点云预处理分布不匹配）。
- 新需求「Denso 双臂 + 每臂一个 Robotiq 夹爪」尚未形成组合机器人实现；当前仅有独立 Robotiq 机器人类：
  - [`/home/ktang/ws/lerobot_new/src/lerobot/robots/robotiq/robotiq.py`](/home/ktang/ws/lerobot_new/src/lerobot/robots/robotiq/robotiq.py)
  - [`/home/ktang/ws/lerobot_new/src/lerobot/robots/robotiq/config_robotiq.py`](/home/ktang/ws/lerobot_new/src/lerobot/robots/robotiq/config_robotiq.py)

## 你已确认的实施策略

- **夹爪集成方式**：`linux-split`（Denso 继续走 TCP，双 Robotiq 本地驱动，在新 robot 中组合）。
- **阶段优先级**：`teleop-first`（先恢复 Quest→Denso 稳定遥操作/录制）。

## 分阶段执行计划

### 阶段 A（先恢复）：Quest → Denso 稳定遥操作与录制闭环

目标：在不引入 mesh、不改 robot 抽象的前提下，恢复你能直接开干的数据采集路径。

- 核对并运行标准配置路径：[`/home/ktang/ws/lerobot_new/configs/denso_deltapose_force_standard.yaml`](/home/ktang/ws/lerobot_new/configs/denso_deltapose_force_standard.yaml)。
- 重点验证链路：
  - Quest 连接：[`/home/ktang/ws/lerobot_new/src/lerobot/teleoperators/quest_haptics/config_quest_haptics.py`](/home/ktang/ws/lerobot_new/src/lerobot/teleoperators/quest_haptics/config_quest_haptics.py)
  - Processor 选择：[`/home/ktang/ws/lerobot_new/src/lerobot/processor/factory.py`](/home/ktang/ws/lerobot_new/src/lerobot/processor/factory.py)
  - 录制主循环：[`/home/ktang/ws/lerobot_new/src/lerobot/scripts/lerobot_record.py`](/home/ktang/ws/lerobot_new/src/lerobot/scripts/lerobot_record.py)
- 产出：
  - 一份可复现“开机检查 + 录制命令”的 quickstart（写入 `README_new.md`）。
  - 至少 1 个短 episode 的本地数据样本用于 smoke 验证。

### 阶段 B（新增核心）：实现 `denso_bimanual_robotiq` 组合机器人

目标：新增一个机器人目录，统一暴露双臂 + 双夹爪动作/观测接口，兼容现有 `lerobot-record`。

- 新增目录（建议）：`/home/ktang/ws/lerobot_new/src/lerobot/robots/denso_bimanual_robotiq/`
- 关键文件：
  - `config_denso_bimanual_robotiq.py`
  - `denso_bimanual_robotiq.py`
  - `__init__.py`
- 组合逻辑：
  - Denso：复用 `denso_deltapose_force` TCP 客户端能力。
  - Robotiq：实例化两个本地 gripper driver（left/right），动作 key 分离（如 `left_gripper`,`right_gripper`）。
- 注册与可用性：
  - 更新 robots 导出入口：[`/home/ktang/ws/lerobot_new/src/lerobot/robots/__init__.py`](/home/ktang/ws/lerobot_new/src/lerobot/robots/__init__.py)
  - 更新可用列表：[`/home/ktang/ws/lerobot_new/src/lerobot/__init__.py`](/home/ktang/ws/lerobot_new/src/lerobot/__init__.py)
  - 更新可用性测试：`tests/test_available.py`
- 配套配置：新增一个不带 mesh 的 YAML（先最小可录制）。

### 阶段 C（映射升级）：Quest 动作扩展到夹爪控制

目标：在不破坏现有 DeltaPose 行为的情况下，把 Quest 按钮映射到左右夹爪开合。

- 新增或扩展 processor step（建议独立 step，避免耦合到现有 denso step）。
- 在 `processor/factory.py` 增加新机器人 + `bi_quest_haptics` 的分支组合。
- 验证项：
  - 双臂位姿控制与双夹爪动作互不干扰。
  - 数据集 action schema 稳定（字段固定、类型固定）。

### 阶段 D（训练与 mesh 逐步回归）

目标：先跑通 LeRobot dataset 训练小闭环，再逐步重新打开 mesh 相关模块。

- 用阶段 A/B 采集的数据做最小训练 smoke（ACT 优先）。
- 确认训练/评估命令可复现后，再回到 mesh 主线：
  - 优先解决 `mesh_detection` 当前文档中的“点云预处理分布偏移”问题。

## 里程碑顺序（你的重启路径）

```mermaid
flowchart LR
  phaseA[RecoverQuestToDenso] --> phaseB[AddDensoBimanualRobotiq]
  phaseB --> phaseC[QuestMapWithGrippers]
  phaseC --> phaseD[DatasetTrainThenMesh]
```

## 风险与控制点

- Linux 分离控制引入两类实时链路（TCP + 本地串口/驱动），要先定义主循环优先级与容错（夹爪异常不应阻塞双臂控制）。
- 新机器人 action/observation 字段一旦写入 dataset，应尽量保持后向兼容，避免后续训练脚本频繁改 schema。
- `mesh_detection` 先维持独立，不与 `src/lerobot/` 互相 import（遵守当前架构边界）。