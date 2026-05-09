# 基于Lerobot的布料操作开发

## 项目背景

本项目是基于 HuggingFace 的 [LeRobot](https://github.com/huggingface/lerobot) 机器人学习框架的定制分支，专注于**布料（fabric/cloth）操作任务**。项目核心目标是利用 Denso 工业机械臂配合力反馈传感器和 Quest 3 VR 手柄遥操作，实现对布料的精确操控（如折叠、抓取等），并在操作过程中实时感知布料的三维形变状态。

### 仓库结构与核心文件夹

| 文件夹 | 说明 |
|--------|------|
| `src/lerobot/` | **主代码库**，所有开发工作在此进行。包含 LeRobot 原始模块（datasets, policies, processor, robots, cameras, teleoperators, scripts 等）以及本项目新增的自定义模块。 |
| `mesh_detection/` | **独立测试系统**，用于开发和调试布料 mesh 检测流水线（RealSense → SAM2 分割 → 点云生成 → MeshGAT 网格预测 → 可视化）。该系统可独立运行，不依赖 LeRobot 框架。 |
| `external/` | **Git 子模块**目录，包含 `sam2/`（Meta 的 Segment Anything 2）和 `mesh_gat/`（自研图注意力网格预测模型）。不直接修改子模块内部代码，通过 API 封装文件（如 `external/sam2_api.py`）进行调用。 |
| `configs/` | 机器人录制/训练配置文件（YAML），如 `denso_deltapose_force_meshgat.yaml`（启用 MeshGAT 的布料操作配置）和 `denso_deltapose_force_standard.yaml`（标准录制配置）。 |
| `docs/` | 项目文档，包括 `DATA_STRUCTURE_DESIGN.md`（MeshGAT 集成的数据流设计）、`MESHGAT_FEATURE_NAMING_DESIGN.md` 等设计文档。 |
| `copilot/` | AI 开发助手相关文件，包含开发计划（本文件）、需求说明和架构文档。 |

### 本项目在 LeRobot 基础上的主要扩展

1. **Denso 机器人支持**：新增 `denso_deltapose`、`denso_deltapose_force`、`denso_windows` 三种机器人配置，通过 TCP 连接 Windows 端的 Denso 控制器，支持关节位置、末端位姿（DeltaPose）和力/力矩反馈。
2. **Quest 3 VR 遥操作**：集成 Meta Quest 3 VR 手柄作为遥操作器（teleoperator），支持触觉反馈（haptics），通过 `quest_haptics` 系列 processor 将 VR 手柄动作映射为机器人指令。
3. **布料感知流水线（SAM2 + PointCloud + MeshGAT）**：
   - `FabricPointCloudProcessorStep`：从 RGB-D 图像中通过 SAM2 分割布料区域，投影为三维点云，居中并重采样至固定大小（1024 点）。
   - `MeshGATObservationProcessorStep`：将点云输入 MeshGAT 图注意力网络，预测布料的三维网格顶点。
   - 新增 `FeatureType.PCL` 和 `FeatureType.MESH` 数据类型，支持在 LeRobot 数据集中存储三维几何数据。
4. **机器人运动学模块**：`src/lerobot/model/kinematics.py` 基于 placo 库实现正/逆运动学求解。
5. **独立 Mesh 检测系统**：`mesh_detection/` 提供完整的实时布料网格检测系统，包含相机管理、SAM2 追踪、自动布料检测、点云处理和 2D/3D 可视化。

### 技术栈

- **框架**: PyTorch 2.2+, HuggingFace (datasets, hub, accelerate)
- **机器人**: Denso 工业臂 + Intel RealSense L515 深度相机
- **遥操作**: Meta Quest 3 VR 手柄（触觉反馈）
- **视觉感知**: SAM2（布料分割）, MeshGAT（网格预测）
- **配置系统**: Draccus（数据类配置）+ YAML
- **训练**: 模仿学习（ACT, Diffusion, TDMPC, VQ-BeT 等策略）

---

## 步骤 1 [已完成 - 2026.03.18]

**深度阅读项目代码，完成项目背景描述**

仔细阅读了 `/docs/`、`/.github/`、`src/lerobot/`（尤其是 robots、teleoperators、cameras、configs、datasets、policies、processor 模块）、`mesh_detection/`、`external/` 和 `configs/` 目录，理解了各模块之间的调用关系和数据流，完成了上方"项目背景"部分的详细描述。

---

## 步骤 2 [已完成 - 2026.03.18]

**创建 copilot/architecture.md 架构文档**

在 `copilot/` 目录下创建了 `architecture.md` 文件，用中文详细描述了整个项目的功能架构，包括：
- 系统概览与模块关系图（ASCII 架构图）
- 目录结构与模块职责（src/lerobot/、mesh_detection/、external/、configs/）
- 核心模块详述：Robots、Cameras、Teleoperators、Processor（含三条流水线和自定义步骤）、Policies、Datasets、Scripts
- 数据流详述：录制流程、训练流程、布料感知流水线
- 配置系统说明（Draccus + YAML）
- 注册机制与可用性列表
- 代码规范与开发约定
- 外部依赖与子模块说明
- 常见定位指南

---

## 步骤 3 [已完成 - 2026.03.18]

**整理 README_new.md 命令行文档**

在 `README_new.md` 中整理了目前已有功能的完整命令行使用指南，包括：
- 安装指南（主包、可选依赖、子模块）
- 数据录制（YAML 配置、命令行参数、MeshGAT 参数、SO100 示例、参数说明、键盘控制）
- 遥操作（Denso + Quest 3）
- 训练（ACT 策略、恢复训练、rename_map、参数说明）
- 评估与推理（策略评估、边推理边录制）
- 数据集工具（可视化、信息、回放、编辑、图像变换）
- 硬件工具（查找相机/串口、校准、关节限位、电机设置）
- 独立 Mesh 检测系统（安装、运行、静态遮罩、PLY 可视化）
- 环境变量和常见问题

---

## 步骤 4 [已完成 - 2026.03.18]

**更新 .github/copilot-instructions.md**

根据项目当前状态全面更新了 AI 编码助手指南，补充内容包括：
- 本项目定位说明（LeRobot fork for fabric manipulation）
- 自定义模块详述：Denso 机器人（denso_deltapose_force 等）、Quest 3 VR 遥操作、布料感知 Processors
- 自定义 FeatureType（PCL, MESH）
- Standalone Mesh Detection 系统定位说明
- External 子模块使用规则
- YAML 配置文件说明
- 开发工作流规则（dev-plan.md 更新流程、文档语言等）
- 三条流水线模型说明
- Denso 特有注意事项（TCP JSON、_last_remote_action、is_infer 等）
- MeshGAT 集成注意事项（懒加载、运行时内参更新、expected_num_vertices）
- 关键文档索引（copilot/dev-plan.md、copilot/architecture.md、README_new.md）

---

## 步骤 5 [已完成 - 2026.03.20]

**完成 Denso 旧版与新版功能对比文档**

已对比旧版实现 `reference/denso/denso_manipulator.py` 与新版实现
`src/lerobot/robots/denso_deltapose/`、`src/lerobot/robots/denso_deltapose_force/`、`src/lerobot/robots/denso_windows/`，并在
`reference/denso/DENSO_OLD_VS_NEW_COMPARISON.md` 生成完整对比说明，覆盖：
- 架构拆分（单体类 vs 模块化 Robot + Processor）
- 观测/动作 schema 差异
- TCP 通信与连接容错差异
- MeshGAT/SAM2 集成位置差异
- 遥操作动作映射链路与迁移建议

自动化验证执行情况：
- 已尝试运行 `pytest -q tests/test_available.py`
- 已尝试运行 `PYTHONPATH=src pytest -q tests/test_available.py`
- 当前环境缺少依赖（`torch` 未安装，且未进行 `pip install -e .`），测试无法在本机自动完成

---

## TODO

（暂无）
