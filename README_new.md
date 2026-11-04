# LeRobot 布料操作系统 — 命令行使用指南

> 基于 HuggingFace LeRobot 框架的布料操作机器人学习系统。

---

## 目录

- [安装](#安装)
- [数据录制](#数据录制)
- [遥操作](#遥操作)
- [训练](#训练)
- [评估与推理](#评估与推理)
- [数据集工具](#数据集工具)
- [硬件工具](#硬件工具)
- [独立 Mesh 检测系统](#独立-mesh-检测系统)

---

## 安装

```bash
# 克隆仓库（含子模块）
git clone --recursive https://github.com/KaiTang98/lerobot_new.git
cd lerobot_new

# 安装主包（开发模式）
pip install -e ".[dev]"

# 可选：安装 RealSense 相机支持
pip install -e ".[intelrealsense]"

# 可选：安装运动学支持
pip install -e ".[kinematics]"

# 安装 SAM2 子模块
cd external/sam2 && pip install -e . && cd ../..

# 初始化 Git 子模块（如果未使用 --recursive）
git submodule update --init --recursive
```

---

## 数据录制

使用 `lerobot-record` 命令录制数据集。

### 使用 YAML 配置文件录制

```bash
# 标准录制（无 MeshGAT）
lerobot-record --config configs/denso_deltapose_force_standard.yaml

# 启用 MeshGAT 布料感知录制
lerobot-record --config configs/denso_deltapose_force_meshgat.yaml
```

### 使用命令行参数录制

```bash
# Denso DeltaPose Force 机器人 + Quest 3 遥操作
lerobot-record \
    --robot.type=denso_deltapose_force \
    --robot.server_ip=169.254.55.221 \
    --robot.server_port=12345 \
    --robot.fps=100 \
    --robot.cameras='{"camera_l515": {"type": "intelrealsense", "serial_number_or_name": "f1181599", "width": 640, "height": 480, "fps": 30, "use_depth": true, "color_mode": "RGB"}}' \
    --teleop.type=bi_quest_haptics \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.single_task="Fold the fabric using both arms" \
    --dataset.fps=30 \
    --dataset.num_episodes=50 \
    --dataset.root=data/lerobot \
    --display_data=true
```

### 启用 MeshGAT 的录制参数

在上方命令基础上添加：

```bash
    --robot.enable_meshgat=true \
    --robot.meshgat_camera_key=camera_l515 \
    --robot.meshgat_checkpoint_path=/path/to/meshgat.pt \
    --robot.meshgat_config_path=/path/to/config.yaml \
    --robot.sam2_checkpoint_path=external/sam2/checkpoints/sam2.1_hiera_tiny.pt \
    --robot.sam2_initial_point='[320, 240]' \
    --robot.meshgat_device=cuda \
    --robot.meshgat_target_num_points=1024 \
    --robot.meshgat_expected_num_vertices=442
```

### SO100 机器人录制（LeRobot 原生）

```bash
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras='{"laptop": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}' \
    --robot.id=black \
    --teleop.type=so100_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue \
    --dataset.repo_id=${HF_USER}/my_dataset \
    --dataset.single_task="Grab the cube" \
    --dataset.num_episodes=2 \
    --display_data=true
```

### 录制参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset.fps` | 30 | 数据集帧率 |
| `--dataset.episode_time_s` | 120 | 每集录制时间（秒） |
| `--dataset.reset_time_s` | 60 | 集间重置时间（秒） |
| `--dataset.num_episodes` | 50 | 录制集数 |
| `--dataset.video` | true | 是否编码为视频 |
| `--dataset.push_to_hub` | false | 是否上传 HuggingFace Hub |
| `--dataset.root` | null | 本地存储路径 |
| `--resume` | false | 是否续录已有数据集 |
| `--display_data` | false | 是否显示 Rerun 可视化 |
| `--play_sounds` | true | 是否语音提示 |

### 录制时键盘控制

| 按键 | 功能 |
|------|------|
| `Right Arrow` | 提前结束当前集 |
| `Escape` | 停止全部录制 |
| `Backspace` | 重新录制当前集 |

---

## 遥操作

不录制数据，仅遥操作测试。

```bash
# Denso + Quest 3 遥操作
lerobot-teleoperate \
    --robot.type=denso_deltapose_force \
    --robot.server_ip=169.254.55.221 \
    --robot.server_port=12345 \
    --teleop.type=bi_quest_haptics \
    --fps=30
```

---

## 训练

使用 `lerobot-train` 训练策略模型。

### ACT 策略训练

```bash
lerobot-train \
    --policy.path=lerobot/act_koch_real \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot \
    --batch_size=8 \
    --steps=100000 \
    --eval_freq=20000 \
    --save_freq=20000 \
    --output_dir=outputs/train/fabric_act \
    --wandb.enable=true \
    --wandb.project=fabric_manipulation
```

### 从检查点恢复训练

```bash
lerobot-train \
    --config_path=outputs/train/fabric_act/checkpoints/last/pretrained_model/train_config.json \
    --resume=true
```

### 使用自定义 rename_map

当数据集特征名与策略模型期望名不同时：

```bash
lerobot-train \
    --policy.path=lerobot/act_koch_real \
    --dataset.repo_id=${HF_USER}/my_dataset \
    --rename_map='{"observation.images.camera_l515": "observation.images.top"}'
```

### 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--policy.path` | — | 策略模型路径或 Hub ID |
| `--dataset.repo_id` | — | 数据集 ID |
| `--batch_size` | 8 | 批次大小 |
| `--steps` | 100000 | 总训练步数 |
| `--eval_freq` | 20000 | 评估频率 |
| `--save_freq` | 20000 | 保存频率 |
| `--seed` | 1000 | 随机种子 |
| `--num_workers` | 4 | 数据加载线程数 |

---

## 评估与推理

### 策略评估

```bash
lerobot-eval \
    --policy.path=outputs/train/fabric_act/checkpoints/last/pretrained_model \
    --robot.type=denso_deltapose_force \
    --robot.server_ip=169.254.55.221 \
    --robot.server_port=12345 \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --eval.num_episodes=10
```

### 使用策略录制（边推理边录制）

```bash
lerobot-record \
    --robot.type=denso_deltapose_force \
    --robot.server_ip=169.254.55.221 \
    --policy.path=outputs/train/fabric_act/checkpoints/last/pretrained_model \
    --dataset.repo_id=${HF_USER}/eval_dataset \
    --dataset.single_task="Fold the fabric" \
    --dataset.num_episodes=10
```

---

## 数据集工具

### 数据集可视化（Rerun）

```bash
lerobot-dataset-viz \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot \
    --episode=0
```

### 数据集信息

```bash
lerobot-info \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot
```

### 回放数据集动作

```bash
lerobot-replay \
    --robot.type=denso_deltapose_force \
    --robot.server_ip=169.254.55.221 \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot \
    --episode=0
```

### 编辑数据集

```bash
lerobot-edit-dataset \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot
```

### 图像变换可视化

```bash
lerobot-imgtransform-viz \
    --dataset.repo_id=${HF_USER}/denso_fabric_manipulation \
    --dataset.root=data/lerobot
```

---

## 硬件工具

### 查找相机

```bash
lerobot-find-cameras
```

### 查找串口

```bash
lerobot-find-port
```

### 电机校准

```bash
lerobot-calibrate \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541
```

### 查找关节限位

```bash
lerobot-find-joint-limits \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541
```

### 电机设置

```bash
lerobot-setup-motors \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541
```

---

## 独立 Mesh 检测系统

`mesh_detection/` 目录提供独立的实时布料 mesh 检测系统，可脱离 LeRobot 框架单独运行。

### 安装依赖

```bash
cd mesh_detection
pip install -r requirements.txt
```

### 运行

```bash
# 使用快捷脚本
cd mesh_detection
bash run.sh

# 或直接运行
cd mesh_detection
python main.py --config config.yaml
```

### 创建静态遮罩

用于遮挡非布料区域（如机器人手臂）：

```bash
cd mesh_detection
python create_static_mask.py
```

### 可视化 PLY 网格

```bash
cd mesh_detection
python visualize_ply_mesh.py --input output/mesh.ply
```

### 配置文件

编辑 `mesh_detection/config.yaml` 修改：
- 相机参数（序列号、分辨率、帧率）
- SAM2 模型路径和初始提示
- MeshGAT 模型路径和推理参数
- 可视化选项

---

## 环境变量

| 变量 | 说明 |
|------|------|
| `HF_USER` | HuggingFace 用户名，用于数据集/模型 ID |
| `HF_LEROBOT_HOME` | LeRobot 本地数据缓存目录 |
| `WANDB_API_KEY` | Weights & Biases API Key（训练日志） |

---

## 常见问题

### Denso 连接失败

确保：
1. Windows 控制器正在运行并监听端口
2. 网络连通 (`ping 192.168.2.105`)
3. 防火墙未阻挡指定端口

### RealSense 相机未找到

```bash
# 检查连接
lerobot-find-cameras

# 确认 pyrealsense2 已安装
pip install pyrealsense2
```

### SAM2 / MeshGAT 模型加载失败

```bash
# 确认子模块已初始化
git submodule update --init --recursive

# 确认 SAM2 已安装
cd external/sam2 && pip install -e .

# 检查模型检查点路径是否正确
ls -la /path/to/meshgat_checkpoint.pt
ls -la external/sam2/checkpoints/
```
