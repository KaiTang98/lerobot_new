# DensoRobotiq — 2026-11-03 安装版

用途：RobotA xyz 位姿偏移 + 一个 Robotiq 夹爪，通过 Quest 遥操作并兼容当前 LeRobot 录制接口。

## 不接硬件检查

在现有 LeRobot 环境中：

```bash
cd /home/ktang/ws/lerobot_new
PYTHONPATH=/home/ktang/ws/lerobot_new/src python -B -m lerobot.robots.denso_robotiq check
```

这只导入与注册，不构造 robot、不连接 TCP/串口/相机。预期输出包含 `Registered type: denso_robotiq` 和 `hardware_enabled: False`。

## 操作定义

- 左 X 建立参考并启用 RobotA；左 Y 在本轮结束该段遥操作。启动时按住 X 不自动启用，需先释放。
- RobotA 仅发送 xyz（相对本段参考，mm）；旋转为零。保持现有 INtime 旋转阻抗，不宣称实际姿态绝对固定。
- 左食指扳机每次有效按下切换夹爪开/合，松开保持，启动时按住不触发；两臂旧力控按钮全部固定零。
- RobotB start=0/end=1/零位移，仍保留旧协议字段；INtime 的 active_B=0 由用户确认，不等于不读写 B。
- 动作四维：`deltapose_l_x/y/z` 和 `gripper_closed`（0=open，1=close）。未启用 policy 速度推理。
- 夹爪反馈读取实际寄存器位置、目标回显和接触状态；位置是原始计数，不是未经标定的毫米开度。

## 使用入口与配置

使用 `python -m lerobot.robots.denso_robotiq teleoperate ...` 或 `record ...` 接入专用 processor。不要仅在旧 `lerobot-teleoperate` 命令中替换类型：原 factory 没有新组合的转换分支。

本 package 不修改原 factory 文件；入口只在当前 Python 进程中替换 processor 工厂。`robot.type=denso_robotiq` 已由入口注册。

默认 `hardware_enabled=false`，夹爪 speed/force 默认为 None，避免导入或检查时产生动作。正式连接前需要显式设置这些值，确认串口（默认 `/dev/ttyXRUSB0`）、Windows 地址（默认 `169.254.55.221:12345`）、相机配置及现场停止方式。speed/force 使用驱动的 0..255 单位，不是 N/mm/s。

`initial_gripper_closed` 只是初始软件目标，不是实测状态，也不在连接时发动作。初次按扳机会切换它，请与准备好的初始状态对应。候选不执行 resetActivate、activate 或 calibrate；夹爪必须事先按现场流程准备好，且不能与原 robotiq_test 程序同时占用串口。

录制要求一个不存在的 `diagnostics_path`；父目录应已存在。JSONL 保留本地时间、发送结果和参考编号，不覆盖旧文件。

## 已测试范围

- 18 项假设备单元测试。
- 在真实 `/home/ktang/anaconda3/envs/lerobot_new/bin/python` 中验证配置解析、Robot 工厂、processor、假设备收发及真实数据集帧构建：action 4 维、observation 24 维（不含相机）。
- 安装清单及 SHA256 见本目录 `INSTALL_MANIFEST_20261103.json`。
- 未做实机联合遥操作、相机联合采集或完整 episode 落盘；不能把接口测试当成实机验证。

## 已知边界

- 发送零按钮不能清除 INtime 里已锁存的旧力目标；需确认控制器初始状态。disconnect 的 end 包是尽力发送，不能替代急停。
- 夹爪命令写入成功不等于到位；旧 Windows 接口没有逐条执行确认。记录不会宣称 controller adoption 已确认。
- 当前日志是 Linux 接收/读取时间，尚未集成跨机映射、相机曝光时间或 INtime 源周期号；原 LeRobot episode timestamp 行为未改。
- 手柄位姿的底层缓存可能过期而仍有有效数值；已有检查不能识别全部 Quest 源冻结。
- 当前 Windows server 的帧缓冲等问题未在本次安装中修改。首次真实测试前仍需检查端到端异常和停止行为。

本次仅新增本目录文件，其他 robot class、全局配置和 Windows/INtime 文件保持不变。
