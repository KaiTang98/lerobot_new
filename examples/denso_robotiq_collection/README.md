# RobotA + Robotiq collection snapshot — 2026-11-04

This directory versions the independent collection launcher used with the
2026-11-04 13:57 batch. The launcher, configuration and cue sounds are byte-for-byte
copies from `/home/ktang/ws/data/261104_1357_TeleTest`; the original files and data
have not been moved or changed.

## Scope and use

- RobotA XYZ offsets in mm relative to each Quest X reference; rotation inputs
  and force buttons are zero. Left trigger toggles the gripper. RobotB is disabled
  in transmitted start/end fields; the operator separately sets INtime active_B=0.
- RGB L515 640x480 at 30 Hz, one episode per launch, Robotiq speed/force 50.
- These are **live hardware settings**, not a server training configuration.
  Cloning or importing the code does not start recording. Do not run live
  recording commands on the training server.
- The copied launcher retains its tested machine-specific paths:
  `/home/ktang/ws/lerobot_new` and
  `/home/ktang/anaconda3/envs/lerobot_new/bin/python`.
- Outputs go beside the launcher (`runs/` or `checks/`). Continue using the
  original data-folder launcher on the acquisition PC; for a future batch copy
  this example into a new timestamped data folder first.
- `start_record.sh --check` parses config and snapshots code without constructing
  or opening robot/camera/serial devices. It still writes a new `checks/` folder.
- Normal invocation without `--check` connects hardware. This publication only
  runs the check mode; it does not operate any device.

## Reproduction records

`collection_environment_20261104.json` records package versions on the acquisition
PC. It is an inventory, **not a portable lockfile or a server install command**.
`requirements-collection-extra.txt` records the separately installed gripper
driver and Modbus dependency, which the project pyproject does not declare.
Offline training does not require the gripper driver or attached hardware.
The existing LeRobot video backend issue should be handled using the verified
PyAV path before attempting training; this snapshot does not change dependencies.

`snapshot_manifest.json` records copied files and current custom robot hashes.
The untracked `INSTALL_MANIFEST_20261103.json` in the original robot directory is
an installation-time record and is intentionally excluded from this publication.
`README_CODEX.md` in that directory likewise describes the installation-time test
scope. Subsequently, the operator completed pick-and-place and recorded five
episodes; the read-only audit checked 3,207 saved frames, video counts, finite
values and configuration consistency. Those observations do not validate policy
deployment or all hardware failure cases.

## Remaining work before training/deployment

Datasets, timing sidecars and per-run configurations remain outside Git. Transfer
them separately with checksums. Do not concatenate independent episode-0 folders
by copying files over each other. Select active teleoperation intervals and
resolve per-episode reference semantics before preparing meaningful training
targets. Policy execution through this robot class is not enabled.

Windows server/DLL and INtime loaded binaries are not included in this Linux
repository snapshot. Keep their version records separately.
