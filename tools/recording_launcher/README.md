# Optional per-recording clock calibration

This directory keeps the reviewed source of the two external collection
launchers under Git. The actual deployment is:

`/home/ktang/ws/data/261117_1702_TelemetryCheck`

Run the deployment copy, which has the existing YAML, shell entry point and
audio files. Do not run this source copy directly. Keep the two `.py` files
identical when deploying; a deployment manifest records SHA256 and backups.
The YAML and shell entry point are unchanged.

## Normal collection (no clock helper)

```bash
bash /home/ktang/ws/data/261117_1702_TelemetryCheck/start_record.sh
```

## Collection with clock calibration

First run `Start-ClockResponder.ps1` from the reviewed Windows deployment of
`tools/clock_calibration`. It uses a separate terminal and does not start the
robot server. Its Python modules must match the Ubuntu tool version.

Then, in Ubuntu's ordinary interactive terminal:

```bash
conda activate lerobot_new
bash /home/ktang/ws/data/261117_1702_TelemetryCheck/start_record.sh --clock-config /home/ktang/ws/data/261117_1702_TelemetryCheck/clock_calibration.json
```

This command starts the user's normal hardware recording. The independent
clock peer is checked before opening devices. Follow the existing warmup and
recording cues; no extra calibration pause is inserted into the control loop.
Keep the Windows clock helper running until the launcher finishes.

This first version accepts one episode of at most 60 seconds and requires
`record_telemetry=true`. To repeat, start a new invocation/run. Re-recording an
episode inside the same invocation is preserved but receives no new calibration.
The original four-dimensional action and observation/telemetry source are not
changed. A clock-quality failure does not interrupt an active device loop.

Configuration values are copied to each run, together with source snapshots.
`RUN_DIR/clock_calibration/alignment_summary.json` should report `status=ok` and
`mapped_saved_frames == saved_frames`. Inspect the separate calibration quality
and raw timestamps too; `result.json: completed` alone only means recording
completed. Real robot/camera accuracy remains a separate validation.

## No-hardware checks

```bash
/home/ktang/anaconda3/envs/lerobot_new/bin/python -B -m unittest discover -s /home/ktang/ws/lerobot_new/tools/clock_calibration/tests -v
bash /home/ktang/ws/data/261117_1702_TelemetryCheck/start_record.sh --clock-config /home/ktang/ws/data/261117_1702_TelemetryCheck/clock_calibration.json --check
```

`--check` parses and snapshots but does not construct/open devices or start the
clock worker. The tests substitute fake device modules and audit-deny real
network, subprocess and native-library access.

## Review and rollback

Review `tools/clock_calibration` and this directory together before committing;
do not include the unrelated `external/mesh_gat` modification. The deployed data
folder is outside Git, so its copies are backed up separately. Use the task's
hash-checked restore tool if undoing the integration. Omitting `--clock-config`
is enough to stop using calibration without restoring any source or settings.

## Fixed-box short command (2026-11-27)

`start_fixed_box.sh` is the versioned source for the deployed
`/home/ktang/ws/data/261127_1503_FixedBox/start_record.sh`. Deploy it beside
`start_record.py`, `record_feedback.py`, `collect_fixed_box.yaml`,
`clock_calibration.json` and `sounds/`. Do not execute this template directory.

Run `bash /home/ktang/ws/data/261127_1503_FixedBox/start_record.sh`. The shell
passes the two same-directory configuration paths by default and forwards
additional arguments afterward, including `--check` and explicit overrides.
Each invocation still creates a dated run and obtains a fresh calibration.
Older data folders retain their previous explicit opt-in behavior.
Use the Windows unified `tools/collection_launcher/start_server.py` entry;
there is no separate clock command for ordinary recording.
