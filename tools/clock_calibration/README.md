# Independent frozen clock calibration

Python 3.10+ standard library only. No package installation is required.
This tool does not import LeRobot, robot APIs, DLLs, cameras, serial drivers,
Quest/ADB, or INtime. It never adjusts system clocks, services, or firewall rules.

## Current scope

- Windows uses `time.perf_counter_ns()` (QPC); Ubuntu uses `time.monotonic_ns()`.
- One five-second, 50 Hz calibration; offset and rate remain frozen afterwards.
- A model is associated with one exchange session and covers up to 60 seconds
  after its cutoff. Waiting before recording consumes that horizon.
- Conversion preserves the input and writes a separate output directory.
- Optional collection integration lives in `tools/recording_launcher` and the
  deployed collection directory. Only `--clock-config` opts into it. Normal
  collection commands still do not start the clock tool.
- Unit tests use virtual sockets/clocks. The separate live integration fixture
  uses real host clocks and synthetic observations; it is not a robot-latency
  or camera-exposure accuracy measurement.

## Files

- `clock_model.py`: pure fit, quality checks, model validation and conversion.
- `clock_protocol.py`: bounded framing, exchange store and exclusive output I/O.
- `clock_calibration.py`: `respond`, `calibrate`, `fit`, and `convert` commands.
- `tests/test_clock_calibration.py`: offline math/protocol/lifecycle/failure tests.
- `tests/replay_recorded_test.py`: replay of the existing 20-episode test archive.
- `clock_worker.py`: isolated Linux worker; warmup sampling, one frozen model.
- `clock_recording.py`: optional launcher lifecycle and nonblocking phase notices.
- `clock_alignment.py`: read-only original telemetry, separate derived timestamps.
- `tests/test_recording_integration.py`: phase, association and fake-launcher tests.
- `Start-ClockResponder.ps1`: Windows convenience entry point, no robot startup.

Keep one source version in the Ubuntu `lerobot_new` repository. Windows uses a
deployment copy of the three Python modules. Each operation records their SHA256
hashes. Do not independently edit two different implementations.

## Offline checks (safe to run without devices)

From `/home/ktang/ws/lerobot_new`:

```bash
/home/ktang/anaconda3/envs/lerobot_new/bin/python -B -m unittest discover -s tools/clock_calibration/tests -v
/home/ktang/anaconda3/envs/lerobot_new/bin/python -B tools/clock_calibration/clock_calibration.py --help
```

The unit tests install an audit hook that rejects real sockets, subprocesses and
native-library loading. Test output can contain simulated connection messages;
they do not indicate a real network listener.

To replay an archived `clock_episode_calibration` experiment, provide its path:

```bash
python -B tests/replay_recorded_test.py --test-root /absolute/path/to/test/archive --out /absolute/path/to/new/replay_output
```

The archive must contain `analysis.json`, `ubuntu/acks.csv`, and the original
`source_and_raw_hashes.json`. It is read-only and not copied into this repository.

## Standalone two-host use

These commands exchange only time probes. Use unused output paths each time.
They do not start the collection launcher, robot server, or robot.

On Ubuntu:

```bash
/home/ktang/anaconda3/envs/lerobot_new/bin/python -B /home/ktang/ws/lerobot_new/tools/clock_calibration/clock_calibration.py calibrate --bind 169.254.55.222 --peer 169.254.55.221 --port 33684 --out /home/ktang/ws/data/clock_probe_NEW_ubuntu
```

On Windows PowerShell, from the deployment directory:

```powershell
& 'C:\Users\ktang\anaconda3\envs\lerobot_mesh\python.exe' -B .\clock_calibration.py respond --bind 169.254.55.221 --peer 169.254.55.222 --port 33684 --out .\clock_probe_NEW_windows
```

Either can be started first within the 60-second connection deadline. Windows
connects outbound to the Ubuntu TCP listener; it also sends the first UDP packet
to establish its outbound UDP flow. The endpoints use independent dynamic UDP
ports. Nothing uses robot ports 12343/12344/12345 or NTP port 123. This flow avoids
assuming a new Windows inbound rule, but actual host firewall reachability still
requires validation. The program reports errors instead of editing settings.

`respond --repeat` allows successive independent calibrations, each with a new
session ID. Each reconnect has a finite deadline; Ctrl+C stops only this tool.
There is a 30-second inactivity limit for an established standalone exchange.
The recording worker negotiates a 120-second idle limit, including after the
last warmup probe, so the socket can remain open across the frozen interval.
This connection does not continuously validate the frozen clock model.

## Optional recording integration

See `../recording_launcher/README.md` for the deployed launcher commands.
The integration supports 1..50 saved episodes per invocation, each at most
60 seconds. Each recording attempt, including a retry, gets its own model.

1. Before device construction, the launcher checks the clock peer/protocol.
   A missing peer fails here, before the launcher opens devices.
2. The existing warmup cue starts 50 Hz probes in a separate process. The
   existing warmup also sends actions; no extra blocking wait is inserted.
3. At the real dataset-loop entry, one nonblocking local datagram records the
   cutoff. The worker fits only exchanges fully available before that timestamp.
   It never uses the later IPC receipt time as the calibration cutoff.
4. The model freezes for 60 seconds. No probes or fitting run during recording.
   Model calculation can finish just after the first frame: this first release
   produces offline timestamps, not a guaranteed first-frame online estimate.
5. Every record-loop end resumes probes during native reset and video encoding.
   A bounded ten-second store supplies the next causal five-second fit. All
   accepted exchanges are streamed to disk; they do not accumulate in RAM.
6. After existing device cleanup, the launcher stops its own worker and writes
   separate derived timestamps. Original telemetry, video, actions, and nominal
   dataset time are not rewritten. `t_obs` remains Ubuntu observation read-end.

`RUN_DIR/clock_calibration` contains `config.json`, `peers.json`, raw exchanges,
`calibrations.jsonl` (one `{call_id, calibration}` per attempt), the first model
as `calibration.json` for legacy compatibility, worker/parent events and results,
`worker.log`,
`attempt_associations.json`, `aligned_timestamps.jsonl`, and
`alignment_summary.json` (or `alignment_error.json`). The run also snapshots
both tool and launcher sources. The frozen model's checksum identifies it.

Association uses public telemetry run/path information, ordered attempt events,
episode indices, and recorded time bounds; it does not read the writer's private
attempt variable. A discarded attempt remains explicitly discarded. Re-recording
within the same invocation obtains a new model with a new call ID, even when
the saved episode index is reused. No model is borrowed across attempts. Expired
frames, incomplete sidecars, missing timestamps and ambiguous associations are
reported, never assigned a previous model or invented timestamp.

The worker result uses `clock_recording_worker.v2` with `calibration_call_ids`.
The alignment summary includes per-attempt counts and outcomes. Legacy single
model runs remain readable; old uncalibrated retry attempts remain unmapped.
Skipping reset before enough fresh probes are available can leave an attempt
unmapped. The worker never inserts a blocking delay or robot command to fix it.

Multi-episode clock runs require a configured reset of at least five seconds;
the launcher defaults to 30 seconds when a zero-reset configuration is used for
multiple episodes. Native reset is live teleoperation, not a robot stop. Nominal
recording plus reset duration is limited to three hours; the worker has a hard
four-hour lifetime including encoding, and bounds of 500 attempts/2048 events.
These are finite metadata-tool limits, not guarantees of hardware performance.

Ubuntu TCP listeners set `SO_REUSEADDR` before bind, allowing rapid restart after
connection closure. This does not permit a second active listener on the same
address/port. No `SO_REUSEPORT`, process killing, port rotation or system change
is used. An older connection created without reuse may still need to expire.

Legacy `state_read_timing` and the separate `intime_telemetry` read interval are
converted independently. The latter's `read_*_mono_ns` names still represent
Windows QPC in the current wrapper. These are Windows read times, not INtime
source-sampling times. Neither exposure time nor robot execution time is inferred.

After device connection, clock failures mark alignment unavailable. They do not
raise a new control-loop stop or modify action handling. Before stopping the
clock responder manually, let the collection finish: an early disconnect causes
conservative invalidation. Parent death ends the bounded worker, but an abrupt
kill may leave incomplete files; no completion marker means no valid result.

## Outputs and interpretation

`calibrate` creates:

- `tool.json`: exact arguments, Python version and tool source hashes.
- `peers.json`: both host/clock/process identities and source hashes.
- `exchanges.jsonl`: integer four-stamp samples and Ubuntu availability time.
- `probe_counts.json`: sent/skipped/missing/invalid/duplicate counts.
- `calibration.json`: frozen parameters, validity range and conditional quality.
- `result.json`: completion, quality failure, exception or interruption status.

A normal model has `status=ok` only if it has at least 200 exchanges, 4.8 seconds
of send-time coverage, maximum boundary/interior gap <=250 ms, feasible affine
constraints not limited by the broad priors, and a <=5 ms extrapolated error
projection for the following 60 seconds. These are data-quality checks, not
robot control gates. `quality_insufficient` and `unavailable` never silently
fall back to an old model.

`projected_max_error_ms` is conditional on the same affine clock relation
persisting; it is **not** a guarantee against future clock-rate changes or suspend.
No continuous estimator runs during the frozen interval. Known interruptions or
clock-session changes must invalidate affected queries. Without validation
probes, an unobserved rate change cannot be ruled out.

The calibration ID is a content checksum, not authentication. Keep artifacts in
the matching run. Do not reuse a model after a host reboot or for another run.

Historical replay selected 5000 samples from 20 calibration windows. It reproduced
the reference mapping and its independent conditional bound of about 0.409 ms;
the calibration-only forward projection was about 3.241 ms. These two quantities
answer different questions. The old test's `receive_ns` served as its availability
stamp; new live samples additionally stamp availability after reply validation.

## Offline fit and conversion

`fit` requires original `Exchange` JSONL records, a 32-character lower-case hex
session ID, and the intended cutoff in Ubuntu monotonic nanoseconds:

```bash
python -B clock_calibration.py fit --input /absolute/path/exchanges.jsonl --session-id SESSION_ID --cutoff-ns INTEGER_NS --out /absolute/path/new_fit
```

Only exchanges sent within the preceding five seconds and fully available before
the cutoff participate. All raw timestamp fields are integers; booleans, floats,
negative timestamps, rollbacks and mixed selected sessions are rejected.

For `convert`, each input JSONL line must have these fields:

```json
{"session_id":"0123456789abcdef0123456789abcdef","windows_ns":123456789000,"observation_ns":987654321000,"tag":{"episode_attempt_id":"example","frame_index":0}}
```

`tag` is optional and copied unchanged. The caller must supply the correct clock
session and already-verified data association; the tool does not guess a session
from a timestamp or modify the original telemetry schema.

```bash
python -B clock_calibration.py convert --calibration /absolute/path/calibration.json --input /absolute/path/queries.jsonl --out /absolute/path/new_converted
```

An optional `--invalid-after-ns INTEGER_NS` marks a known interruption in Ubuntu
time. Validity is checked against recorded `observation_ns`, not the time the
offline analysis is run. Expired/mismatched/unavailable queries retain their
original fields and have `ubuntu_ns=null` with an explicit reason.

Exit codes: 0 = completed with usable results; 2 = completed but quality/validity
failed; 1 = exception; 130 = Ctrl+C. Existing output paths are refused. Partial
files without successful `result.json` must not be treated as complete.

## Cleanup and rollback

The tool closes only its own sockets/files. It has no API to terminate other
processes or send robot commands. A failed result log does not replace an earlier
exception. Calibration may be unavailable; original data stays untouched.

Older explicit-opt-in launchers can omit `--clock-config`. The fixed-box shell
defaults to clock calibration, so omission there does not disable it. Exact backups of
the two deployed launchers and previously existing tool files are recorded in
the deployment manifest. Restore only files whose current hash still matches the
deployed version; preserve later edits. No system service or NTP changes need
restoring. Do not use a broad Git clean/reset. Device control source is unchanged.

## Parent-owned Windows responder (2026-11-27)

The Windows unified server entry launches `clock_host.py` as a separate
process. Parent stdin EOF ends ownership. Idle waiting may exceed five minutes,
but an established session still uses the reviewed 30/120-second deadlines.
Session errors are logged and exit the helper, without restarting or stopping
the robot server. `clock_instance.py` shares a Windows nonblocking mutex
between hosted and updated standalone responders. A pre-update running
standalone responder must be exited manually before first adoption.

The standalone `respond` CLI retains its original bounded connection timeout.
Clock math and the four-timestamp wire format are unchanged by batch support.
The Ubuntu worker now reuses the existing Windows connection for per-attempt
fits; no Windows responder update is required. Shared protocol changes only
add local bounded storage helpers, without changing wire messages. Record
deployment hashes; do not independently fork the protocol.
