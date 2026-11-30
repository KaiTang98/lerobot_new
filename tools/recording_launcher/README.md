# Fixed-box batch recording

Reviewed source for the deployed launchers in:
`/home/ktang/ws/data/261127_1503_FixedBox`.
Do not execute the template source directory directly. The deployment contains
its own YAML, clock config and audio cues. Keep the two Python copies identical.

## Record a batch

Start the existing Windows unified `tools/collection_launcher/start_server.py`
entry normally. No separate clock command is required. In Ubuntu:

```bash
conda activate lerobot_new
bash /home/ktang/ws/data/261127_1503_FixedBox/start_record.sh --episodes 5
```

Each invocation creates a unique `runs/<HK timestamp>_<id>` folder. Its one
LeRobot dataset contains episode 0 through 4. Devices remain connected for the
native loop and disconnect at batch end; this is not a shell retry loop.

`--episodes` accepts 1..50, overriding YAML `num_episodes`. Omitting it uses the
YAML (currently 1). For multiple episodes, a configured reset of zero defaults
to 30 seconds unless explicitly overridden. To choose another duration:

```bash
bash /home/ktang/ws/data/261127_1503_FixedBox/start_record.sh --episodes 5 --reset-time-s 45
```

The effective configuration and requested overrides are saved before devices
open. Each episode remains at most 60 seconds with clock calibration enabled.
Multi-episode reset must be 5..600 seconds. Nominal recording plus reset must
not exceed three hours; the metadata worker has a four-hour total limit.

## Keyboard controls and spoken phases

These recording-specific bindings replace the previous shared Right-arrow
behavior. They do not change Quest or robot motion commands:

| Key | While recording | While resetting |
|---|---|---|
| Right arrow | Finish this attempt early; reset follows if another episode is needed | Ignored |
| Enter | Ignored | Finish reset early, then save/encode and proceed |
| Left arrow | Discard this unsaved attempt and re-record the same episode index | Discard the preceding unsaved attempt and re-record it |
| Esc | End the batch; normal completion saves the current attempt | End the batch; normal completion saves the preceding attempt |
| Q | Discard the current unsaved attempt and end the batch | Discard the preceding unsaved attempt and end the batch |
| Up / Down | No binding | No binding |

Q keeps previously saved episodes. It does not delete a completed dataset or
undo an episode whose saving/encoding has already started. Q or Esc during
saving requests batch exit after that save; arrows and Enter during saving do
not carry into the next episode. A held key is consumed once and must be
released before another press is accepted. Each phase clears nonterminal events
from the preceding phase. Use Q directly rather than trying Left followed by Esc.

Keys control recording phases, not robot stopping. X/Y retain their existing
Quest enable/end semantics; Y does not advance the reset timer or disable
impedance control. Reset remains live teleoperation. Recording completion or an
exit key is not a safety stop and does not prove that the arm has stopped.

The existing native order is warmup, record, reset (unless finishing), save/
encode, then the next recording. Reset remains live teleoperation and is not
saved as demonstration frames. The multi-episode launcher defaults to 30 seconds
of reset; Enter can finish it early. If reset is skipped too quickly, the
next clock fit may have insufficient recent probes and is explicitly marked
uncalibrated. No blocking calibration wait is inserted.

The launcher now uses the original Linux speech mechanism, `spd-say`, instead
of beep WAV files. It announces:

- Warmup recording
- Start recording episode N
- Reset the environment
- Discard current episode and re-record
- Save current episode and finish batch
- Discard current episode and finish batch
- Empty episode discarded
- Stop recording
- Recording finished

Speech is asynchronous during device operation, even for the original core's
blocking Stop recording callback. Speech failures only warn in the console.
After the normal device cleanup, the launcher reaps only its own speech clients.
Existing beep files remain untouched but are no longer played by this launcher.

Preview all nine phrases without importing LeRobot or connecting any device:

```bash
bash /home/ktang/ws/data/261127_1503_FixedBox/start_record.sh --test-sound
```

The preview checks command completion; the operator must confirm audibility on
the Ubuntu sound output. No volume, output-device or speech-service configuration
is changed by the launcher. `play_sounds: false` disables phase speech.

Initial warmup and every inter-episode reset/encoding phase collect clock
probes in a separate worker. Each actual recording start freezes a new causal
model using the preceding five seconds; formal recording stops probes. Retry
attempts also get separate models. Skipping reset too quickly may produce an
uncalibrated attempt, which is explicitly marked instead of borrowing a model.

At batch completion inspect `Result: completed` and `[CLOCK] Alignment: ok`.
The alignment summary includes every attempt and its saved/discarded outcome.
A completed recording alone does not certify alignment or successful task
execution. Raw telemetry, camera metadata and source timestamps are preserved.

## No-hardware check

```bash
bash /home/ktang/ws/data/261127_1503_FixedBox/start_record.sh --episodes 5 --check
```

This only parses/snapshots settings; it does not construct devices or start
clock networking. Test suites are in `tools/clock_calibration/tests` and
`tools/recording_launcher/tests`. Real socket regression testing uses only
owned localhost endpoints and synthetic telemetry, never hardware.

## Maintenance and rollback

`start_fixed_box.sh` supplies same-directory YAML and clock JSON defaults and
forwards additional flags. Older data folders are not updated by this change.
Review the recording event handling, recorder orchestration and these tools
when committing; exclude unrelated mesh submodule, data, logs and credentials.
The data-folder copies are outside project Git and are backed up separately.
Use the deployment's hash-checked restore manifest, which refuses to overwrite
later edits. No NTP, driver, robot server, DLL/RTA or Quest changes are included.
This folder has matching prompts for the updated recording keys; older external
launcher copies have not been updated and can still print obsolete instructions.
