# Licensed under the Apache License, Version 2.0.

"""Recording-only keyboard intent, with explicit phase and held-key handling.

This module does not import keyboard backends or access any device. It only
controls recording disposition; these keys are not robot safety controls.
"""

from threading import RLock


class RecordingEvents(dict):
    """Keep legacy flag reads while making recording keyboard intent explicit.

    The recording thread owns phase transitions. Before deciding whether to
    save or discard an attempt it calls ``commit_attempt``: a later Q can stop
    future recording, but cannot change the committed disposition.
    The keyboard thread owns key press/release handling.
    """

    PHASES = frozenset(("idle", "warmup", "record", "reset", "saving"))

    def __init__(self):
        super().__init__(
            exit_early=False,
            rerecord_episode=False,
            stop_recording=False,
            discard_and_stop=False,
        )
        self._lock = RLock()
        self._phase = "idle"
        self._pressed = set()

    @property
    def phase(self):
        with self._lock:
            return self._phase

    def set_phase(self, phase):
        """Drop the previous phase's loop-exit flag, retaining terminal intent."""
        if phase not in self.PHASES:
            raise ValueError(f"Unknown recording phase: {phase}")
        with self._lock:
            self._phase = phase
            self["exit_early"] = False
            if phase == "record":
                self["rerecord_episode"] = False

    def consume_loop_exit(self):
        """Consume an early loop exit without clearing a terminal stop request."""
        with self._lock:
            should_exit = self["exit_early"] or self["stop_recording"]
            self["exit_early"] = False
            return should_exit

    def commit_attempt(self):
        """Atomically freeze this attempt's disposition before save/discard I/O."""
        with self._lock:
            self._phase = "saving"
            self["exit_early"] = False
            if self["discard_and_stop"]:
                return "discard_stop"
            if self["stop_recording"]:
                return "save_stop"
            if self["rerecord_episode"]:
                return "discard_retry"
            return "save"

    def release(self, key):
        with self._lock:
            self._pressed.discard(key)

    def press(self, key):
        """Latch one intent per press, returning an English status or None."""
        if key not in ("right", "left", "enter", "esc", "q"):
            return None
        with self._lock:
            if key in self._pressed:
                return None
            self._pressed.add(key)
            phase = self._phase

            if key == "q":
                self["stop_recording"] = True
                self["exit_early"] = True
                if phase in ("record", "reset"):
                    self["rerecord_episode"] = False
                    self["discard_and_stop"] = True
                    return "Q pressed. Discarding the current unsaved episode and finishing the batch."
                if phase == "saving":
                    return "Q pressed during save/discard. Finishing after the committed operation; saved episodes are kept."
                return "Q pressed. Finishing the batch; no new episode will start."

            if key == "esc":
                self["stop_recording"] = True
                self["exit_early"] = True
                if phase in ("record", "reset"):
                    self["rerecord_episode"] = False
                if self["discard_and_stop"]:
                    return "Escape pressed. The pending discard-and-finish request is retained."
                if phase == "saving":
                    return "Escape pressed during save/discard. Finishing after the committed operation."
                return "Escape pressed. Saving the current episode, if any, and finishing the batch."

            if self["stop_recording"]:
                return None
            if key == "right" and phase == "record":
                self["exit_early"] = True
                return "Right arrow pressed. Ending capture; reset follows."
            if key == "enter" and phase == "reset":
                self["exit_early"] = True
                return "Enter pressed. Finishing reset."
            if key == "left" and phase in ("record", "reset"):
                self["rerecord_episode"] = True
                self["exit_early"] = True
                return "Left arrow pressed. Discarding the current unsaved episode and re-recording."
            return None
