"""Offline recording-key tests; never start a real keyboard or robot."""
import ast
import contextlib
import importlib.util
import io
import logging
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
EVENTS_PATH = ROOT / "src/lerobot/utils/recording_events.py"
CONTROL_PATH = ROOT / "src/lerobot/utils/control_utils.py"
spec = importlib.util.spec_from_file_location("recording_events_tested", EVENTS_PATH)
events_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events_module)
RecordingEvents = events_module.RecordingEvents


class TestRecordingEvents(unittest.TestCase):
    def setUp(self):
        self.events = RecordingEvents()

    def press(self, key, release=True):
        result = self.events.press(key)
        if release:
            self.events.release(key)
        return result

    def test_right_only_ends_capture(self):
        for phase in ("idle", "warmup", "reset", "saving"):
            self.events.set_phase(phase)
            self.assertIsNone(self.press("right"))
            self.assertFalse(self.events.consume_loop_exit())
        self.events.set_phase("record")
        self.assertIn("Ending capture", self.press("right"))
        self.assertTrue(self.events.consume_loop_exit())
        self.assertFalse(self.events.consume_loop_exit())

    def test_enter_only_ends_reset(self):
        for phase in ("idle", "warmup", "record", "saving"):
            self.events.set_phase(phase)
            self.assertIsNone(self.press("enter"))
            self.assertFalse(self.events.consume_loop_exit())
        self.events.set_phase("reset")
        self.assertIn("Finishing reset", self.press("enter"))
        self.assertTrue(self.events.consume_loop_exit())

    def test_left_in_record_and_reset_requests_retry(self):
        for phase in ("record", "reset"):
            events = RecordingEvents()
            events.set_phase(phase)
            events.press("left")
            self.assertTrue(events["rerecord_episode"])
            self.assertTrue(events.consume_loop_exit())
            self.assertFalse(events["stop_recording"])

    def test_left_ignored_outside_unsaved_attempt(self):
        for phase in ("idle", "warmup", "saving"):
            self.events.set_phase(phase)
            self.assertIsNone(self.press("left"))
            self.assertFalse(self.events["rerecord_episode"])

    def test_q_in_record_and_reset_latches_discard_stop(self):
        for phase in ("record", "reset"):
            events = RecordingEvents()
            events.set_phase(phase)
            self.assertIn("Discarding", events.press("q"))
            self.assertTrue(events["discard_and_stop"])
            self.assertTrue(events["stop_recording"])
            self.assertTrue(events.consume_loop_exit())
            self.assertTrue(events.consume_loop_exit())

    def test_q_outside_unsaved_attempt_stops_without_discard(self):
        for phase in ("idle", "warmup", "saving"):
            events = RecordingEvents()
            events.set_phase(phase)
            self.assertIsNotNone(events.press("q"))
            self.assertTrue(events["stop_recording"])
            self.assertFalse(events["discard_and_stop"])

    def test_q_before_save_boundary_is_discarded(self):
        self.events.set_phase("reset")
        self.press("q")
        self.events.set_phase("saving")
        self.assertTrue(self.events["discard_and_stop"])
        self.assertTrue(self.events["stop_recording"])

    def test_q_after_save_boundary_retains_current_save(self):
        self.events.set_phase("record")
        self.events.set_phase("saving")
        self.assertIn("committed operation", self.press("q"))
        self.assertFalse(self.events["discard_and_stop"])
        self.assertTrue(self.events["stop_recording"])

    def test_esc_cancels_retry_and_requests_save_stop(self):
        self.events.set_phase("record")
        self.press("left")
        self.press("esc")
        self.assertTrue(self.events["stop_recording"])
        self.assertFalse(self.events["rerecord_episode"])
        self.assertFalse(self.events["discard_and_stop"])

    def test_q_has_priority_over_esc_and_left(self):
        self.events.set_phase("record")
        self.press("q")
        self.press("esc")
        self.press("left")
        self.assertTrue(self.events["discard_and_stop"])
        self.assertTrue(self.events["stop_recording"])
        self.assertFalse(self.events["rerecord_episode"])

    def test_esc_then_q_still_discards_before_save_boundary(self):
        self.events.set_phase("record")
        self.press("esc")
        self.press("q")
        self.assertTrue(self.events["discard_and_stop"])

    def test_held_key_only_fires_once(self):
        self.events.set_phase("record")
        self.assertIsNotNone(self.press("right", release=False))
        self.assertTrue(self.events.consume_loop_exit())
        self.assertIsNone(self.press("right", release=False))
        self.assertFalse(self.events.consume_loop_exit())
        self.events.release("right")
        self.assertIsNotNone(self.press("right"))

    def test_held_right_does_not_carry_to_next_capture(self):
        self.events.set_phase("record")
        self.press("right", release=False)
        self.events.set_phase("reset")
        self.events.set_phase("saving")
        self.events.set_phase("record")
        self.assertIsNone(self.press("right", release=False))
        self.assertFalse(self.events.consume_loop_exit())
        self.events.release("right")
        self.press("right")
        self.assertTrue(self.events.consume_loop_exit())

    def test_right_double_tap_cannot_skip_reset(self):
        self.events.set_phase("record")
        self.press("right")
        self.events.set_phase("reset")
        self.press("right")
        self.assertFalse(self.events.consume_loop_exit())

    def test_saving_arrows_do_not_queue_for_next_capture(self):
        self.events.set_phase("saving")
        for key in ("right", "left", "enter"):
            self.press(key)
        self.events.set_phase("record")
        self.assertFalse(self.events.consume_loop_exit())
        self.assertFalse(self.events["rerecord_episode"])

    def test_phase_transition_discards_only_loop_exit(self):
        self.events.set_phase("record")
        self.press("left")
        self.events.set_phase("reset")
        self.assertFalse(self.events.consume_loop_exit())
        self.assertTrue(self.events["rerecord_episode"])
        self.events.set_phase("saving")
        self.assertTrue(self.events["rerecord_episode"])
        self.events.set_phase("record")
        self.assertFalse(self.events["rerecord_episode"])

    def test_terminal_intent_survives_all_phase_transitions(self):
        self.events.set_phase("record")
        self.press("q")
        for phase in ("saving", "idle", "reset", "warmup", "record"):
            self.events.set_phase(phase)
            self.assertTrue(self.events["stop_recording"])
            self.assertTrue(self.events["discard_and_stop"])
            self.assertTrue(self.events.consume_loop_exit())

    def test_unknown_keys_and_phases(self):
        self.assertIsNone(self.press(None))
        self.assertIsNone(self.press("up"))
        self.assertIsNone(self.press("down"))
        with self.assertRaises(ValueError):
            self.events.set_phase("unknown")

    def test_commit_freezes_each_disposition(self):
        for key, expected in ((None, "save"), ("left", "discard_retry"),
                              ("esc", "save_stop"), ("q", "discard_stop")):
            events = RecordingEvents()
            events.set_phase("record")
            if key:
                events.press(key)
            self.assertEqual(events.commit_attempt(), expected)
            self.assertEqual(events.phase, "saving")
            self.assertFalse(events["exit_early"])

    def test_q_after_commit_cannot_change_save_to_discard(self):
        self.events.set_phase("record")
        disposition = self.events.commit_attempt()
        self.press("q")
        self.assertEqual(disposition, "save")
        self.assertFalse(self.events["discard_and_stop"])
        self.assertTrue(self.events["stop_recording"])

    def test_terminal_key_after_commit_preserves_pending_discard(self):
        for key in ("q", "esc"):
            events = RecordingEvents()
            events.set_phase("record")
            events.press("left")
            disposition = events.commit_attempt()
            events.press(key)
            self.assertEqual(disposition, "discard_retry")
            self.assertTrue(events["rerecord_episode"])
            self.assertTrue(events["stop_recording"])

    def test_q_before_commit_wins_over_retry(self):
        self.events.set_phase("record")
        self.press("left")
        self.press("q")
        self.assertEqual(self.events.commit_attempt(), "discard_stop")

    def test_keyboard_thread_waiting_at_commit_cannot_change_disposition(self):
        self.events.set_phase("record")
        ready = threading.Event()

        def press_after_lock():
            ready.set()
            self.events.press("q")

        with self.events._lock:
            thread = threading.Thread(target=press_after_lock)
            thread.start()
            self.assertTrue(ready.wait(timeout=1))
            disposition = self.events.commit_attempt()
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(disposition, "save")
        self.assertTrue(self.events["stop_recording"])
        self.assertFalse(self.events["discard_and_stop"])


class FakeListener:
    def __init__(self, **callbacks):
        self.callbacks = callbacks
        self.started = False

    def start(self):
        self.started = True


class TestListenerIntegration(unittest.TestCase):
    def setUp(self):
        self.keys = types.SimpleNamespace(right=object(), left=object(), enter=object(), esc=object())
        self.keyboard = types.SimpleNamespace(Key=self.keys, Listener=FakeListener)
        tree = ast.parse(CONTROL_PATH.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("init_keyboard_listener", "_init_recording_keyboard_listener")]
        self.namespace = {"logging": logging, "is_headless": lambda: False}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(CONTROL_PATH), "exec"), self.namespace)
        self.fake_modules = {
            "pynput": types.SimpleNamespace(keyboard=self.keyboard),
            "lerobot.utils.recording_events": events_module,
        }

    def listener(self, **kwargs):
        with patch.dict(sys.modules, self.fake_modules):
            return self.namespace["init_keyboard_listener"](**kwargs)

    def test_default_listener_retains_legacy_flags_and_callbacks(self):
        listener, events = self.listener()
        self.assertIs(type(events), dict)
        self.assertEqual(set(events), {"exit_early", "rerecord_episode", "stop_recording"})
        self.assertEqual(set(listener.callbacks), {"on_press"})
        self.assertTrue(listener.started)
        with contextlib.redirect_stdout(io.StringIO()):
            listener.callbacks["on_press"](self.keys.right)
        self.assertTrue(events["exit_early"])

    def test_recording_listener_uses_fake_press_and_release(self):
        listener, events = self.listener(recording=True)
        self.assertIsInstance(events, RecordingEvents)
        self.assertEqual(set(listener.callbacks), {"on_press", "on_release"})
        self.assertTrue(listener.started)
        events.set_phase("record")
        with contextlib.redirect_stdout(io.StringIO()):
            listener.callbacks["on_press"](self.keys.right)
            self.assertTrue(events.consume_loop_exit())
            listener.callbacks["on_press"](self.keys.right)
            self.assertFalse(events.consume_loop_exit())
            listener.callbacks["on_release"](self.keys.right)
            listener.callbacks["on_press"](self.keys.right)
            self.assertTrue(events.consume_loop_exit())

    def test_uppercase_q_is_normalized(self):
        class KeyCode:
            char = "Q"
        listener, events = self.listener(recording=True)
        events.set_phase("record")
        with contextlib.redirect_stdout(io.StringIO()):
            listener.callbacks["on_press"](KeyCode())
        self.assertTrue(events["discard_and_stop"])

    def test_headless_recording_has_events_without_listener(self):
        self.namespace["is_headless"] = lambda: True
        with self.assertLogs(level="WARNING"):
            listener, events = self.listener(recording=True)
        self.assertIsNone(listener)
        self.assertIsInstance(events, RecordingEvents)

    def test_headless_default_still_returns_old_plain_dict(self):
        self.namespace["is_headless"] = lambda: True
        with self.assertLogs(level="WARNING"):
            listener, events = self.listener()
        self.assertIsNone(listener)
        self.assertIs(type(events), dict)


if __name__ == "__main__":
    unittest.main()
