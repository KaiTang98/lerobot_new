"""Mocked speech tests: no audio, devices, networking or control processes."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


feedback = load('voice_feedback_under_test', 'record_feedback.py')
launcher = load('voice_launcher_under_test', 'start_record.py')


def deny_external(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind',
                 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('Voice test attempted real external access: ' + event)


sys.addaudithook(deny_external)


class Child:
    def __init__(self):
        self.returncode = None
        self.communications = []
        self.killed = False

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        self.communications.append(timeout)
        self.returncode = 0
        return '', ''

    def kill(self):
        self.killed = True
        self.returncode = -9


PHASES = [
    ('Warmup Record.', 'Warmup recording'),
    ('Recording episode 12', 'Start recording episode 12'),
    ('Reset the environment', 'Reset the environment'),
    ('Re-record episode', 'Discard current episode and re-record'),
    ('Save current episode and stop recording', 'Save current episode and finish batch'),
    ('Discard current episode and stop recording', 'Discard current episode and finish batch'),
    ('Stop recording', 'Stop recording'),
    ('Exiting', 'Recording finished'),
]


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.children = []
        self.commands = []
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        self.addCleanup(patch.stopall)
        self.which = patch.object(feedback.shutil, 'which', return_value='/usr/bin/spd-say').start()
        self.popen = patch.object(feedback.subprocess, 'Popen', side_effect=self.spawn).start()
        self.run = patch.object(feedback.subprocess, 'run', side_effect=AssertionError('Blocking run forbidden')).start()
        patch.object(time, 'sleep', side_effect=AssertionError('No phase sleeps')).start()
        self.out_context = redirect_stdout(self.stdout)
        self.err_context = redirect_stderr(self.stderr)
        self.out_context.__enter__(); self.err_context.__enter__()
        self.addCleanup(self.out_context.__exit__, None, None, None)
        self.addCleanup(self.err_context.__exit__, None, None, None)

    def spawn(self, command, **kwargs):
        self.assertIsInstance(command, list)
        self.assertFalse(kwargs.get('shell', False))
        child = Child()
        self.children.append(child)
        self.commands.append(command)
        return child

    def test_all_native_phases_speak_their_meaning_without_beeps(self):
        f = feedback.PhaseFeedback(True)
        f.reset_time_s = 30
        for source, _ in PHASES:
            f.log_say(source, play_sounds=True, blocking=False)
        self.assertEqual([cmd[-1] for cmd in self.commands], [phrase for _, phrase in PHASES])
        for cmd in self.commands:
            self.assertEqual(cmd[:4], ['/usr/bin/spd-say', '--wait', '-l', 'en'])
            self.assertFalse(any(str(v).endswith('.wav') for v in cmd))
        self.assertTrue(all(not child.communications for child in self.children))
        self.run.assert_not_called()

    def test_core_blocking_stop_does_not_block_connected_device_phase(self):
        f = feedback.PhaseFeedback(True)
        f.log_say('Stop recording', play_sounds=True, blocking=True)
        self.assertEqual(self.commands[0][-1], 'Stop recording')
        self.assertEqual(self.children[0].communications, [])
        self.run.assert_not_called()

    def test_disabled_configuration_is_silent_but_still_prints(self):
        f = feedback.PhaseFeedback(False)
        f.log_say('Reset the environment', play_sounds=True)
        self.popen.assert_not_called()
        self.assertIn('Reset', self.stdout.getvalue())

    def test_per_call_sound_flag_is_respected(self):
        f = feedback.PhaseFeedback(True)
        for source, _ in PHASES:
            f.log_say(source, play_sounds=False)
        self.popen.assert_not_called()

    def test_missing_speech_binary_does_not_raise_from_phase(self):
        self.which.return_value = None
        feedback.PhaseFeedback(True).log_say('Reset the environment')
        self.popen.assert_not_called()
        self.assertTrue(self.stderr.getvalue())

    def test_speech_launch_error_does_not_raise_from_phase(self):
        self.popen.side_effect = OSError('No audio service')
        feedback.PhaseFeedback(True).log_say('Recording episode 0')
        self.assertIn('No audio service', self.stderr.getvalue())

    def test_phase_notify_failure_is_contained(self):
        f = feedback.PhaseFeedback(True)
        with patch.object(f, 'speak', side_effect=RuntimeError('Speech failure')):
            f.notify('Reset the environment')
        self.assertIn('Speech failure', self.stderr.getvalue())

    def test_only_post_cleanup_reap_waits_for_owned_speech(self):
        f = feedback.PhaseFeedback(True)
        f.log_say('Warmup Record.')
        f.log_say('Recording episode 0')
        self.assertTrue(all(not child.communications for child in self.children))
        f.reap(wait=True)
        self.assertTrue(all(child.communications for child in self.children))
        self.assertTrue(all(timeout is not None and timeout <= 15
                            for child in self.children for timeout in child.communications))
        self.assertEqual(f.pending, [])

    def test_manual_voice_test_uses_nine_spoken_phrases_and_bounded_wait(self):
        f = feedback.PhaseFeedback(True)
        f.test()
        self.assertEqual(len(self.commands), 9)
        texts = [command[-1] for command in self.commands]
        for expected in ('Warmup recording', 'Reset the environment',
                         'Discard current episode and re-record',
                         'Save current episode and finish batch',
                         'Discard current episode and finish batch',
                         'Empty episode discarded',
                         'Stop recording', 'Recording finished'):
            self.assertIn(expected, texts)
        self.assertTrue(any(text.startswith('Start recording episode') for text in texts))
        self.assertTrue(all(child.communications for child in self.children))

    def test_record_and_reset_explain_distinct_keys(self):
        f = feedback.PhaseFeedback(False)
        f.log_say('Recording episode 0')
        capture = self.stdout.getvalue()
        self.assertIn('Right: end capture', capture)
        self.assertIn('Esc: save and exit | Q: discard and exit', capture)
        self.stdout.seek(0); self.stdout.truncate(0)
        f.log_say('Reset the environment')
        reset = self.stdout.getvalue()
        self.assertIn('Enter: finish reset', reset)
        self.assertIn('Right is ignored during reset', reset)
        self.assertNotIn('Right: finish reset', reset)
        self.popen.assert_not_called()

    def test_terminal_decisions_have_distinct_speech_and_preservation_messages(self):
        f = feedback.PhaseFeedback(True)
        f.log_say('Discard current episode and stop recording', blocking=True)
        self.assertIn('keep previously saved episodes', self.stdout.getvalue())
        self.assertEqual(self.commands[-1][-1], 'Discard current episode and finish batch')
        f.log_say('Save current episode and stop recording', blocking=True)
        self.assertEqual(self.commands[-1][-1], 'Save current episode and finish batch')
        self.assertTrue(all(not child.communications for child in self.children))

    def test_empty_episode_message_does_not_claim_saved_frames(self):
        f = feedback.PhaseFeedback(True)
        f.log_say('Empty episode discarded')
        self.assertEqual(self.commands[-1][-1], 'Empty episode discarded')
        self.assertIn('No frames were saved for this attempt', self.stdout.getvalue())
        self.assertNotIn('SAVE CURRENT EPISODE AND EXIT', self.stdout.getvalue())
        self.assertTrue(all(not child.communications for child in self.children))

    def test_test_sound_cli_returns_before_project_or_device_imports(self):
        before = {name for name in sys.modules if name.startswith('lerobot')}
        with patch.dict(sys.modules, {'record_feedback':feedback}), \
             patch.object(sys, 'argv', ['start_record.py', '--test-sound']), \
             patch.object(feedback.PhaseFeedback, 'test') as voice_test:
            launcher.main()
        voice_test.assert_called_once_with()
        self.assertEqual({name for name in sys.modules if name.startswith('lerobot')}, before)
        self.popen.assert_not_called()

    def test_wrapper_preserves_clock_and_loop_calls_without_extra_saved_beep(self):
        trace = []
        old_say = lambda *args, **kwargs: None
        def old_loop(**kwargs):
            trace.append(('loop', kwargs['dataset']))
        module = types.SimpleNamespace(log_say=old_say, record_loop=old_loop)
        class Clock:
            failures = []
            def warmup(self): trace.append('warmup')
            def begin(self, *args): trace.append('begin'); return 'call'
            def end(self, call, failed=False): trace.append(('end', call, failed))
        cfg = types.SimpleNamespace(play_sounds=True, dataset=types.SimpleNamespace(reset_time_s=30))
        def invoke(rec, cfg, processors):
            rec.log_say('Warmup Record.')
            rec.record_loop(dataset=None)
            rec.log_say('Recording episode 0')
            rec.record_loop(dataset='dataset', telemetry='telemetry')
            rec.log_say('Stop recording', blocking=True)
            self.assertTrue(all(not child.communications for child in self.children))
            trace.append('devices_cleaned')
            rec.log_say('Exiting')
            return 'done'
        result = feedback.record_with_feedback(invoke, module, cfg, None, clock_session=Clock())
        self.assertEqual(result, 'done')
        self.assertEqual(trace, ['warmup', ('loop',None), 'begin', ('loop','dataset'),
                                 ('end','call',False), 'devices_cleaned'])
        self.assertIs(module.log_say, old_say)
        self.assertIs(module.record_loop, old_loop)
        self.assertEqual([command[-1] for command in self.commands],
                         ['Warmup recording','Start recording episode 0',
                          'Stop recording','Recording finished'])
        self.assertTrue(all(child.communications for child in self.children))


if __name__ == '__main__':
    unittest.main()
