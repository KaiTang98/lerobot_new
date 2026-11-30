"""Console filtering and phase cues, independent of robot/control code."""
import subprocess
import shutil
import sys


class QuietTee:
    """Keep all Python output in the log; suppress only known noisy lines."""
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile
        self.buffer = ''
    def write(self, text):
        self.logfile.write(text)
        self.buffer += text
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if not line.startswith(('OBS_PROCESSED KEYS:', 'OBS_PROCESSED TYPES:')):
                self.console.write(line + '\n')
        return len(text)
    def flush(self):
        # Do not emit partial print() calls: a noisy line can arrive in pieces.
        self.console.flush()
        self.logfile.flush()
    def finish(self):
        if self.buffer:
            if not self.buffer.startswith(('OBS_PROCESSED KEYS:', 'OBS_PROCESSED TYPES:')):
                self.console.write(self.buffer)
            self.buffer = ''
        self.flush()
    def isatty(self):
        return False


class PhaseFeedback:
    """Speak the existing LeRobot phases without blocking an active device loop."""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.pending = []
        self.reset_time_s = None

    def speak(self, text, wait=False):
        self.reap()
        if not self.enabled:
            return
        speaker = shutil.which('spd-say')
        if not speaker:
            raise RuntimeError('spd-say is unavailable; run start_record.sh --test-sound')
        if len(self.pending) >= 8:
            raise RuntimeError('Too many pending speech announcements')
        # LeRobot uses spd-say on Linux. --wait keeps the child observable;
        # Popen remains asynchronous unless an explicit audio-only test waits.
        process = subprocess.Popen([speaker, '--wait', '-l', 'en', text],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.pending.append(process)
        if wait:
            self.reap(wait=True)

    def reap(self, wait=False):
        for p in self.pending[:]:
            if wait or p.poll() is not None:
                try:
                    _, error = p.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill(); p.communicate()
                    self.pending.remove(p)
                    raise RuntimeError('Speech playback timed out')
                self.pending.remove(p)
                if p.returncode:
                    raise RuntimeError('Speech playback failed: ' + error.strip())

    def log_say(self, text, play_sounds=True, blocking=False):
        # Preserve the existing callback signature and clock/keyboard events.
        # Even Stop recording occurs before disconnect: never wait here.
        spoken = text
        if text.startswith('Warmup Record'):
            spoken = 'Warmup recording'
            print('\n========== WARMUP RECORDING | Not saved ==========\n', flush=True)
            print('Wait for Start recording before pressing X.', flush=True)
        elif text.startswith('Recording episode'):
            spoken = 'Start recording episode' + text[len('Recording episode'):]
            print('\n========== ' + spoken + ' ==========\n', flush=True)
            print('Right: end capture | Left: discard and re-record | Esc: save and exit | Q: discard and exit', flush=True)
        elif text.startswith('Reset the environment'):
            duration = '' if self.reset_time_s is None else ' (up to %g seconds)' % self.reset_time_s
            print('\n========== RESET THE ENVIRONMENT' + duration + ' | Not saved ==========\n', flush=True)
            print('Enter: finish reset | Left: discard and re-record | Esc: save and exit | Q: discard and exit', flush=True)
            print('Right is ignored during reset. Release a key before using it again.', flush=True)
            print('Reset remains LIVE TELEOPERATION. Y ends teleoperation, not the reset timer.', flush=True)
            print('Allow time for clock calibration; saving/encoding follows reset.', flush=True)
        elif text.startswith('Re-record episode'):
            spoken = 'Discard current episode and re-record'
            print('\n========== RE-RECORD EPISODE | Current attempt discarded ==========\n', flush=True)
        elif text.startswith('Discard current episode and stop recording'):
            spoken = 'Discard current episode and finish batch'
            print('\n========== DISCARD CURRENT EPISODE AND EXIT ==========\n', flush=True)
            print('Discard the current unsaved attempt; keep previously saved episodes.', flush=True)
        elif text.startswith('Save current episode and stop recording'):
            spoken = 'Save current episode and finish batch'
            print('\n========== SAVE CURRENT EPISODE AND EXIT ==========\n', flush=True)
            print('Keep the current attempt and previously saved episodes.', flush=True)
        elif text.startswith('Empty episode discarded'):
            print('\n========== EMPTY EPISODE DISCARDED ==========\n', flush=True)
            print('No frames were saved for this attempt; previously saved episodes are kept.', flush=True)
        elif text.startswith('Stop recording'):
            print('\n========== STOP RECORDING | Disconnecting devices ==========\n', flush=True)
        elif text.startswith('Exiting'):
            spoken = 'Recording finished'
            print('\n========== Recording batch finished ==========\n', flush=True)
        else:
            print('[RECORDING PHASE] ' + text, flush=True)
        if play_sounds and self.enabled:
            self.notify(spoken)

    def notify(self, text, wait=False):
        try:
            self.speak(text, wait=wait)
        except Exception as exc:
            print('[SPEECH WARNING] Use the terminal phase message: ' + str(exc),
                  file=sys.stderr, flush=True)

    def test(self):
        print('AUDIO PREVIEW ONLY: no robot, camera, gripper, Quest or clock connection.', flush=True)
        for text in ('Warmup recording', 'Start recording episode 0', 'Reset the environment',
                     'Discard current episode and re-record',
                     'Save current episode and finish batch',
                     'Discard current episode and finish batch',
                     'Empty episode discarded',
                     'Stop recording', 'Recording finished'):
            print('[SPEECH PREVIEW] ' + text, flush=True)
            self.speak(text, wait=True)
        print('Preview completed. Confirm speech is audible on the selected Ubuntu output.', flush=True)


def record_with_feedback(invoke, module, cfg, processors, clock_session=None):
    old_say = module.log_say
    old_loop = module.record_loop
    feedback = PhaseFeedback(cfg.play_sounds)
    feedback.reset_time_s = getattr(getattr(cfg, 'dataset', None), 'reset_time_s', None)
    def clock_call(method, *args, **kwargs):
        try:
            return getattr(clock_session, method)(*args, **kwargs)
        except Exception as exc:
            # Optional metadata must not interrupt the existing device loop.
            try:
                clock_session.failures.append('Clock phase hook failed: ' + repr(exc))
            except Exception:
                pass
            return None
    def say(text, *args, **kwargs):
        if text.startswith('Warmup Record'):
            clock_call('warmup')
        return feedback.log_say(text, *args, **kwargs)
    def loop(*args, **kwargs):
        recording = kwargs.get('dataset') is not None
        call_id = None
        if recording and clock_session is not None:
            call_id = clock_call('begin', kwargs.get('dataset'), kwargs.get('telemetry'))
        try:
            result = old_loop(*args, **kwargs)
        finally:
            if recording and clock_session is not None:
                clock_call('end', call_id, failed=sys.exc_info()[0] is not None)
        if recording:
            print('\n========== Episode capture ended; reset may follow before save/encoding ==========\n', flush=True)
        return result
    module.log_say = feedback.log_say if clock_session is None else say
    module.record_loop = loop
    try:
        result = invoke(module, cfg, processors)
        return result
    finally:
        module.log_say = old_say
        module.record_loop = old_loop
        try:
            feedback.reap(wait=True)
        except Exception as exc:
            print('[SPEECH WARNING] ' + str(exc), file=sys.stderr, flush=True)
