"""Console filtering and phase cues, independent of robot/control code."""
from pathlib import Path
import subprocess
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent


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
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.pending = []
    def cue(self, name, wait=False):
        self.reap()
        if not self.enabled:
            return
        player = shutil.which('paplay')
        wav = HERE / 'sounds' / (name + '.wav')
        if not player or not wav.is_file():
            raise RuntimeError('Audio cue unavailable; run start_record.sh --test-sound first')
        process = subprocess.Popen([player, str(wav)], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, text=True)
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
                    raise RuntimeError('Audio playback timed out')
                self.pending.remove(p)
                if p.returncode:
                    raise RuntimeError('Audio playback failed: ' + error.strip())
    def log_say(self, text, play_sounds=True, blocking=False):
        # Same signature as LeRobot's callback, replaced in this process only.
        if text.startswith('Warmup Record'):
            print('\n========== 预热中：先不要按 X，等待双提示音 ==========\n', flush=True)
            self.notify('warmup')
        elif text.startswith('Recording episode'):
            print('\n========== ' + text + ' | 正式录制：现在可以按 X 开始 ==========\n', flush=True)
            self.notify('start')
        elif text.startswith('Stop recording'):
            print('\n========== 数据已保存，正在断开设备 ==========\n', flush=True)
        elif text.startswith('Exiting'):
            print('\n========== 本条录制结束 ==========\n', flush=True)
        else:
            print('[录制阶段] ' + text, flush=True)
    def notify(self, name, wait=False):
        try:
            self.cue(name, wait=wait)
        except Exception as exc:
            print('[声音提示失败，请以终端提示为准] ' + str(exc), file=sys.stderr, flush=True)
    def test(self):
        for name, label in [('warmup','一声低音：预热'), ('start','两声高音：正式录制开始'), ('saved','三声提示音：保存结束')]:
            print(label, flush=True)
            self.cue(name, wait=True)
            time.sleep(.5)
        print('音频播放命令完成；是否能听到取决于 Ubuntu 当前输出设备。', flush=True)


def record_with_feedback(invoke, module, cfg, processors, clock_session=None):
    old_say = module.log_say
    old_loop = module.record_loop
    feedback = PhaseFeedback(cfg.play_sounds)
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
            print('\n========== 本条采集已结束，正在保存/编码，请等待 ==========\n', flush=True)
        return result
    module.log_say = feedback.log_say if clock_session is None else say
    module.record_loop = loop
    try:
        result = invoke(module, cfg, processors)
        feedback.notify('saved', wait=True)
        return result
    finally:
        module.log_say = old_say
        module.record_loop = old_loop
        try:
            feedback.reap(wait=True)
        except Exception as exc:
            print('[声音提示失败] ' + str(exc), file=sys.stderr, flush=True)
