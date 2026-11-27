"""Fake Win32 tests: no sockets, DLLs, robot modules, or real mutex calls."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import clock_instance as ci


class Kernel:
    def __init__(self, wait=ci.WAIT_OBJECT_0, handle=123, release=True, close=True):
        self.wait_result = wait
        self.handle = handle
        self.release_result = release
        self.close_result = close
        self.calls = []
    def create(self, name):
        self.calls.append(('create', name))
        return self.handle
    def wait(self, handle):
        self.calls.append(('wait', handle))
        return self.wait_result
    def release(self, handle):
        self.calls.append(('release', handle))
        return self.release_result
    def close(self, handle):
        self.calls.append(('close', handle))
        return self.close_result
    def error(self):
        return OSError('fake Win32 error')


class InstanceTests(unittest.TestCase):
    def test_import_and_construction_do_not_load_kernel(self):
        with patch.object(ci, '_WindowsKernel', side_effect=AssertionError('No OS calls')):
            guard = ci.responder_guard('169.254.55.221', '169.254.55.222', 33684)
            self.assertIsNone(guard.handle)

    def test_acquired_owner_released_and_closed(self):
        kernel = Kernel()
        guard = ci.responder_guard('169.254.55.221', '169.254.55.222', 33684, kernel)
        with guard as entered:
            self.assertIs(entered, guard)
            self.assertTrue(guard.owned)
            self.assertFalse(guard.abandoned)
        self.assertEqual([v[0] for v in kernel.calls], ['create', 'wait', 'release', 'close'])
        self.assertIsNone(guard.handle)

    def test_duplicate_does_not_release_other_owner(self):
        kernel = Kernel(wait=ci.WAIT_TIMEOUT)
        with self.assertRaisesRegex(RuntimeError, 'already running'):
            with ci.WindowsMutex('Local\\Test', kernel):
                self.fail('Duplicate entered')
        self.assertEqual([v[0] for v in kernel.calls], ['create', 'wait', 'close'])

    def test_abandoned_mutex_can_be_recovered(self):
        kernel = Kernel(wait=ci.WAIT_ABANDONED)
        with ci.WindowsMutex('Local\\Test', kernel) as guard:
            self.assertTrue(guard.owned)
            self.assertTrue(guard.abandoned)
        self.assertEqual(kernel.calls[-2:], [('release', 123), ('close', 123)])

    def test_body_error_releases_own_handle(self):
        kernel = Kernel()
        with self.assertRaisesRegex(ValueError, 'body'):
            with ci.WindowsMutex('Local\\Test', kernel):
                raise ValueError('body')
        self.assertEqual(kernel.calls[-2:], [('release', 123), ('close', 123)])

    def test_failed_wait_closes_but_does_not_release(self):
        kernel = Kernel(wait=ci.WAIT_FAILED)
        with self.assertRaises(OSError):
            with ci.WindowsMutex('Local\\Test', kernel):
                self.fail('Failed wait entered')
        self.assertEqual([v[0] for v in kernel.calls], ['create', 'wait', 'close'])

    def test_failed_create_does_not_close_invalid_handle(self):
        kernel = Kernel(handle=0)
        with self.assertRaises(OSError):
            with ci.WindowsMutex('Local\\Test', kernel):
                self.fail('Failed creation entered')
        self.assertEqual([v[0] for v in kernel.calls], ['create'])

    def test_release_error_still_closes(self):
        kernel = Kernel(release=False)
        with self.assertRaises(OSError):
            with ci.WindowsMutex('Local\\Test', kernel):
                pass
        self.assertEqual(kernel.calls[-1], ('close', 123))

    def test_cleanup_does_not_hide_body_failure(self):
        kernel = Kernel(release=False)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaisesRegex(ValueError, 'original'):
            with ci.WindowsMutex('Local\\Test', kernel):
                raise ValueError('original')
        self.assertIn('cleanup also failed', stderr.getvalue())

    def test_identity_is_endpoint_specific_and_filename_safe(self):
        first = ci.responder_guard('169.254.55.221', '169.254.55.222', 33684)
        same = ci.responder_guard('169.254.55.221', '169.254.55.222', 33684)
        other = ci.responder_guard('169.254.55.221', '169.254.55.222', 33685)
        self.assertEqual(first.name, same.name)
        self.assertNotEqual(first.name, other.name)
        self.assertRegex(first.name, r'^Local\\DensoClockResponder_v1_[0-9a-f]{24}$')

    def test_bad_names_addresses_and_ports_rejected_without_kernel(self):
        for name in ('Global\\Test', 'test', 'Local\\bad\x00name'):
            with self.assertRaises(ValueError):
                ci.WindowsMutex(name)
        for port in (True, 0, 80, 65536):
            with self.assertRaises(ValueError):
                ci.responder_guard('169.254.55.221', '169.254.55.222', port)
        with self.assertRaises(ValueError):
            ci.responder_guard('invalid', '169.254.55.222', 33684)

    def test_reenter_while_owned_does_not_recurse_or_release(self):
        kernel = Kernel()
        guard = ci.WindowsMutex('Local\\Test', kernel)
        with guard:
            with self.assertRaisesRegex(RuntimeError, 'twice'):
                guard.__enter__()
            self.assertTrue(guard.owned)
        self.assertEqual([v[0] for v in kernel.calls], ['create', 'wait', 'release', 'close'])


class StandaloneCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline = ROOT.parents[3] / 'clock_launcher_integration_20261125/windows_clock'
        sys.path.append(str(baseline))
        spec = importlib.util.spec_from_file_location('guarded_clock_cli', ROOT / 'clock_calibration.py')
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def arguments(self, command):
        return [command, '--bind', '169.254.55.221', '--peer', '169.254.55.222',
                '--port', '33684', '--out', 'fake-output']

    def test_respond_acquires_guard_before_operation(self):
        events = []
        @contextlib.contextmanager
        def guard(*args):
            events.append(('enter', args))
            try:
                yield
            finally:
                events.append(('exit',))
        def response(*args):
            events.append(('respond',))
            return True
        with patch.object(self.cli, 'new_output', return_value=Path('fake')), \
             patch.object(self.cli, 'source_manifest', return_value={}), \
             patch.object(self.cli, 'write_json'), \
             patch.object(self.cli, 'responder_guard', side_effect=guard), \
             patch.object(self.cli, 'respond_live', side_effect=response):
            self.assertEqual(self.cli.main(self.arguments('respond')), 0)
        self.assertEqual([e[0] for e in events], ['enter', 'respond', 'exit'])

    def test_calibration_does_not_acquire_windows_guard(self):
        with patch.object(self.cli, 'new_output', return_value=Path('fake')), \
             patch.object(self.cli, 'source_manifest', return_value={}), \
             patch.object(self.cli, 'write_json'), \
             patch.object(self.cli, 'responder_guard', side_effect=AssertionError('No Windows guard')), \
             patch.object(self.cli, 'calibrate_live', return_value=True):
            self.assertEqual(self.cli.main(self.arguments('calibrate')), 0)

    def test_duplicate_does_not_start_standalone_responder(self):
        @contextlib.contextmanager
        def guard(*args):
            raise RuntimeError('Another instance')
            yield
        with patch.object(self.cli, 'new_output', return_value=Path('fake')), \
             patch.object(self.cli, 'source_manifest', return_value={}), \
             patch.object(self.cli, 'write_json') as write, \
             patch.object(self.cli, 'responder_guard', side_effect=guard), \
             patch.object(self.cli, 'respond_live') as respond:
            with self.assertRaisesRegex(RuntimeError, 'Another instance'):
                self.cli.main(self.arguments('respond'))
            respond.assert_not_called()
            self.assertEqual(write.call_args.args[1]['status'], 'error')


if __name__ == '__main__':
    unittest.main()
