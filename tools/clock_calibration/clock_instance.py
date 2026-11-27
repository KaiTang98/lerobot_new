"""Process-owned Windows mutexes; importing this module has no OS side effects."""
import hashlib
import ipaddress
import sys


WAIT_OBJECT_0 = 0
WAIT_ABANDONED = 0x80
WAIT_TIMEOUT = 0x102
WAIT_FAILED = 0xFFFFFFFF


class _WindowsKernel:
    def __init__(self):
        if sys.platform != 'win32':
            raise RuntimeError('The responder instance guard requires Windows')
        import ctypes
        from ctypes import wintypes
        self.ctypes = ctypes
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self.kernel.ReleaseMutex.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL

    def create(self, name):
        # Existing objects do not transfer ownership. Always acquire explicitly.
        return self.kernel.CreateMutexW(None, False, name)

    def wait(self, handle):
        return self.kernel.WaitForSingleObject(handle, 0)

    def release(self, handle):
        return self.kernel.ReleaseMutex(handle)

    def close(self, handle):
        return self.kernel.CloseHandle(handle)

    def error(self):
        return self.ctypes.WinError(self.ctypes.get_last_error())


class WindowsMutex:
    """Nonblocking owned mutex. Optional kernel adapter supports offline tests.

    The adapter exposes create(name), wait(handle), release(handle), close(handle)
    and error(). Win32 functions are loaded only when entering the context.
    """
    def __init__(self, name, kernel=None):
        if not isinstance(name, str) or not name.startswith('Local\\') or len(name) > 240:
            raise ValueError('Use a short Local namespace mutex name')
        if '\x00' in name:
            raise ValueError('Mutex name contains a null byte')
        self.name = name
        self.kernel = kernel
        self.handle = None
        self.owned = False
        self.abandoned = False

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError('Mutex context cannot be entered twice')
        if self.kernel is None:
            self.kernel = _WindowsKernel()
        handle = self.kernel.create(self.name)
        if not handle:
            raise self.kernel.error()
        self.handle = handle
        try:
            status = self.kernel.wait(handle)
            if status == WAIT_TIMEOUT:
                raise RuntimeError('Another instance is already running: ' + self.name)
            if status not in (WAIT_OBJECT_0, WAIT_ABANDONED):
                if status == WAIT_FAILED:
                    raise self.kernel.error()
                raise RuntimeError('Unexpected mutex wait result: ' + str(status))
            self.owned = True
            self.abandoned = status == WAIT_ABANDONED
            return self
        except BaseException:
            # This handle is ours, but the mutex ownership may belong to another
            # process. Never release a mutex that we did not acquire.
            self.kernel.close(handle)
            self.handle = None
            raise

    def __exit__(self, exc_type, exc, traceback):
        cleanup_error = None
        if self.handle is not None:
            try:
                if self.owned and not self.kernel.release(self.handle):
                    cleanup_error = self.kernel.error()
            finally:
                self.owned = False
                try:
                    if not self.kernel.close(self.handle) and cleanup_error is None:
                        cleanup_error = self.kernel.error()
                finally:
                    self.handle = None
        if cleanup_error is not None:
            if exc_type is None:
                raise cleanup_error
            print('Mutex cleanup also failed: ' + str(cleanup_error), file=sys.stderr)
        return False


def responder_guard(bind, peer, port, kernel=None):
    """Share one responder slot for the same endpoints and protocol port."""
    local = str(ipaddress.IPv4Address(bind))
    remote = str(ipaddress.IPv4Address(peer))
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('Invalid clock port')
    identity = ('%s|%s|%d' % (local, remote, port)).encode('ascii')
    key = hashlib.sha256(identity).hexdigest()[:24]
    return WindowsMutex('Local\\DensoClockResponder_v1_' + key, kernel=kernel)
