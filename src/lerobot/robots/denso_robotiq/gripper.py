"""One serial owner, bounded latest-target mailbox, measured raw position.

No reset, activation or calibration motion is performed. The user must prepare
the already-tested gripper separately. Raw position avoids inventing mm calibration.
"""
import threading
import time


class RobotiqIO:
    def __init__(self, config):
        # Lazy hardware import, reached only by explicit connect().
        from pyrobotiqgripper import RobotiqGripper
        self.driver = RobotiqGripper(portname=config.gripper_port)
        self.driver.serial.timeout = config.io_timeout_s
        self.driver.serial.write_timeout = config.io_timeout_s
        self.speed, self.force = config.gripper_speed, config.gripper_force

    def read(self):
        self.driver.readAll()
        d = self.driver.paramDic
        if d['gACT'] != 1 or d['gSTA'] != 3:
            raise RuntimeError('Gripper is not activated; candidate never auto-activates')
        if d['gFLT'] != 0:
            raise RuntimeError(f"Robotiq fault gFLT={d['gFLT']}")
        return {'position_raw':int(d['gPO']), 'object_status':int(d['gOBJ']),
                'request_echo_raw':int(d['gPR'])}

    def set_target(self, closed):
        # Same register command as the inspected pyrobotiqgripper.goTo(), without
        # its blocking motion-completion loop. Also avoids open() swapping speed/force.
        self.driver.write_registers(1000,[0x0900,255 if closed else 0,
                                          (self.speed<<8)|self.force])

    def close(self):
        self.driver.serial.close()


class GripperWorker:
    def __init__(self, config, backend_factory=None):
        self.config = config
        self.backend_factory = backend_factory or (lambda: RobotiqIO(config))
        self.condition = threading.Condition()
        self.stop = False
        self.ready = threading.Event()
        self.thread = None
        self.pending = None
        self.requested_revision = 0
        self.requested_goal = None
        self.written_revision = 0
        self.error = None
        self.feedback = None

    def connect(self):
        self.thread = threading.Thread(target=self._run,daemon=True,name='robotiq-serial')
        self.thread.start()
        if not self.ready.wait(self.config.connect_timeout_s):
            self.close()
            raise TimeoutError('Gripper connection timeout')
        self.snapshot()

    def submit(self, revision, closed):
        if type(revision) is not int or revision<0 or closed not in (0,1):
            raise ValueError('Invalid gripper request')
        with self.condition:
            if self.error:
                raise RuntimeError('Gripper worker failed') from self.error
            if self.stop:
                raise RuntimeError('Gripper worker closed')
            if revision < self.requested_revision:
                raise ValueError('Gripper revision moved backwards')
            if revision == self.requested_revision:
                if revision and self.requested_goal != closed:
                    raise ValueError('Same gripper revision with conflicting target')
                return  # revision zero never issues startup motion
            self.requested_revision, self.requested_goal = revision, closed
            self.pending = (revision, closed)  # replace pending, never accumulate a queue
            self.condition.notify_all()

    def _run(self):
        backend = None
        try:
            backend = self.backend_factory()
            while True:
                with self.condition:
                    if self.stop:
                        break
                    target, self.pending = self.pending, None
                if target is not None:
                    backend.set_target(target[1])
                    with self.condition:
                        self.written_revision = target[0]  # write success, NOT motion completion
                started = time.monotonic_ns()
                sample = backend.read()
                completed = time.monotonic_ns()
                with self.condition:
                    self.feedback = (dict(sample), started, completed)
                    self.ready.set()
                    if self.pending is None and not self.stop:
                        self.condition.wait(timeout=1/self.config.gripper_poll_hz)
        except Exception as exc:
            with self.condition:
                self.error = exc
            self.ready.set()
        finally:
            if backend is not None:
                backend.close()

    def snapshot(self):
        with self.condition:
            if self.error:
                raise RuntimeError('Gripper I/O failed') from self.error
            if self.feedback is None:
                raise RuntimeError('No measured gripper feedback')
            data, started, completed = self.feedback
            written = self.written_revision
        age = (time.monotonic_ns()-completed)/1e9
        if age>self.config.max_gripper_age_s:
            raise TimeoutError('Gripper feedback expired')
        return dict(data), started, completed, age, written

    def close(self):
        with self.condition:
            self.stop = True
            self.pending = None
            self.condition.notify_all()
        if self.thread:
            self.thread.join(timeout=self.config.connect_timeout_s)
            if self.thread.is_alive():
                raise TimeoutError('Serial thread did not exit; no new session should be started')
