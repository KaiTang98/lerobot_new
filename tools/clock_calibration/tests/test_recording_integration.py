"""Offline launcher/association tests; never import the LeRobot device modules."""
import copy
from dataclasses import dataclass, field
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS/'clock_calibration'))
import clock_alignment as alignment
import clock_calibration as cli
import clock_model as cm
import clock_protocol as cp
import clock_recording as recording
import clock_worker as worker


def forbid_external(event, args):
    if event in ('socket.__new__', 'socket.connect', 'socket.bind', 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('Offline integration test attempted external access: '+event)


sys.addaudithook(forbid_external)
SID, CALL, AID = 'a'*32, 'b'*32, 'c'*32
U0, W0 = 500_000_000_000, 900_000_000_000
CUTOFF = U0+5_000_000_000


def stamps():
    return [cm.Exchange(SID, i, U0+i*20_000_000, W0+i*20_000_000+50_000,
                        W0+i*20_000_000+60_000, U0+i*20_000_000+160_000,
                        U0+i*20_000_000+161_000) for i in range(250)]


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TempTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='clock_integration_')
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)


class ConfigTests(TempTest):
    def test_explicit_opt_in_and_scope(self):
        cfg = types.SimpleNamespace(dataset=types.SimpleNamespace(num_episodes=1, episode_time_s=60, reset_time_s=0),
                                    robot=types.SimpleNamespace(record_telemetry=True))
        path = self.root/'config.json'
        config = dict(schema='clock_recording.v1', enabled=True, bind='169.254.55.222',
                      peer='169.254.55.221', port=33684, connect_timeout_s=1)
        path.write_bytes(cp.encode_json(config))
        self.assertEqual(recording.load_config(path, cfg), config)
        cfg.dataset.num_episodes = 2
        with self.assertRaises(ValueError): recording.load_config(path, cfg)
        cfg.dataset.reset_time_s = 30
        self.assertEqual(recording.load_config(path, cfg), config)
        cfg.dataset.num_episodes = 50
        self.assertEqual(recording.load_config(path, cfg), config)
        cfg.dataset.reset_time_s = 600
        with self.assertRaises(ValueError): recording.load_config(path, cfg)
        cfg.dataset.reset_time_s = 30
        cfg.dataset.num_episodes = 51
        with self.assertRaises(ValueError): recording.load_config(path, cfg)
        config['enabled'] = False
        path.write_bytes(cp.encode_json(config))
        self.assertFalse(recording.load_config(path, cfg)['enabled'])

    def test_long_episode_missing_telemetry_and_invalid_settings(self):
        cfg = types.SimpleNamespace(dataset=types.SimpleNamespace(num_episodes=1, episode_time_s=61, reset_time_s=0),
                                    robot=types.SimpleNamespace(record_telemetry=True))
        good = dict(schema='clock_recording.v1', enabled=True, bind='169.254.55.222',
                    peer='169.254.55.221', port=33684, connect_timeout_s=1)
        path = self.root/'config.json'; path.write_bytes(cp.encode_json(good))
        with self.assertRaises(ValueError): recording.load_config(path, cfg)
        cfg.dataset.episode_time_s=60; cfg.robot.record_telemetry=False
        with self.assertRaises(ValueError): recording.load_config(path, cfg)
        cfg.robot.record_telemetry=True
        for patch_fields in ({'port':12345}, {'connect_timeout_s':float('inf')}, {'enabled':1}, {'unknown':1}):
            bad={**good,**patch_fields}
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError): recording.load_config(path, cfg)


class PhaseTests(unittest.TestCase):
    def make_state(self):
        state=worker.PhaseState(SID)
        state.event({'event':'warmup','local_ns':U0}, U0+1)
        state.replies.samples.extend(stamps())
        return state

    def test_freeze_at_parent_boundary_not_worker_receipt(self):
        state=self.make_state()
        state.event({'event':'record_begin','local_ns':CUTOFF,'call_id':CALL}, CUTOFF+100_000_000)
        self.assertEqual(state.calibration['cutoff_ns'], CUTOFF)
        self.assertEqual(state.calibration, cm.fit(stamps(), CUTOFF, SID))

    def test_second_attempt_gets_new_model_and_keeps_legacy_first(self):
        state=self.make_state()
        state.event({'event':'record_begin','local_ns':CUTOFF,'call_id':CALL},CUTOFF)
        original=copy.deepcopy(state.calibration)
        state.event({'event':'record_end','local_ns':CUTOFF+1,'call_id':CALL},CUTOFF+1)
        state.event({'event':'record_begin','local_ns':CUTOFF+2,'call_id':'d'*32},CUTOFF+2)
        self.assertEqual(state.calibration, original)
        self.assertEqual(state.call_id, CALL)
        self.assertEqual(len(state.calibrations), 2)
        self.assertNotEqual(state.calibrations[1]['calibration']['calibration_id'], original['calibration_id'])
        self.assertEqual(state.active_call_id, 'd'*32)

    def test_missing_warmup_is_rejected_as_bad_phase_order(self):
        state=worker.PhaseState(SID)
        with self.assertRaises(ValueError):
            state.event({'event':'record_begin','local_ns':CUTOFF,'call_id':CALL},CUTOFF)

    def test_future_phase_rejected(self):
        with self.assertRaises(ValueError):
            worker.PhaseState(SID).event({'event':'warmup','local_ns':U0+1},U0)

    def test_disconnection_conservatively_invalidates_active_attempt(self):
        state=self.make_state()
        state.event({'event':'record_begin','local_ns':CUTOFF,'call_id':CALL},CUTOFF)
        state.invalidate()
        self.assertEqual(state.invalid_after_ns, CUTOFF)

    def test_capacity_bounded_for_long_warmup(self):
        r=cp.Replies(SID,capacity=2000)
        for i in range(2000): r.sent(i,i)
        with self.assertRaises(ValueError): r.sent(2000,2000)


class NotificationTests(TempTest):
    def test_boundary_notifications_do_not_wait_for_worker(self):
        s=recording.ClockSession({},self.root)
        class IPC:
            def send(self, raw): return len(raw)
        s.ipc=IPC()
        dataset=types.SimpleNamespace(num_episodes=0)
        telemetry=types.SimpleNamespace(run_id='telemetry-id',path=self.root/'telemetry.jsonl')
        s.warmup(); call=s.begin(dataset,telemetry); s.end(call)
        self.assertEqual([e['event'] for e in s.events],['warmup','record_begin','record_end'])
        self.assertEqual(s.failures,[])
        self.assertIsNone(s.process)

    def test_full_ipc_queue_and_metadata_failure_do_not_raise(self):
        s=recording.ClockSession({},self.root)
        class IPC:
            def send(self, raw): raise BlockingIOError('full')
        s.ipc=IPC()
        s.warmup(); s.end(s.begin(None,None))
        self.assertGreater(len(s.failures),0)

    def test_owned_process_cleanup_is_bounded_and_idempotent(self):
        s=recording.ClockSession({},self.root)
        s.out.mkdir()
        trace=[]
        class Child:
            returncode=-15
            def wait(self, timeout):
                trace.append(('wait',timeout))
                if len(trace)==1: raise subprocess.TimeoutExpired('owned',timeout)
            def terminate(self): trace.append(('terminate',))
        s.process=Child()
        s.finish(align=False); first=list(trace); s.finish(align=False)
        self.assertEqual(trace,first)
        self.assertIn(('terminate',),trace)
        self.assertTrue((s.out/'parent_result.json').exists())


class FeedbackTests(unittest.TestCase):
    def run_feedback(self, enabled=False, fail_hook=False, interrupt=False):
        module=module_from(TOOLS/'recording_launcher/record_feedback.py','feedback_under_test')
        trace=[]
        class Feedback:
            def __init__(self,*args): pass
            def log_say(self,text,*args,**kwargs): trace.append(('say',text))
            def notify(self,*args,**kwargs): trace.append(('cue',args))
            def reap(self,*args,**kwargs): trace.append(('reap',))
        module.PhaseFeedback=Feedback
        clock_trace=[]
        class Clock:
            failures=[]
            def warmup(self):
                clock_trace.append('warmup')
                if fail_hook: raise OSError('clock')
            def begin(self,*args):
                clock_trace.append('begin')
                if fail_hook: raise OSError('clock')
                return CALL
            def end(self,call,failed=False): clock_trace.append(('end',failed))
        def loop(**kwargs):
            trace.append(('loop',kwargs['dataset']))
            trace.extend([('observation',1),('action',{'x':2})])
            if interrupt and kwargs['dataset'] is not None: raise KeyboardInterrupt()
            return 'result'
        old_say=lambda *args:None
        rec=types.SimpleNamespace(log_say=old_say, record_loop=loop)
        def invoke(rec,cfg,processors):
            rec.log_say('Warmup Record.')
            rec.record_loop(dataset=None)
            rec.log_say('Recording episode 0')
            return rec.record_loop(dataset='dataset',telemetry='telemetry')
        try:
            with patch('sys.stdout',new=io.StringIO()):
                result=module.record_with_feedback(invoke,rec,types.SimpleNamespace(play_sounds=False),None,
                                                   clock_session=Clock() if enabled else None)
            self.assertEqual(result,'result')
        except KeyboardInterrupt:
            self.assertTrue(interrupt)
        self.assertIs(rec.record_loop,loop)
        self.assertIs(rec.log_say,old_say)
        return trace,clock_trace

    def test_disabled_and_enabled_device_trace_identical(self):
        plain,_=self.run_feedback()
        enabled,notifications=self.run_feedback(enabled=True)
        self.assertEqual(plain,enabled)
        self.assertEqual(notifications,['warmup','begin',('end',False)])

    def test_hook_failure_keeps_device_loop_and_cleanup(self):
        plain,_=self.run_feedback()
        failed,_=self.run_feedback(enabled=True,fail_hook=True)
        self.assertEqual(plain,failed)

    def test_interrupt_propagates_and_marks_failed_loop(self):
        _,notifications=self.run_feedback(enabled=True,interrupt=True)
        self.assertEqual(notifications[-1],('end',True))


class AssociationTests(TempTest):
    def fixture(self, rerecord=False, expired=False, complete=True):
        dataset=self.root/'dataset'
        self.out=self.root/'clock_calibration'; self.out.mkdir()
        self.path=dataset/'telemetry'/'test_run'/'telemetry.jsonl'
        self.path.parent.mkdir(parents=True)
        self.cal=cm.fit(stamps(),CUTOFF,SID)
        rows=[{'event':'run_start','run_id':'test_run'}]
        events=[]
        for attempt in range(2 if rerecord else 1):
            aid=AID if attempt==0 else 'd'*32
            call=CALL if attempt==0 else 'e'*32
            begin=CUTOFF+attempt*10_000_000_000
            events.append(dict(event='record_begin',call_id=call,local_ns=begin,telemetry_run_id='test_run',
                               telemetry_path=str(self.path),episode_index=0))
            rows.append(dict(event='episode_start',run_id='test_run',episode_attempt_id=aid,
                             episode_index=0,recorded_ns=begin-1000))
            last=begin
            for frame in range(2):
                at=begin+10_000_000+frame*33_333_333
                if expired and frame==1: at=CUTOFF+60_000_000_001
                if frame==0:
                    rows.append(dict(event='episode_time_origin',run_id='test_run',episode_attempt_id=aid,
                                     episode_index=0,episode_origin_ns=at))
                old_w=W0+(at-U0)-8_000_000
                packet={'state_read_timing':{'clock':'windows_qpc','start_ns':old_w,'end_ns':old_w+1000},
                        'intime_telemetry':{'status':'ok','read_start_mono_ns':old_w+2000,'read_end_mono_ns':old_w+3000}}
                obs={'read_end_ns':at,'transport':{'received_ns':at-3_000_000,'raw_packet':packet}}
                rows.append(dict(event='frame',run_id='test_run',episode_attempt_id=aid,episode_index=0,
                                 frame_index=frame,observation_time_ns=at,telemetry={'observation':obs}))
                last=at
            outcome='episode_discarded' if rerecord and attempt==0 else 'episode_saved'
            rows.append(dict(event=outcome,run_id='test_run',episode_attempt_id=aid,episode_index=0,frame_count=2))
            events.append(dict(event='record_end',call_id=call,local_ns=last+1_000_000,loop_failed=False))
        cp.write_jsonl(self.path,rows)
        if complete:
            cp.write_json(self.path.with_name('completion.json'),dict(telemetry_complete=True,run_id='test_run',
                          log_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),log_bytes=self.path.stat().st_size))
        cp.write_json(self.out/'calibration.json',self.cal)
        cp.write_json(self.out/'worker_result.json',dict(status='completed',calibration_call_id=CALL,invalid_after_ns=None))
        cp.write_json(self.out/'parent_result.json',dict(session_id=SID,failures=[]))
        cp.write_jsonl(self.out/'parent_events.jsonl',events)
        return dataset

    def test_complete_unique_mapping_preserves_original(self):
        dataset=self.fixture(); original=self.path.read_bytes()
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['status'],'ok')
        self.assertEqual(result['mapped_saved_frames'],2)
        frames=list(cp.read_jsonl(self.out/'aligned_timestamps.jsonl'))
        self.assertEqual(frames[0]['episode_attempt_id'],AID)
        self.assertGreater(frames[0]['windows_read_to_receive_ms'],4.)
        self.assertEqual(frames[0]['receive_to_observation_ms'],3.)
        self.assertEqual(self.path.read_bytes(),original)

    def test_rerecord_same_episode_index_cannot_reuse_model(self):
        dataset=self.fixture(rerecord=True)
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['mapped_saved_frames'],0)
        frames=list(cp.read_jsonl(self.out/'aligned_timestamps.jsonl'))
        self.assertEqual(frames[2]['status'],'attempt_not_calibrated')
        self.assertEqual(frames[0]['episode_outcome'],'discarded')

    def test_expired_tail_is_marked_without_extending_model(self):
        dataset=self.fixture(expired=True)
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['mapped_saved_frames'],1)
        self.assertEqual(result['frame_status_counts']['expired'],1)

    def test_incomplete_source_is_not_claimed_valid(self):
        dataset=self.fixture(complete=False)
        result=alignment.align_run(self.out,dataset)
        self.assertFalse(result['input_complete'])
        self.assertEqual(result['mapped_saved_frames'],0)

    def test_notification_error_marks_frames_unmapped(self):
        dataset=self.fixture()
        (self.out/'parent_result.json').write_bytes(cp.encode_json({'session_id':SID,'failures':['queue full']}))
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['frame_status_counts']['clock_worker_or_notification_failed'],2)

    def test_wrong_boundary_is_not_guessed(self):
        dataset=self.fixture()
        events=list(cp.read_jsonl(self.out/'parent_events.jsonl'))
        events[0]['local_ns']+=1
        (self.out/'parent_events.jsonl').write_bytes(b''.join(cp.encode_json(x)+b'\n' for x in events))
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['frame_status_counts']['calibration_boundary_or_session_mismatch'],2)

    def test_ambiguous_attempt_association_is_rejected(self):
        dataset=self.fixture()
        events=list(cp.read_jsonl(self.out/'parent_events.jsonl'))
        events[0]['episode_index']=1
        (self.out/'parent_events.jsonl').write_bytes(b''.join(cp.encode_json(x)+b'\n' for x in events))
        result=alignment.align_run(self.out,dataset)
        self.assertEqual(result['frame_status_counts']['association_failed'],2)

    def test_output_cannot_overwrite_previous_alignment(self):
        dataset=self.fixture()
        alignment.align_run(self.out,dataset)
        with self.assertRaises(FileExistsError): alignment.align_run(self.out,dataset)


class HoldProtocolTests(unittest.TestCase):
    def test_hold_remains_active_after_last_probe_and_sixty_second_recording(self):
        from test_clock_calibration import Clock, BytesSocket, control_bytes
        clock=Clock()
        ctrl=BytesSocket(control_bytes({'op':'hold','session_id':SID,'seconds':120})+
                         control_bytes({'op':'done','session_id':SID}))
        udp=BytesSocket(cp.pack(1,SID,0,U0),chunk=cp.SIZE)
        udp.send=lambda raw: (udp.sent.extend(raw) or len(raw))
        steps=iter([(0,[ctrl]),(7,[udp]),(60,[]),(0,[ctrl])])
        def ready(*args):
            seconds,sockets=next(steps)
            clock.sleep(seconds)
            return sockets,[],[]
        result=cli.serve_replies(ctrl,udp,SID,now=clock.now,ready=ready)
        self.assertEqual(result['replied'],1)
        self.assertIn(b'held',bytes(ctrl.sent))

    def test_hold_still_has_finite_idle_deadline(self):
        from test_clock_calibration import Clock, BytesSocket, control_bytes
        clock=Clock()
        ctrl=BytesSocket(control_bytes({'op':'hold','session_id':SID,'seconds':120}))
        turns=[]
        def ready(*args):
            turns.append(1)
            if len(turns)==1: return [ctrl],[],[]
            clock.sleep(121)
            return [],[],[]
        with self.assertRaises(TimeoutError):
            cli.serve_replies(ctrl,object(),SID,now=clock.now,ready=ready)


@dataclass
class FakeRobotConfig:
    type: str='denso_robotiq'
    hardware_enabled: bool=True
    gripper_speed: int=50
    gripper_force: int=50
    diagnostics_path: object=None
    cameras: dict=field(default_factory=dict)
    record_telemetry: bool=True


@dataclass
class FakeDatasetConfig:
    root: object=None
    push_to_hub: bool=False
    num_episodes: int=1
    episode_time_s: float=60
    reset_time_s: float=0


@dataclass
class FakeTeleopConfig:
    type: str='bi_quest_haptics'


@dataclass
class FakeConfig:
    robot: FakeRobotConfig=field(default_factory=FakeRobotConfig)
    dataset: FakeDatasetConfig=field(default_factory=FakeDatasetConfig)
    teleop: FakeTeleopConfig=field(default_factory=FakeTeleopConfig)
    policy: object=None
    resume: bool=False
    play_sounds: bool=False


class LauncherMainTests(TempTest):
    def exercise(self, *, enabled=False, check=False, preflight_failure=False, record_failure=False):
        here=self.root/('run_'+str(len(list(self.root.iterdir())))); here.mkdir()
        source=here/'collect_red_basket.yaml'; source.write_text('test fixture')
        config=here/'clock.json'
        config.write_bytes(cp.encode_json(dict(schema='clock_recording.v1',enabled=True,
            bind='169.254.55.222',peer='169.254.55.221',port=33684,connect_timeout_s=1)))
        launcher=module_from(TOOLS/'recording_launcher/start_record.py','launcher_under_test')
        feedback=module_from(TOOLS/'recording_launcher/record_feedback.py','feedback_under_test')
        launcher.HERE=here; launcher.PROJECT=TOOLS.parent
        trace=[]
        launcher.snapshot_code=lambda run: trace.append('snapshot')
        class Device:
            def __init__(self,name):
                self.name=name; self.is_connected=False; trace.append(name+'.construct')
            def connect(self): self.is_connected=True; trace.append(self.name+'.connect')
            def disconnect(self): self.is_connected=False; trace.append(self.name+'.disconnect')
        class Clock:
            def __init__(self,*args): trace.append('clock.construct')
            def start(self):
                trace.append('clock.start')
                if preflight_failure: raise RuntimeError('preflight fixture')
            def finish(self): trace.append('clock.finish')
        cfg=FakeConfig()
        rec=types.ModuleType('lerobot.scripts.lerobot_record')
        rec.RecordConfig=FakeConfig
        rec.make_robot_from_config=lambda cfg:Device('robot')
        rec.make_teleoperator_from_config=lambda cfg:Device('teleop')
        rec.make_teleop_robot_processors=lambda *args:None
        def record(config):
            robot=rec.make_robot_from_config(config.robot)
            teleop=rec.make_teleoperator_from_config(config.teleop)
            robot.connect(); teleop.connect()
            trace.extend(['read_observation','send_unchanged_action'])
            if record_failure: raise RuntimeError('record fixture')
        rec.record=record
        fake_modules={}
        for name in ('draccus','lerobot','lerobot.robots','lerobot.robots.denso_robotiq',
                     'lerobot.robots.denso_robotiq.quest_processor','lerobot.scripts'):
            fake_modules[name]=types.ModuleType(name)
        fake_modules['draccus'].parse=lambda *args,**kwargs:cfg
        fake_modules['lerobot.robots.denso_robotiq'].register=lambda:None
        fake_modules['lerobot.robots.denso_robotiq.quest_processor'].make_processors=lambda *args:trace.append('processors')
        fake_modules['lerobot.scripts'].lerobot_record=rec
        fake_modules['lerobot.scripts.lerobot_record']=rec
        fake_modules['record_feedback']=feedback
        feedback.record_with_feedback=lambda invoke,mod,cfg,processors,clock_session=None:invoke(mod,cfg,processors)
        args=['start_record.py','--config',str(source)]
        if enabled: args+=['--clock-config',str(config)]
        if check: args+=['--check']
        failure=None
        with patch.dict(sys.modules,fake_modules), patch.object(recording,'ClockSession',Clock), \
             patch.object(sys,'argv',args), patch.object(sys,'path',list(sys.path)), \
             patch.object(sys,'stdout',io.StringIO()),patch.object(sys,'stderr',io.StringIO()):
            try: launcher.main()
            except RuntimeError as exc: failure=str(exc)
        return trace,failure

    def test_optional_mode_preserves_device_sequence(self):
        old,err=self.exercise()
        new,err2=self.exercise(enabled=True)
        self.assertIsNone(err); self.assertIsNone(err2)
        self.assertEqual(old,[v for v in new if not v.startswith('clock.')])
        self.assertLess(new.index('snapshot'),new.index('clock.start'))
        self.assertLess(new.index('clock.start'),new.index('robot.construct'))
        self.assertGreater(new.index('clock.finish'),new.index('robot.disconnect'))

    def test_preflight_failure_does_not_construct_devices(self):
        trace,error=self.exercise(enabled=True,preflight_failure=True)
        self.assertEqual(error,'preflight fixture')
        self.assertFalse(any(v.startswith(('robot.','teleop.')) for v in trace))
        self.assertEqual(trace[-1],'clock.finish')

    def test_record_failure_cleans_devices_before_clock(self):
        trace,error=self.exercise(enabled=True,record_failure=True)
        self.assertEqual(error,'record fixture')
        self.assertEqual(trace[-3:],['teleop.disconnect','robot.disconnect','clock.finish'])

    def test_check_does_not_start_clock_or_construct_devices(self):
        trace,error=self.exercise(enabled=True,check=True)
        self.assertIsNone(error)
        self.assertEqual(trace,['snapshot','processors'])


if __name__=='__main__':
    unittest.main(verbosity=2)
