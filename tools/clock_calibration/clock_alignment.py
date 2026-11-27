"""Offline association and derived timestamps. Never rewrites input telemetry."""
from collections import Counter
import hashlib
from pathlib import Path

from clock_model import convert, integer, session, validate_calibration
from clock_protocol import decode_json, read_jsonl, write_json, write_jsonl


def read_json(path, default=None):
    return decode_json(path.read_bytes()) if path.is_file() else default


def telemetry_rows(path):
    with path.open('rb') as stream:
        while True:
            raw = stream.readline(1_048_577)
            if not raw:
                break
            if len(raw) > 1_048_576 or not raw.endswith(b'\n'):
                raise ValueError('Oversized or incomplete telemetry row')
            row = decode_json(raw)
            if not isinstance(row, dict):
                raise ValueError('Telemetry row must be an object')
            yield row


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_telemetry(path):
    run_id, attempts, order = None, {}, []
    for row in telemetry_rows(path):
        if row['event'] == 'run_start':
            if run_id is not None:
                raise ValueError('Duplicate telemetry run_start')
            run_id = row['run_id']
        if row['run_id'] != run_id:
            raise ValueError('Telemetry run identity mismatch')
        event, attempt_id = row['event'], row.get('episode_attempt_id')
        if event == 'episode_start':
            if attempt_id in attempts or not integer(row.get('recorded_ns')):
                raise ValueError('Duplicate/invalid episode start')
            attempts[attempt_id] = dict(episode_attempt_id=attempt_id, episode_index=row['episode_index'],
                                       start_ns=row['recorded_ns'], count=0, first_ns=None,
                                       last_ns=None, origin_ns=None, outcome='incomplete')
            order.append(attempt_id)
        elif event in ('frame', 'episode_time_origin', 'episode_saved', 'episode_discarded'):
            a = attempts[attempt_id]
            if row['episode_index'] != a['episode_index']:
                raise ValueError('Telemetry attempt index changed')
            if event == 'frame':
                at = row['observation_time_ns']
                if (not integer(at) or row['frame_index'] != a['count']
                        or at != row['telemetry']['observation']['read_end_ns']
                        or a['last_ns'] is not None and at < a['last_ns']):
                    raise ValueError('Telemetry frame identity/time mismatch')
                if a['first_ns'] is None:
                    a['first_ns'] = at
                a['last_ns'] = at
                a['count'] += 1
            elif event == 'episode_time_origin':
                if a['origin_ns'] is not None:
                    raise ValueError('Duplicate episode origin')
                a['origin_ns'] = row['episode_origin_ns']
            else:
                if a['outcome'] != 'incomplete' or row['frame_count'] != a['count']:
                    raise ValueError('Invalid saved/discarded count or lifecycle')
                a['outcome'] = 'saved' if event == 'episode_saved' else 'discarded'
    for a in attempts.values():
        if a['count'] and a['origin_ns'] != a['first_ns']:
            raise ValueError('First observation does not match the episode origin')
    return run_id, [attempts[k] for k in order]


def associate(calls, ends, run_id, attempts):
    if len(calls) != len(attempts):
        raise ValueError('Recording calls and telemetry attempts do not match uniquely')
    result, previous_end = {}, None
    for call, attempt in zip(calls, attempts):
        end = ends.get(call['call_id'])
        begin_ns = call['local_ns']
        if (end is None or call.get('telemetry_run_id') != run_id
                or call.get('episode_index') != attempt['episode_index']
                or not integer(begin_ns) or not integer(end['local_ns'])
                or not attempt['start_ns'] <= begin_ns <= end['local_ns']
                or previous_end is not None and attempt['start_ns'] < previous_end
                or attempt['count'] and not begin_ns <= attempt['first_ns'] <= attempt['last_ns'] <= end['local_ns']):
            raise ValueError('Ambiguous or inconsistent recording/attempt timing')
        result[attempt['episode_attempt_id']] = {**attempt, 'call_id': call['call_id'],
                                                'begin_ns': begin_ns, 'end_ns': end['local_ns'],
                                                'loop_failed': end.get('loop_failed', False)}
        previous_end = end['local_ns']
    return result


def map_interval(calibration, start, end, observation_ns, invalid_after_ns):
    if not integer(start) or not integer(end) or start > end:
        return {'status': 'missing_or_invalid_timestamps', 'ubuntu_ns': None}
    mapped = [convert(calibration, v, observation_ns, calibration['session_id'],
                      invalid_after_ns=invalid_after_ns) for v in (start, end)]
    bad = next((v['status'] for v in mapped if v['status'] != 'ok'), None)
    return dict(status=bad or 'ok', windows_ns=[start, end],
                ubuntu_ns=None if bad else [v['ubuntu_ns'] for v in mapped],
                conditional_projection_ms=None if bad else max(v['conditional_projection_ms'] for v in mapped))


def load_calibrations(out, worker, calls):
    """Load exact per-call models; never fall back from an invalid batch file."""
    if worker.get('schema') == 'clock_recording_worker.v2':
        ids = worker.get('calibration_call_ids')
        if (not isinstance(ids, list) or any(not session(v) for v in ids)
                or len(ids) != len(set(ids))):
            raise ValueError('Invalid or duplicate batch calibration call IDs')
        models = {}
        path = out/'calibrations.jsonl'
        if not path.is_file():
            raise ValueError('Missing batch calibration file')
        for row in read_jsonl(path):
            if not isinstance(row, dict) or set(row) != {'call_id', 'calibration'}:
                raise ValueError('Invalid batch calibration record')
            call_id = row['call_id']
            if not session(call_id) or call_id in models:
                raise ValueError('Invalid or duplicate batch calibration call ID')
            validate_calibration(row['calibration'])
            models[call_id] = row['calibration']
        if set(models) != set(ids) or not set(models).issubset({c['call_id'] for c in calls}):
            raise ValueError('Batch calibration manifest/call identity mismatch')
        return models
    if worker.get('schema') not in (None, 'clock_recording_worker.v1') or (out/'calibrations.jsonl').exists():
        raise ValueError('Unknown or inconsistent clock worker schema')
    calibration = read_json(out/'calibration.json')
    if calibration is None:
        return {}
    validate_calibration(calibration)
    return {worker.get('calibration_call_id'): calibration}


def align_run(out, dataset_root):
    out, dataset_root = Path(out), Path(dataset_root).resolve()
    parent = read_json(out/'parent_result.json', {'failures': ['Missing parent result']})
    worker = read_json(out/'worker_result.json', {})
    events = list(read_jsonl(out/'parent_events.jsonl'))
    calls = [v for v in events if v['event'] == 'record_begin']
    endings = [v for v in events if v['event'] == 'record_end']
    ends = {v['call_id']: v for v in endings}
    if len(ends) != len(endings) or len({v['call_id'] for v in calls}) != len(calls):
        raise ValueError('Duplicate recording call boundary')
    calibration_error = None
    try:
        calibrations = load_calibrations(out, worker, calls)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        calibrations = {}
        calibration_error = str(exc)
    # Current launcher creates one telemetry writer per invocation.
    paths = {v.get('telemetry_path') for v in calls}
    if len(paths) != 1 or None in paths:
        raise ValueError('No unique telemetry path for recording calls')
    path = Path(next(iter(paths))).resolve()
    if dataset_root not in path.parents or path.name != 'telemetry.jsonl':
        raise ValueError('Telemetry path is outside this dataset')
    digest = file_digest(path)
    run_id, attempts = inspect_telemetry(path)
    completion = read_json(path.with_name('completion.json'), {})
    complete = (completion.get('telemetry_complete') is True and completion.get('run_id') == run_id
                and completion.get('log_sha256') == digest and completion.get('log_bytes') == path.stat().st_size)
    association_error = None
    try:
        associations = associate(calls, ends, run_id, attempts)
    except (ValueError, KeyError, TypeError) as exc:
        associations = {}
        association_error = str(exc)
    write_json(out/'attempt_associations.json', {'telemetry_run_id': run_id, 'attempts': associations,
                                               'error': association_error, 'input_complete': complete})
    counts = Counter()
    mapped_saved = saved = total = 0
    outcomes = {a['episode_attempt_id']: a['outcome'] for a in attempts}
    attempt_counts = {a['episode_attempt_id']: Counter() for a in attempts}

    def rows():
        nonlocal mapped_saved, saved, total
        for row in telemetry_rows(path):
            if row['event'] != 'frame':
                continue
            total += 1
            aid = row['episode_attempt_id']
            outcome = outcomes[aid]
            saved += outcome == 'saved'
            at = row['observation_time_ns']
            association = associations.get(aid)
            calibration = calibrations.get(association['call_id']) if association else None
            status = 'ok'
            if not complete:
                status = 'incomplete_telemetry'
            elif association is None:
                status = 'association_failed'
            elif parent.get('failures') or worker.get('status') != 'completed':
                status = 'clock_worker_or_notification_failed'
            elif calibration_error is not None:
                status = 'calibration_metadata_invalid'
            elif calibration is None:
                status = 'attempt_not_calibrated'
            elif (association['begin_ns'] != calibration['cutoff_ns']
                  or parent.get('session_id') != calibration['session_id']
                  or worker.get('schema') == 'clock_recording_worker.v2'
                  and worker.get('session_id') != calibration['session_id']):
                status = 'calibration_boundary_or_session_mismatch'
            elif association['loop_failed']:
                status = 'record_loop_failed'
            observation = row['telemetry']['observation']
            transport = observation['transport']
            packet = transport['raw_packet']
            legacy = packet.get('state_read_timing') or {}
            extra = packet.get('intime_telemetry') or {}
            result = dict(telemetry_run_id=run_id, episode_attempt_id=aid, episode_index=row['episode_index'],
                          frame_index=row['frame_index'], episode_outcome=outcome, observation_time_ns=at,
                          calibration_id=calibration.get('calibration_id') if calibration else None,
                          state_receive_ns=transport.get('received_ns'), status=status)
            if status == 'ok':
                invalid_after = worker.get('invalid_after_ns')
                old = (map_interval(calibration, legacy.get('start_ns'), legacy.get('end_ns'), at, invalid_after)
                       if legacy.get('clock') == 'windows_qpc' else {'status': 'wrong_or_missing_clock', 'ubuntu_ns': None})
                new = map_interval(calibration, extra.get('read_start_mono_ns'), extra.get('read_end_mono_ns'), at, invalid_after)
                result.update(state_read=old, intime_telemetry_read=new, intime_telemetry_status=extra.get('status'))
                result['status'] = old['status']
                received = transport.get('received_ns')
                if old['status'] == 'ok' and integer(received):
                    result.update(windows_read_to_receive_ms=(received-old['ubuntu_ns'][1])/1e6,
                                  receive_to_observation_ms=(at-received)/1e6)
            counts[result['status']] += 1
            attempt_counts[aid][result['status']] += 1
            mapped_saved += outcome == 'saved' and result['status'] == 'ok'
            yield result

    write_jsonl(out/'aligned_timestamps.jsonl', rows())
    if file_digest(path) != digest:
        raise ValueError('Telemetry changed while deriving timestamps; derived files are incomplete')
    attempt_summaries = []
    for attempt in attempts:
        aid = attempt['episode_attempt_id']
        association = associations.get(aid)
        call_id = association['call_id'] if association else None
        calibration = calibrations.get(call_id)
        frame_counts = attempt_counts[aid]
        mapped = frame_counts.get('ok', 0)
        attempt_summaries.append(dict(episode_attempt_id=aid, episode_index=attempt['episode_index'],
            outcome=attempt['outcome'], call_id=call_id,
            calibration_id=calibration.get('calibration_id') if calibration else None,
            total_frames=attempt['count'], mapped_frames=mapped, frame_status_counts=dict(frame_counts),
            status='ok' if attempt['outcome'] != 'incomplete' and attempt['count'] > 0
                   and mapped == attempt['count'] else 'incomplete_or_unmapped'))
    summary = dict(status='ok' if saved > 0 and mapped_saved == saved else 'incomplete_or_unmapped',
                   total_frames=total, saved_frames=saved, mapped_saved_frames=mapped_saved,
                   frame_status_counts=dict(counts), input_complete=complete, input_sha256=digest,
                   input_path=str(path), association_error=association_error,
                   calibration_error=calibration_error, attempts=attempt_summaries,
                   interpretation='Windows read times mapped to Ubuntu; not source sampling or exposure times')
    write_json(out/'alignment_summary.json', summary)
    return summary
