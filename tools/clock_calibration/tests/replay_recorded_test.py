"""Offline replay of an external immutable 20-episode four-stamp test archive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clock_model as cm
from clock_protocol import new_output, write_json


def no_external_access(event, args):
    if event in ('socket.__new__', 'subprocess.Popen', 'ctypes.dlopen'):
        raise AssertionError('Replay is offline: ' + event)


sys.addaudithook(no_external_access)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = new_output(args.out)
    root = args.test_root
    paths = [root/'analysis.json', root/'ubuntu/acks.csv', root/'source_and_raw_hashes.json']
    before = {str(p): digest(p) for p in paths}
    historical_manifest = json.loads(paths[2].read_text())
    expected_hash = historical_manifest.get('ubuntu\\acks.csv', historical_manifest.get('ubuntu/acks.csv'))
    if before[str(paths[1])] != expected_hash:
        raise ValueError('Raw exchanges do not match the original test manifest')
    reference = json.loads(paths[0].read_text())
    u0, w0 = reference['origins']['L0_ns'], reference['origins']['W0_ns']
    sid = 'a'*32  # Replay-only identity; never a live production calibration.
    with paths[1].open(newline='') as stream:
        exchanges = [cm.Exchange(sid, int(r['seq']), int(r['send_ns']), int(r['peer_receive_ns']),
                                 int(r['peer_reply_ns']), int(r['receive_ns']), int(r['receive_ns']))
                     for r in csv.DictReader(stream)]
    episodes = []
    for index, original in enumerate(reference['episodes']):
        cutoff = u0 + round(original['record_start_s']*1e9)
        same_origins = cm.fit(exchanges, cutoff, sid, origins=(u0, w0))
        fresh = cm.fit(exchanges, cutoff, sid)
        cm.validate_calibration(fresh)
        old = original['calibration']['models']['affine_5s']
        if same_origins['status'] != 'ok' or fresh['status'] != 'ok':
            raise AssertionError('Historical calibration failed new quality checks')
        error_ppm = abs(same_origins['model']['rate_ppm']-old['rate_ppm'])
        error_offset_us = abs(same_origins['model']['offset_us']-old['offset_us'])
        if error_ppm > 1e-8 or error_offset_us > 1e-5:
            raise AssertionError('New fit differs from the reviewed historical algorithm')
        differences_ns = []
        for at in (cutoff, cutoff+cm.HORIZON_NS):
            old_w = w0 + (at-u0) + round(old['rate_ppm']*(at-u0)*1e-6 + old['offset_us']*1000)
            differences_ns.append(abs(cm.map_value(fresh['model'], old_w)-at))
        if max(differences_ns) > 1000:
            raise AssertionError('Fresh-origin conversion differs by more than one microsecond')
        bounds = []
        for block in original['validation_windows'] if 'validation_windows' in original else original['windows']:
            if not block['usable']:
                raise AssertionError('Reference validation is not usable')
            m = fresh['model']
            for seconds in (block['start_s'], block['end_s']):
                at = u0 + round(seconds*1e9)
                delta = at-m['ubuntu_origin_ns']
                prediction = ((m['windows_origin_ns']-w0) - (m['ubuntu_origin_ns']-u0))/1000
                prediction += m['rate_ppm']*delta/1e9 + m['offset_us']
                radius = max(abs(ppm*seconds+offset-prediction)
                             for ppm, offset in block['reference_polygon'])
                bounds.append(radius/(1+m['rate_ppm']*1e-6)/1000)
        episodes.append(dict(episode_index=index, status=fresh['status'], sample_count=fresh['sample_count'],
                             common_origin_rate_difference_ppm=error_ppm,
                             common_origin_offset_difference_us=error_offset_us,
                             fresh_origin_max_difference_ns=max(differences_ns),
                             calibration_only_projection_ms=fresh['projected_max_error_ms'],
                             independent_validation_max_bound_ms=max(bounds)))
        write_json(out/('episode_%02d_calibration.json' % index), fresh)
    after = {str(p): digest(p) for p in paths}
    if before != after:
        raise AssertionError('Replay input changed')
    result = dict(status='passed', episodes=episodes, input_hashes=before, inputs_unchanged=True,
                  selected_samples=sum(e['sample_count'] for e in episodes),
                  max_fresh_origin_difference_ns=max(e['fresh_origin_max_difference_ns'] for e in episodes),
                  max_calibration_only_projection_ms=max(e['calibration_only_projection_ms'] for e in episodes),
                  max_independent_validation_bound_ms=max(e['independent_validation_max_bound_ms'] for e in episodes),
                  note='Archived software observations; no new live measurement or hardware accuracy claim.')
    write_json(out/'replay_result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('episodes', 'input_hashes')}, indent=2))


if __name__ == '__main__':
    main()
