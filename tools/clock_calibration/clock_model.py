"""Frozen Windows QPC -> Ubuntu monotonic mapping; standard library only.

Four-stamp inequalities assume nonnegative path delays, not path symmetry.
Future uncertainty is conditional on the fitted affine relation persisting.
This module never changes a clock, opens a socket, or accesses a device.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

SCHEMA = 'clock_calibration.v1'
WINDOW_NS = 5_000_000_000
HORIZON_NS = 60_000_000_000
MIN_SAMPLES = 200
MIN_SPAN_NS = 4_800_000_000
MAX_GAP_NS = 250_000_000
QUALITY_LIMIT_MS = 5.0
RATE_LIMIT_PPM = 1000.0
OFFSET_LIMIT_US = 1_000_000.0
ALLOWANCE_US = 1.0


def integer(value):
    return type(value) is int and 0 <= value < 2**63


def session(value):
    return (isinstance(value, str) and len(value) == 32
            and all(c in '0123456789abcdef' for c in value))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Exchange:
    session_id: str
    seq: int
    t1_ns: int
    t2_ns: int
    t3_ns: int
    t4_ns: int
    available_ns: int

    def __post_init__(self):
        if not session(self.session_id):
            raise ValueError('Invalid exchange session')
        if any(not integer(v) for k, v in asdict(self).items() if k != 'session_id'):
            raise ValueError('Exchange timestamps and sequence must be integer nanoseconds')
        if self.t1_ns > self.t4_ns or self.t2_ns > self.t3_ns or self.available_ns < self.t4_ns:
            raise ValueError('Clock rollback or noncausal exchange availability')


def _clip(poly, ax, ay, limit):
    result = []
    for start, end in zip(poly, poly[1:] + poly[:1]):
        fs = ax * start[0] + ay * start[1] - limit
        fe = ax * end[0] + ay * end[1] - limit
        if fs <= 0:
            result.append(start)
        if (fs <= 0) != (fe <= 0):
            fraction = fs / (fs - fe)
            result.append([start[0] + fraction * (end[0] - start[0]),
                           start[1] + fraction * (end[1] - start[1])])
    return result


def _polygon(samples, u0, w0):
    poly = [[-RATE_LIMIT_PPM, -OFFSET_LIMIT_US], [RATE_LIMIT_PPM, -OFFSET_LIMIT_US],
            [RATE_LIMIT_PPM, OFFSET_LIMIT_US], [-RATE_LIMIT_PPM, OFFSET_LIMIT_US]]
    for s in samples:
        # W = W0 + (U-U0) * (1 + ppm * 1e-6) + offset_us * 1000.
        xl, xu = (s.t4_ns - u0) / 1e9, (s.t1_ns - u0) / 1e9
        yl = ((s.t3_ns - w0) - (s.t4_ns - u0)) / 1000 - ALLOWANCE_US
        yu = ((s.t2_ns - w0) - (s.t1_ns - u0)) / 1000 + ALLOWANCE_US
        poly = _clip(poly, -xl, -1, -yl)
        if not poly:
            return []
        poly = _clip(poly, xu, 1, yu)
        if not poly:
            return []
    return poly


def _digest(record):
    data = {k: v for k, v in record.items() if k != 'calibration_id'}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _seal(record):
    record['calibration_id'] = _digest(record)
    return record


def projection_ms(model, ubuntu_ns):
    """Calibration-only projection, NOT an independent future-error certificate."""
    x = (ubuntu_ns - model['ubuntu_origin_ns']) / 1e9
    estimate = model['rate_ppm'] * x + model['offset_us']
    radius_us = max(abs(ppm * x + offset - estimate)
                    for ppm, offset in model['polygon'])
    return radius_us / (1 + model['rate_ppm'] * 1e-6) / 1000


def fit(exchanges, cutoff_ns, session_id, *, origins=None):
    """Fit only fully available exchanges from the preceding five seconds.

The output is a static JSON record. There is no background update or fallback
to offset-only calibration. Optional origins are for deterministic replay.
"""
    if (not integer(cutoff_ns) or not WINDOW_NS <= cutoff_ns < 2**63 - HORIZON_NS
            or not session(session_id)):
        raise ValueError('Invalid calibration cutoff/session')
    start_ns = cutoff_ns - WINDOW_NS
    selected = [s for s in exchanges if start_ns <= s.t1_ns
                and s.t4_ns < cutoff_ns and s.available_ns < cutoff_ns]
    selected.sort(key=lambda s: (s.t1_ns, s.seq))
    result = dict(schema=SCHEMA, session_id=session_id, status='unavailable', reason=None,
                  source_clock='windows_qpc', target_clock='ubuntu_monotonic',
                  window_start_ns=start_ns, cutoff_ns=cutoff_ns,
                  valid_until_ns=cutoff_ns + HORIZON_NS,
                  sample_count=len(selected), model=None,
                  quality_limit_ms=QUALITY_LIMIT_MS, timestamp_allowance_us=ALLOWANCE_US,
                  uncertainty_kind='conditional_affine_extrapolation_not_future_guarantee')
    if any(s.session_id != session_id for s in selected):
        result['reason'] = 'session_mismatch'
        return _seal(result)
    if len({s.seq for s in selected}) != len(selected):
        result['reason'] = 'duplicate_sequence'
        return _seal(result)
    if len(selected) < MIN_SAMPLES:
        result['reason'] = 'insufficient_samples'
        return _seal(result)
    times = [s.t1_ns for s in selected]
    span = times[-1] - times[0]
    gaps = [times[0] - start_ns, cutoff_ns - times[-1]]
    gaps.extend(b - a for a, b in zip(times, times[1:]))
    result.update(sample_span_ns=span, maximum_gap_ns=max(gaps),
                  latest_available_ns=max(s.available_ns for s in selected))
    if span < MIN_SPAN_NS or max(gaps) > MAX_GAP_NS:
        result['reason'] = 'insufficient_time_coverage'
        return _seal(result)
    u0, w0 = origins if origins is not None else (selected[0].t1_ns, selected[0].t2_ns)
    if not integer(u0) or not integer(w0):
        raise ValueError('Invalid integer clock origins')
    poly = _polygon(selected, u0, w0)
    if not poly:
        result['reason'] = 'inconsistent_clock_relation'
        return _seal(result)
    if any(abs(ppm) > 999.999 or abs(offset) > 999999 for ppm, offset in poly):
        result['reason'] = 'prior_limited_fit'
        return _seal(result)
    x = (cutoff_ns - u0) / 1e9
    lo = min(poly, key=lambda p: p[0] * x + p[1])
    hi = max(poly, key=lambda p: p[0] * x + p[1])
    model = dict(ubuntu_origin_ns=u0, windows_origin_ns=w0,
                 rate_ppm=(lo[0] + hi[0]) / 2, offset_us=(lo[1] + hi[1]) / 2,
                 polygon=poly)
    maximum = max(projection_ms(model, t) for t in (cutoff_ns, cutoff_ns + HORIZON_NS))
    rtts = sorted((s.t4_ns - s.t1_ns) - (s.t3_ns - s.t2_ns) /
                  (1 + model['rate_ppm'] * 1e-6) for s in selected)
    result.update(model=model, projected_max_error_ms=maximum,
                  rtt_ms={'min': rtts[0] / 1e6, 'median': rtts[len(rtts) // 2] / 1e6,
                          'max': rtts[-1] / 1e6},
                  status='ok' if maximum <= QUALITY_LIMIT_MS else 'quality_insufficient',
                  reason='ok' if maximum <= QUALITY_LIMIT_MS else 'projection_above_quality_limit')
    return _seal(result)


def validate_calibration(calibration):
    """Reject malformed/tampered files before any timestamp conversion."""
    c = calibration
    if not isinstance(c, dict) or c.get('schema') != SCHEMA or not session(c.get('session_id')):
        raise ValueError('Invalid calibration schema/session')
    if c.get('calibration_id') != _digest(c):
        raise ValueError('Calibration checksum mismatch')
    if c.get('status') not in ('ok', 'unavailable', 'quality_insufficient'):
        raise ValueError('Invalid calibration status')
    if c.get('source_clock') != 'windows_qpc' or c.get('target_clock') != 'ubuntu_monotonic':
        raise ValueError('Unexpected clock domain')
    for key in ('window_start_ns', 'cutoff_ns', 'valid_until_ns', 'sample_count'):
        if not integer(c.get(key)):
            raise ValueError('Invalid calibration integer field')
    if c['cutoff_ns'] - c['window_start_ns'] != WINDOW_NS or c['valid_until_ns'] - c['cutoff_ns'] != HORIZON_NS:
        raise ValueError('Unsupported calibration window/horizon')
    if c['status'] == 'unavailable':
        if c.get('model') is not None:
            raise ValueError('Unavailable calibration cannot contain a model')
        return
    m = c.get('model')
    if not isinstance(m, dict) or not all(integer(m.get(k)) for k in ('ubuntu_origin_ns', 'windows_origin_ns')):
        raise ValueError('Invalid model origins')
    if not finite(m.get('rate_ppm')) or abs(m['rate_ppm']) >= RATE_LIMIT_PPM:
        raise ValueError('Invalid model rate')
    if not finite(m.get('offset_us')) or abs(m['offset_us']) >= OFFSET_LIMIT_US:
        raise ValueError('Invalid model offset')
    p = m.get('polygon')
    if not isinstance(p, list) or not 3 <= len(p) <= 2000:
        raise ValueError('Invalid model polygon')
    if any(not isinstance(v, (list, tuple)) or len(v) != 2 or
           not all(finite(x) for x in v) or abs(v[0]) >= RATE_LIMIT_PPM or
           abs(v[1]) >= OFFSET_LIMIT_US for v in p):
        raise ValueError('Invalid polygon vertex')
    bound = max(projection_ms(m, t) for t in (c['cutoff_ns'], c['valid_until_ns']))
    if not finite(c.get('projected_max_error_ms')) or abs(bound - c['projected_max_error_ms']) > 1e-9:
        raise ValueError('Inconsistent projection')
    if c['status'] == 'ok' and bound > QUALITY_LIMIT_MS:
        raise ValueError('Invalid quality status')


def map_value(model, windows_ns):
    """Arithmetic only; use convert() to enforce session and validity checks."""
    if not integer(windows_ns):
        raise ValueError('Windows timestamp must be an integer')
    delta = windows_ns - model['windows_origin_ns']
    rate = model['rate_ppm'] * 1e-6
    correction = round((-model['offset_us'] * 1000 - rate * delta) / (1 + rate))
    return model['ubuntu_origin_ns'] + delta + correction


def convert(calibration, windows_ns, observation_ns, session_id, *, invalid_after_ns=None):
    """Convert using recorded observation time, not the current analysis time."""
    validate_calibration(calibration)
    if not integer(observation_ns) or not integer(windows_ns) or not session(session_id):
        raise ValueError('Invalid conversion query')
    if invalid_after_ns is not None and not integer(invalid_after_ns):
        raise ValueError('Invalid session invalidation timestamp')
    c = calibration
    result = dict(calibration_id=c['calibration_id'], windows_ns=windows_ns,
                  observation_ns=observation_ns, ubuntu_ns=None, status=None)
    if session_id != c['session_id']:
        result['status'] = 'session_mismatch'
    elif c['status'] != 'ok':
        result['status'] = c['status']
    elif invalid_after_ns is not None and observation_ns >= invalid_after_ns:
        result['status'] = 'session_invalidated'
    elif observation_ns < c['cutoff_ns']:
        result['status'] = 'before_recording_window'
    elif observation_ns > c['valid_until_ns']:
        result['status'] = 'expired'
    else:
        value = map_value(c['model'], windows_ns)
        if not c['window_start_ns'] <= value <= c['valid_until_ns']:
            result['status'] = 'source_timestamp_out_of_range'
        else:
            result.update(status='ok', ubuntu_ns=value,
                          conditional_projection_ms=projection_ms(c['model'], value))
    return result
