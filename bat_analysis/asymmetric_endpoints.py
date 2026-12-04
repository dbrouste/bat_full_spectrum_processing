"""D04.1a: opt-in trimming on an automatic, guarded dense trajectory.

No manual reference is accepted. The evidence denominator belongs to this one
trajectory and is frozen before either edge is trimmed. Returned observations
are an unchanged contiguous slice; unavailable support rejects the candidate.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def validate_thresholds(left_snr_db, right_evidence_pct):
    try:
        left, right = float(left_snr_db), float(right_evidence_pct)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('experimental endpoints require both finite thresholds') from exc
    if not np.isfinite([left, right]).all() or left < 0 or not 0 < right <= 100:
        raise ValueError('left SNR must be >=0 dB and right Evidence in (0,100] percent')
    return left, right


def refine_asymmetric_endpoints(curve, *, times_s, freqs_hz, evidence, snr_db,
                                anchor_time_s, left_snr_db, right_evidence_pct,
                                min_points=3, min_duration_s=0.):
    """Trim from the seed outwards without crossing unsupported observations.

    Sample local STFT SNR and tuned Evidence by bilinear interpolation at the
    exact dense path, never by taking a nearby spectral maximum. Left uses
    absolute SNR; right uses Evidence / frozen path maximum. Existing guards
    must run before this function. A weak gap cannot be skipped to rejoin a
    strong later island. Missing samples are unsupported, never zero-filled.
    """
    left, right = validate_thresholds(left_snr_db, right_evidence_pct)
    x = np.asarray(curve, dtype=float)
    t, f = np.asarray(times_s, dtype=float), np.asarray(freqs_hz, dtype=float)
    e, s = np.asarray(evidence, dtype=float), np.asarray(snr_db, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 3 or not len(x) or
            not np.isfinite(x).all() or np.any(np.diff(x[:, 0]) <= 0)):
        raise ValueError('automatic curve must be finite, strictly time-ordered Nx3')
    if (t.ndim != 1 or f.ndim != 1 or len(t) < 2 or len(f) < 2 or
            not np.isfinite(t).all() or not np.isfinite(f).all() or
            np.any(np.diff(t) <= 0) or np.any(np.diff(f) <= 0) or
            e.shape != (len(f), len(t)) or s.shape != e.shape or
            np.isinf(e).any() or np.isinf(s).any() or np.any(e < 0)):
        raise ValueError('invalid local Evidence/SNR grids')
    if (not np.isfinite(anchor_time_s) or min_points < 2 or
            not np.isfinite(min_duration_s) or min_duration_s < 0):
        raise ValueError('invalid experimental anchor or minimum support')
    diag = dict(mode='asymmetric_snr_evidence_v1', left_snr_db=left,
                right_evidence_pct=right, source_points=len(x),
                evidence_max=None, evidence_max_time_s=None,
                normalization_source='guarded_automatic_dense_trajectory',
                normalization_frozen=True, stop_reason=None,
                retained_first_index=None, retained_stop_index=None)

    def reject(reason):
        diag['stop_reason'] = reason
        return None, diag

    if len(x) < min_points:
        return reject('experimental_too_few_points')
    points = np.column_stack([x[:, 1], x[:, 0]])
    profiles = [RegularGridInterpolator((f, t), matrix, bounds_error=False,
                 fill_value=np.nan)(points) for matrix in (e, s)]
    ep, sp = profiles
    finite = np.flatnonzero(np.isfinite(ep))
    if not len(finite):
        return reject('experimental_evidence_max_unavailable')
    peak = int(finite[np.argmax(ep[finite])])
    maximum = float(ep[peak])
    if maximum <= 0:
        return reject('experimental_evidence_max_unavailable')
    diag.update(evidence_max=maximum, evidence_max_time_s=float(x[peak, 0]))
    if not x[0, 0] <= anchor_time_s <= x[-1, 0]:
        return reject('experimental_anchor_outside_guarded_path')
    anchor = int(np.argmin(abs(x[:, 0] - anchor_time_s)))
    threshold = maximum * right / 100.
    diag.update(anchor_index=anchor, right_evidence_threshold=threshold)
    if not np.isfinite(sp[anchor]) or sp[anchor] < left:
        return reject('experimental_anchor_below_left_snr')
    if not np.isfinite(ep[anchor]) or ep[anchor] < threshold:
        return reject('experimental_anchor_below_relative_evidence')
    first, stop = anchor, anchor + 1
    while first > 0 and np.isfinite(sp[first-1]) and sp[first-1] >= left:
        first -= 1
    while stop < len(x) and np.isfinite(ep[stop]) and ep[stop] >= threshold:
        stop += 1
    diag.update(retained_first_index=first, retained_stop_index=stop,
                trimmed_left_points=first, trimmed_right_points=len(x)-stop)
    if stop-first < min_points or x[stop-1, 0]-x[first, 0] < min_duration_s:
        return reject('experimental_insufficient_retained_support')
    return x[first:stop].copy(), diag
