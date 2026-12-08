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
    must run before this function. Right trimming starts after the Evidence
    peak when reachable through finite observations and short aligned dips. Missing
    samples are unsupported, never zero-filled.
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
    diag = dict(mode='asymmetric_snr_evidence_v4', left_snr_db=left,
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
    right_start = anchor
    cadence = float(np.median(np.diff(x[:, 0])))
    if peak > anchor and np.isfinite(ep[anchor:peak + 1]).all():
        below = np.flatnonzero(ep[anchor:peak] < threshold) + anchor
        gaps = np.split(below, np.flatnonzero(np.diff(below) > 1) + 1) if below.size else []
        right_start = peak
        for gap in gaps:
            before, resume = int(gap[0]) - 1, int(gap[-1]) + 1
            fit_start = max(0, before - 3)
            confirmation = slice(resume, resume + 3)
            if (len(gap) > 4 or before - fit_start < 1 or resume + 3 > len(x)
                    or x[resume, 0] - x[before, 0] > 5.5 * cadence
                    or np.any(np.diff(x[before:resume + 3, 0]) > 1.5 * cadence)
                    or not np.all(ep[confirmation] >= threshold)):
                right_start = anchor
                diag['right_peak_rejected_at_index'] = int(gap[0])
                break
            elapsed = x[fit_start:before + 1, 0] - x[before, 0]
            slope = np.polyfit(elapsed, x[fit_start:before + 1, 1], 1)[0]
            predicted = x[before, 1] + slope * (x[confirmation, 0] - x[before, 0])
            if np.any(abs(x[confirmation, 1] - predicted) > 4000.0):
                right_start = anchor
                diag['right_peak_rejected_at_index'] = int(gap[0])
                break
    diag['right_scan_start_index'] = right_start
    if not np.isfinite(ep[anchor]) or (right_start == anchor and ep[anchor] < threshold):
        return reject('experimental_anchor_below_relative_evidence')
    first, stop = anchor, right_start + 1
    while first > 0 and np.isfinite(sp[first-1]) and sp[first-1] >= left:
        first -= 1
    while stop < len(x) and np.isfinite(ep[stop]) and ep[stop] >= threshold:
        stop += 1
    # The two forward observations confirm a drop without moving the cut
    # forward. Evaluate only after the peak and keep the normal support guards.
    for center in range(max(right_start + 2, anchor + 1), min(stop - 1, len(x) - 2)):
        if center - first + 1 < min_points or x[center, 0] - x[first, 0] < min_duration_s:
            continue
        window = slice(center - 2, center + 3)
        if not np.isfinite(ep[window]).all() or np.any(np.diff(x[window, 0]) > 1.5 * cadence):
            continue
        slope = abs((x[center, 1] - x[anchor, 1]) / (x[center, 0] - x[anchor, 0])) / 1e6
        drop = (ep[center - 2] - ep[center + 2]) / maximum * 100.0
        if slope <= 1.0 and drop >= 25.0:
            stop = center + 1
            diag.update(right_variation_index=center, right_variation_drop_pct=drop,
                        right_variation_seed_slope_khz_per_ms=slope)
            break
    diag.update(retained_first_index=first, retained_stop_index=stop,
                trimmed_left_points=first, trimmed_right_points=len(x)-stop)
    if stop-first < min_points or x[stop-1, 0]-x[first, 0] < min_duration_s:
        return reject('experimental_insufficient_retained_support')
    return x[first:stop].copy(), diag
