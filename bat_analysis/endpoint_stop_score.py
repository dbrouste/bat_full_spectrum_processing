"""Replayable diagnostics for the experimental right endpoint score."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


INDICATORS = (
    "relative_evidence", "absolute_evidence", "snr_db",
    "evidence_decay_per_ms", "normal_contrast", "prediction_error_khz",
)


V0_REVIEW_CONFIG = {'scales': {'relative_evidence': [0.7, 0.2],
            'absolute_evidence': [0.8, 0.2],
            'snr_db': [20, 5],
            'evidence_decay_per_ms': [0, 0.5],
            'normal_contrast': [0.4, 0],
            'prediction_error_khz': [0, 2]},
 'weights': {'relative_evidence': 0.432715280780724,
             'absolute_evidence': 0.10431089445121457,
             'snr_db': 0.05667870192022704,
             'evidence_decay_per_ms': 0.11724015057288902,
             'normal_contrast': 0.1979707547703803,
             'prediction_error_khz': 0.09108421750456518},
 'threshold': 0.35,
 'persistence_ms': 0.04}


# Diagnostic profiles fitted on D03 development only (tracker a490efb).
# Each scale is ordered (continue, stop). See docs/endpoint_stop_score_v0.md.
V1_STANDARD_CONFIG = {
    "weights": {
        "relative_evidence": 0.422,
        "absolute_evidence": 0.003,
        "snr_db": 0.030,
        "evidence_decay_per_ms": 0.262,
        "normal_contrast": 0.248,
        "prediction_error_khz": 0.035,
    },
    "threshold": 0.549,
    "persistence_ms": 0.0,
    "scales": {
        "relative_evidence": [0.721, 0.024],
        "absolute_evidence": [0.776, 0.049],
        "snr_db": [18.127, 5.516],
        "evidence_decay_per_ms": [-0.213, 1.018],
        "normal_contrast": [0.687, 0.096],
        "prediction_error_khz": [0.057, 0.935],
    },
}

V1_D04_CONFIG = {
    "weights": {
        "relative_evidence": 0.365,
        "absolute_evidence": 0.0,
        "snr_db": 0.100,
        "evidence_decay_per_ms": 0.266,
        "normal_contrast": 0.228,
        "prediction_error_khz": 0.041,
    },
    "threshold": 0.517,
    "persistence_ms": 0.0,
    "scales": {
        "relative_evidence": [0.700, 0.070],
        "absolute_evidence": [0.723, 0.067],
        "snr_db": [15.646, 4.670],
        "evidence_decay_per_ms": [-0.204, 1.073],
        "normal_contrast": [0.667, 0.099],
        "prediction_error_khz": [0.076, 1.043],
    },
}


def extract_indicators(curve, *, times_s, freqs_hz, evidence, snr_db):
    """Extract score inputs from the dense ridge in tuned Evidence units.

    Use up to four previous points for the causal slope and prediction.
    Sample flanks two frequency bins away in normalized grid coordinates.
    """
    # Modelling wrappers shift the returned curve to chunk-relative time in place.
    # Keep the diagnostic samples in the same absolute coordinates as start_s.
    time, frequency = np.asarray(curve, dtype=float)[:, :2].T.copy()
    positions = np.column_stack((frequency, time))
    sample_evidence = RegularGridInterpolator(
        (freqs_hz, times_s), evidence, bounds_error=False, fill_value=np.nan,
    )
    absolute = sample_evidence(positions)
    snr = RegularGridInterpolator(
        (freqs_hz, times_s), snr_db, bounds_error=False, fill_value=np.nan,
    )(positions)
    peak = np.max(absolute[np.isfinite(absolute)], initial=0.0)
    relative = absolute / peak if peak > 0 else np.full_like(absolute, np.nan)
    decay = np.full_like(time, np.nan)
    slope = np.full_like(time, np.nan)
    error = np.full_like(time, np.nan)
    for i in range(2, len(time)):
        previous = slice(max(0, i - 4), i)
        previous_ms = (time[previous] - time[i]) * 1000
        offsets_khz = (frequency[previous] - frequency[i]) / 1000
        slope[i], predicted_offset = np.polyfit(previous_ms, offsets_khz, 1)
        error[i] = abs(predicted_offset)
        recent = slice(max(0, i - 3), i + 1)
        decay[i] = -np.polyfit((time[recent] - time[i]) * 1000, relative[recent], 1)[0]

    dt = np.median(np.diff(times_s))
    df = np.median(np.diff(freqs_hz))
    grid_slope = slope * 1e6 * dt / df
    normal = 2 * np.column_stack((np.ones_like(time), -grid_slope))
    normal /= np.hypot(1, grid_slope)[:, None]
    normal *= (df, dt)
    contrast = absolute - (sample_evidence(positions + normal)
                           + sample_evidence(positions - normal)) / 2
    return {
        "time_s": time, "frequency_hz": frequency, "slope_khz_per_ms": slope,
        "relative_evidence": relative, "absolute_evidence": absolute, "snr_db": snr,
        "evidence_decay_per_ms": decay, "normal_contrast": contrast,
        "prediction_error_khz": error,
    }


def propose_right_stop(indicators, *, start_s, scales, weights, threshold, persistence_ms):
    """Score cached samples using (continue, stop) anchors for each weighted input."""
    if (not weights or not set(weights).issubset(INDICATORS)
            or any(not np.isfinite(w) or w < 0 for w in weights.values())
            or sum(weights.values()) <= 0):
        raise ValueError("Expected known indicators with nonnegative weights of positive sum")
    if not (0 < threshold <= 1 and np.isfinite(persistence_ms) and persistence_ms >= 0):
        raise ValueError("Expected a threshold in (0, 1] and a nonnegative persistence")
    times = np.asarray(indicators["time_s"])
    scores = np.zeros_like(times, dtype=float)
    contributions = {}
    for name, weight in weights.items():
        if weight == 0:
            continue
        keep, stop = scales[name]
        if not np.isfinite([keep, stop]).all() or keep == stop:
            raise ValueError(f"Expected distinct finite anchors for {name}")
        contributions[name] = (weight / sum(weights.values())
                               * np.clip((np.asarray(indicators[name]) - keep) / (stop - keep), 0, 1))
        scores += contributions[name]

    above = (times > start_s) & np.isfinite(scores) & (scores >= threshold)
    # Every run needs a preceding observation to locate the proposed endpoint.
    if len(above):
        above[0] = False
    changes = np.flatnonzero(np.diff(np.r_[False, above, False]))
    starts, ends = changes[::2], changes[1::2] - 1
    confirmed = starts[(times[ends] - times[starts]) * 1000 >= persistence_ms]
    endpoint = int(confirmed[0] - 1) if confirmed.size else None
    return {"score": scores, "contributions": contributions,
            "proposed_index": endpoint,
            "proposed_time_s": None if endpoint is None else float(times[endpoint])}
