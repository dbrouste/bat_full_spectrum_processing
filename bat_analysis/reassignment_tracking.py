"""Experimental global ridge tracker combining Flattop STFT and reassignment.

The second-order dynamic program retains slope continuity, in contrast to the
previous greedy maximum follower. Detector seeds remain optional.
"""
from __future__ import annotations

from statistics import median
import numpy as np
import time
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from .reassignment import reassigned_spectrogram

# Production preference: I_reachable_tail with early-weighted Evidence.
# Resolve a fresh dictionary per call; explicit None remains the legacy baseline.
def default_ridge_preference_config():
    return {
        "e_min": 0.8,
        "evidence_weights": (4, 3, 2, 1),
        "min_descent_gain_bins": 0.5,
        "include_selected_peak": True,
        "protect_descending_tail": True,
        "four_frame_bifurcation": True,
    }


def choose_reassignment_resolution(duration_s, n_fft=None, hop=None):
    """Select temporal resolution for steep sub-millisecond chirps.

    Explicit n_fft/hop values override automatic selection. The 1.2 ms
    boundary is experimental and should be benchmarked on additional WAVs.
    """
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    if n_fft is None:
        n_fft = 192 if duration_s < 0.0012 else 512
    n_fft = int(n_fft)
    if hop is None:
        hop = 16 if n_fft <= 256 else 24
    hop = int(hop)
    if n_fft < 32 or hop < 1 or hop > n_fft:
        raise ValueError("invalid FFT size or hop")
    return n_fft, hop


def build_tuned_evidence(regular, reassigned, snr):
    """Exported experimental evidence: no upper clipping, fixed 32 dB scale.

    Keep the frequency-wise floor and positive contrast, but preserve peaks
    above 32 dB. The SNR mask on reassignment itself is applied upstream.
    """
    focused = gaussian_filter(reassigned, (0.9, 0.5), mode="constant")
    broad = gaussian_filter(regular, (0.0, 0.0), mode="constant")
    focused_db = 10 * np.log10(np.maximum(focused, 1e-30))
    broad_db = 10 * np.log10(np.maximum(broad, 1e-30))
    floor = np.percentile(broad_db, 20, axis=1)
    evidence = (0.7 * np.maximum(0, focused_db - floor[:, None])
                + (1.0 - 0.7) * np.maximum(0, broad_db - floor[:, None])) / 32.0
    evidence[snr < -20.0] *= 0.0
    return evidence


_NORMAL_U = np.linspace(-1.0, 1.0, 81)
_NORMAL_NEAR = abs(_NORMAL_U) <= .125
_NORMAL_LEFT = _NORMAL_U <= -.7
_NORMAL_RIGHT = _NORMAL_U >= .7

def _normal_ridge_profile(interpolate, time_s, freq_hz, velocity, dt, df):
    """Local Evidence peak, flank contrast and FWHM in kHz-equivalent.

    Fixed metric: 0.5 ms = 5 kHz. Evidence is the tracker score, not power.
    No extrapolation; missing flanks/crossings give None, not zero.
    """
    positions = _normal_positions(time_s, freq_hz, velocity, dt, df)
    return _normal_summary(interpolate(positions))

def _normal_positions(time_s, freq_hz, velocity, dt, df):
    dt_ref, df_ref = .0005, 5000.
    slope = -velocity * df / dt * dt_ref / df_ref
    normal = np.array([-slope, 1.0]) / np.hypot(slope, 1.0)
    u = _NORMAL_U
    return np.column_stack((
        freq_hz + u * normal[1] * df_ref,
        time_s + u * normal[0] * dt_ref,
    ))

def _normal_summary(samples):
    u = _NORMAL_U
    result = {"evidence": float(samples[40]), "peak_evidence": None,
              "contrast": None, "width_khz_eq": None}
    # Allow a small sub-bin displacement, not a jump to another ridge.
    near = np.flatnonzero(_NORMAL_NEAR & np.isfinite(samples))
    if not len(near):
        return result
    peak = int(near[np.argmax(samples[near])])
    result["peak_evidence"] = float(samples[peak])
    left = samples[_NORMAL_LEFT]
    right = samples[_NORMAL_RIGHT]
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return result
    floor = float((median(left) + median(right)) / 2)
    contrast = float(samples[peak] - floor)
    if contrast <= 0:
        return result
    result["contrast"] = contrast
    level = floor + contrast / 2
    crossings = []
    for direction in (-1, 1):
        k = peak
        while 0 <= k + direction < len(u):
            j = k + direction
            if not np.isfinite(samples[j]):
                break
            if samples[j] <= level < samples[k]:
                crossings.append(float(u[k] + (u[j] - u[k]) *
                    (level - samples[k]) / (samples[j] - samples[k])))
                break
            k = j
    if len(crossings) == 2:
        result["width_khz_eq"] = (crossings[1] - crossings[0]) * 5.0
    return result


def _branch_profile_summary(points):
    """Median of available measurements, preserving missing counts."""
    summary = {}
    for key in ("evidence", "peak_evidence", "contrast", "width_khz_eq"):
        values = [p[key] for p in points if p[key] is not None
                  and np.isfinite(p[key])]
        summary[key] = float(median(values)) if values else None
        summary[key + "_n"] = len(values)
    return summary


def _prefer_descending(candidates, config, seed):
    """Experimental override of the DP selection.

    The original DP reward/stop accounting is unchanged. Missing required
    measurements abstain; never use manual labels here.
    """
    p = next((c for c in candidates if c["selected"]), None)
    min_gain = config.get("min_descent_gain_bins")
    if p is None or (min_gain is None and p["role"] != "continuation"):
        return None
    if len(p["points"]) != 4:
        return None
    alternatives = [c for c in candidates if c["role"] == "descending"
                    and c["velocity_bins"] > p["velocity_bins"] and len(c["points"]) == 4]
    if min_gain is not None:
        selected_slope = np.mean([point["velocity_bins"] for point in p["points"]])
        alternatives = [
            c for c in alternatives
            if np.mean([point["velocity_bins"] for point in c["points"]])
            >= selected_slope + min_gain
        ]
    if not alternatives:
        return None
    d = max(alternatives, key=lambda c: c["original_score"])
    def ratio(a, b):
        return a / b if a is not None and b is not None and b > 0 else None
    weights = config.get("evidence_weights")
    if weights is None:
        descending_evidence, selected_evidence = d["evidence"], p["evidence"]
    else:
        weights = np.asarray(weights, dtype=float)
        if (weights.shape != (4,) or not np.isfinite(weights).all()
                or np.any(weights <= 0)):
            raise ValueError("evidence_weights must contain four positive finite weights")
        def weighted_evidence(candidate):
            values = np.asarray([point.get("evidence") for point in candidate["points"]],
                                dtype=float)
            if not np.isfinite(values).all():
                return None
            return float(np.average(values, weights=weights))
        descending_evidence = weighted_evidence(d)
        selected_evidence = weighted_evidence(p)
    e = ratio(descending_evidence, selected_evidence)
    if e is None or not config["e_min"] <= e <= 1.25:
        return None
    if d["evidence"] < 0.13 or p["original_score"] - d["original_score"] > 5.0:
        return None
    if config.get("c_min") is not None:
        c = ratio(d["contrast"], p["contrast"])
        if c is None or c < config["c_min"] or min(d["contrast_n"], p["contrast_n"]) < 3:
            return None
    if config.get("w_max") is not None:
        w = ratio(p["width_khz_eq"], d["width_khz_eq"])
        if w is None or w > config["w_max"] or min(d["width_khz_eq_n"], p["width_khz_eq_n"]) < 3:
            return None
    if config.get("seed_c_min") is not None:
        c = ratio(d["contrast"], seed["contrast"])
        w = ratio(d["width_khz_eq"], seed["width_khz_eq"])
        if c is None or w is None or c < config["seed_c_min"] or not .5 <= w <= 3.0:
            return None
    return d["velocity_bins"]


def _protected_descent_end(path, overrides, times, evidence, snr, *,
                           min_snr_db=10., max_frames=8, relative_evidence=.30,
                           absolute_evidence=.13):
    """Bounded evidence-supported suffix after an accepted descent override.

    Only committed DP cells qualify; stop at a gap, low SNR, low evidence,
    upward movement or a second consecutive plateau. Never extend a path.
    """
    by_col = dict(path)
    result = None
    for start, original, chosen in overrides:
        if chosen <= original or start not in by_col:
            continue
        first = by_col[start]
        threshold = max(absolute_evidence, relative_evidence * evidence[first, start])
        previous = None
        plateau = 0
        for col in range(start, start + max_frames):
            if col not in by_col:
                break
            row = by_col[col]
            if (evidence[row, col] < threshold or snr[row, col] < min_snr_db
                    or (previous is not None and row > previous)):
                break
            plateau = plateau + 1 if row == previous else 0
            if plateau >= 2:
                break
            result = float(times[col])
            previous = row
    return result


def _normal_samples(rows, cols, velocities, dt, df):
    """Same five grid locations for DP scoring and final peak localization."""
    slope = np.asarray(velocities) * df / dt * 0.0005 / 5000
    dr = 625 / df / np.hypot(1, slope)
    dc = 0.0000625 / dt * slope / np.hypot(1, slope)
    # Prefer the centre, then the closest samples, in case of ties.
    for u in (0., -0.5, 0.5, -1., 1.):
        yield np.broadcast_arrays(rows + u * dr, cols + u * dc)


def _left_normal_peaks(evidence, velocities, dt, df, col):
    """Five bilinear samples per normal, within +/-0.625 kHz_eq."""
    from scipy.ndimage import map_coordinates

    rows = np.arange(len(evidence))[:, None]
    peaks = np.broadcast_to(evidence[:, col, None], (len(rows), len(velocities))).copy()
    samples = _normal_samples(rows, col, velocities, dt, df)
    next(samples)  # centre already in peaks
    for coords in samples:
        sample = map_coordinates(evidence, coords, order=1, mode="constant", cval=0.)
        np.maximum(peaks, sample, out=peaks)
    return peaks


def _position_left_peaks(curve, rows, cols, anchor, evidence, power, times, freqs, dt, df):
    """Replay the selected path from the fixed anchor toward earlier times."""
    from scipy.ndimage import map_coordinates

    if not anchor:
        return
    indices = np.arange(anchor)
    previous = np.minimum(indices + 4, anchor)
    speeds = (rows[indices] - rows[previous]) / (cols[previous] - cols[indices])
    grid = np.stack(list(_normal_samples(rows[:anchor], cols[:anchor], speeds, dt, df)), axis=1)
    values = map_coordinates(evidence, grid, order=1, mode="constant", cval=-np.inf)
    # Adjacent normals may cross. Keep only peaks preceding the last accepted
    # point. The unshifted path is always available when advancing by one hop
    # unless the previous peak shifted back by a full hop or more.
    limit = float(cols[anchor])
    chosen = np.empty(anchor, dtype=int)
    for i in reversed(range(anchor)):
        valid = (grid[1, :, i] < limit) & (grid[1, :, i] > cols[i] - 1)
        chosen[i] = np.argmax(np.where(valid, values[:, i], -np.inf))
        limit = grid[1, chosen[i], i]
    coords = grid[:, chosen, indices]
    curve[:anchor, 0] = np.interp(coords[1], np.arange(len(times)), times)
    curve[:anchor, 1] = np.interp(coords[0], np.arange(len(freqs)), freqs)
    curve[:anchor, 2] = np.sqrt(map_coordinates(power, coords, order=1) / max(power.max(), 1e-30))


def _left_displacements(velocities, safe_prev, history):
    """Sum this step and up to three preceding steps per predecessor path."""
    delta = velocities[None, :, None]
    for step in history:
        delta = delta + step[safe_prev, :]
    return delta


def _choose_left_power(original, alternatives, power, df, dt, radius, diagnostics):
    """Compare time-ordered DP paths ending just before the same anchor."""
    def integrated_power(path):
        cols, rows = np.asarray(path).T
        if radius == 0:
            return float(power[rows, cols].sum()) * dt
        total = 0.0
        for step in (-1, 0, 1):
            bins = rows + step
            valid = (bins >= 0) & (bins < power.shape[0])
            total += float(power[bins[valid], cols[valid]].sum())
        return total * dt

    winner = original
    initial = best = integrated_power(original)
    forks = 0
    for candidate in alternatives:
        # Compare the first three frames at equal times, always against
        # the original DP winner. A simple truncation is not a fork.
        offset = len(original) - len(candidate)
        if len(candidate) < 3 or any(
            abs(candidate[i][1] - original[offset + i][1]) * df < 3000
            for i in range(3)
        ):
            continue
        forks += 1
        value = integrated_power(candidate)
        if value > best:
            winner, best = candidate, value
    if diagnostics is not None:
        diagnostics.setdefault("left_power", []).append(dict(
            radius=radius, forks=forks, changed=winner is not original,
            before=initial, after=best, n_before=len(original), n_after=len(winner)))
    return winner


def track_reassigned_ridge(
    y, sr, *, time_mid, duration, seed_freq_hz=None,
    n_fft=None, hop=None, search_margin_ms=None,
    max_step_hz=None, jump_penalty=0.11, gap_penalty=0.65,
    max_gap_frames=3, snr_min_db=10.0, snr_full_db=23.5,
    subbin_refine=True, anchor_time_radius_ms=0.5,
    anchor_freq_radius_khz=12.0, time_bounds_s=None,
    cross_seed_velocity_penalty=0.6, cross_seed_position_penalty=0.01,
    prior_horizon_ms=0.55, refine_endpoints=False,
    endpoint_tail_fraction=0.35, complete_ends=True,
    extension_min_snr_db=17.0, peak_anchored_window=False,
    trim_weak_tail=True, tail_min_snr_db=10.0,
    tail_min_relative_db=-22.0, trim_echo_rebound=True, diagnostics=None,
    experimental_endpoints=False, experimental_left_snr_db=None,
    experimental_right_evidence_pct=None, right_lookahead_frames=4,
    normal_edge_completion=None, endpoint_score_config="default", left_normal_search=False,
    ridge_branch_diagnostics=False, ridge_preference_config="default",
    check_gap_alignment=True, left_power_radius=0, left_gap_radius_khz=None,
    cone_khz_per_ms=20.0, left_fragment_min_db=-35.0,
):
    """Return absolute-time ridge [time_s, freq_hz, normalized amplitude].

    The optimization uses frequency and velocity as states. The forward-time
    chirp is non-increasing in frequency. No annotations are used at inference.
    Input time_mid and duration are in seconds. Setting right_lookahead_frames
    limits each rightward decision to that many frames, counting the candidate
    frame (four by default). Pass None for global rightward optimization.
    Leftward global optimization uses 80 kHz/ms for durations >= 1.2 ms
    and 6 kHz/frame otherwise. Set left_normal_search=True to score each
    leftward state by its local normal maximum (experimental; increased
    mean calibration error with the original single-step estimate). The
    tangent joins the candidate to its fourth predecessor, or the anchor
    for the first three steps. Left points move to the strongest time-ordered normal sample.
    The default four-frame tracker enables reachable descending-ridge preference
    and bounded tail protection. Pass ridge_preference_config=None to reproduce
    the legacy baseline. Explicit non-four-frame lookahead retains its legacy
    behavior when no preference configuration is supplied.

    Experimental endpoints use a default ridge step limit of 6 kHz per frame
    and normal edge completion. Pass max_step_hz to override the step limit.
    Pass normal_edge_completion=False to compare against vertical completion.
    Diagnostics use endpoint_stop_score.V1_STANDARD_CONFIG by default in
    both tracking modes. Pass endpoint_score_config=None to skip scoring,
    or an explicit profile such as V1_D04_CONFIG or V0_REVIEW_CONFIG.
    The proposal in endpoint_stop_score_v0 never trims the returned curve.

    Leftward forks are ranked by cumulative reassigned power at the DP bin
    (left_power_radius=0). Use 1 to include both adjacent bins, or None to
    keep the original DP winner. See docs/left-power.md.

    Gaps and edge searches use a cone in both directions based on five
    supported points. Its half-width grows by 20 kHz/ms by default.
    Set cone_khz_per_ms=None to disable the cone. In that mode a positive
    left_gap_radius_khz enables fixed-width leftward replay instead.

    For left gaps longer than max_gap_frames, reject fragments with a
    relative STFT peak below left_fragment_min_db. Set it to None to keep
    only the geometric checks. To disable all gap checks set check_gap_alignment=False and
    cone_khz_per_ms=None with left_gap_radius_khz unset.

    Detector time bounds often cover only the most energetic part of a full
    FM sweep. A bounded candidate gets 1.5 ms of search margin per side, rising
    smoothly to 2.0 ms when the detected duration is 1 ms or less. The wider
    search recovers truncated steep calls, while longer calls keep their
    previous margins. Unbounded/oracle-seeded tracking retains its 1.0 ms
    default. The ridge is guided by spectral evidence, not by annotations.
    """
    if experimental_endpoints:
        from .asymmetric_endpoints import validate_thresholds
        validate_thresholds(experimental_left_snr_db, experimental_right_evidence_pct)
    _profile_start = time.perf_counter() if diagnostics is not None else None
    # Prevent the historically observed ms-vs-s mistake from expanding
    # a 2 ms chirp into a multi-second FFT/DP search (thousands of frames).
    # A long >250 ms event is allowed only if explicit detector bounds match.
    if duration > 0.25:
        matching_bounds = (
            time_bounds_s is not None and len(time_bounds_s) == 2
            and np.isfinite(time_bounds_s).all()
            and abs(float(time_bounds_s[1]) - float(time_bounds_s[0])
                    - float(duration)) < 0.05
        )
        if not matching_bounds:
            raise ValueError(
                "Implausible chirp duration in seconds. "
                "Did the application pass milliseconds instead of seconds? "
                f"duration={duration!r}, bounds={time_bounds_s!r}"
            )
    # Experimental branch: use the exported fixed grid by default.
    # Explicit caller overrides still work, including smaller FFTs.
    n_fft, hop = choose_reassignment_resolution(
        duration, 512 if n_fft is None else n_fft,
        28 if hop is None and (n_fft is None or n_fft >= 28) else hop)
    if right_lookahead_frames is not None and (
        isinstance(right_lookahead_frames, (bool, np.bool_))
        or not isinstance(right_lookahead_frames, (int, np.integer))
        or right_lookahead_frames < 1
    ):
        raise ValueError("right_lookahead_frames must be a positive integer or None")
    if left_power_radius is not None and (
        isinstance(left_power_radius, (bool, np.bool_))
        or not isinstance(left_power_radius, (int, np.integer))
        or left_power_radius not in (0, 1)
    ):
        raise ValueError("left_power_radius must be 0, 1 or None")
    if left_fragment_min_db is not None:
        if (isinstance(left_fragment_min_db, (bool, np.bool_))
                or not np.isfinite(left_fragment_min_db) or left_fragment_min_db > 0):
            raise ValueError("left_fragment_min_db must be finite and nonpositive or None")
        if (isinstance(max_gap_frames, (bool, np.bool_))
                or not isinstance(max_gap_frames, (int, np.integer)) or max_gap_frames < 0):
            raise ValueError("max_gap_frames must be a nonnegative integer")
    if ridge_preference_config == "default":
        ridge_preference_config = (default_ridge_preference_config()
                                   if right_lookahead_frames == 4 else None)
    if ridge_preference_config is not None and not isinstance(ridge_preference_config, dict):
        raise ValueError("ridge_preference_config must be 'default', None or a dict")
    if cone_khz_per_ms is not None and (
        isinstance(cone_khz_per_ms, (bool, np.bool_))
        or not np.isfinite(cone_khz_per_ms) or cone_khz_per_ms <= 0
        or left_gap_radius_khz is not None
    ):
        raise ValueError("cone_khz_per_ms must be positive and excludes left_gap_radius_khz")
    if diagnostics is not None:
        # A reused diagnostics dict must not retain a previous proposal on failure.
        diagnostics.pop("cone_search", None)
        diagnostics.pop("left_gap_search", None)
        diagnostics.pop("endpoint_stop_score_v0", None)
        diagnostics.pop("ridge_snr_db", None)
        diagnostics.pop("ridge_evidence", None)
        diagnostics.pop("left_power", None)
        diagnostics["ridge_preference_config"] = (
            dict(ridge_preference_config) if ridge_preference_config is not None else None)
    if search_margin_ms is None:
        if time_bounds_s is None:
            search_margin_ms = 1.0
        else:
            # Short high-slope FM components can have detector bboxes shorter
            # than the audible track. Preserve 1.5 ms for >=1.5 ms calls and
            # grant at most another 0.5 ms to short bounded detections.
            duration_ms = float(duration) * 1000.0
            search_margin_ms = 1.5 + 0.5 * float(np.clip(
                (1.5 - duration_ms) / 0.5, 0.0, 1.0))
    if not np.isfinite(search_margin_ms) or search_margin_ms < 0:
        raise ValueError("search_margin_ms must be finite and nonnegative")
    if sr <= 0:
        raise ValueError("invalid sample rate")
    if jump_penalty < 0 or gap_penalty < 0:
        raise ValueError("penalties must be nonnegative")
    if max_step_hz is not None and max_step_hz <= 0:
        raise ValueError("max_step_hz must be positive")
    if extension_min_snr_db < 0 or tail_min_snr_db < 0:
        raise ValueError("SNR thresholds must be nonnegative")
    if tail_min_relative_db >= 0:
        raise ValueError("tail_min_relative_db must be negative")
    if anchor_time_radius_ms <= 0 or anchor_freq_radius_khz <= 0:
        raise ValueError("anchor radii must be positive")
    if (cross_seed_velocity_penalty < 0 or cross_seed_position_penalty < 0
            or prior_horizon_ms < 0):
        raise ValueError("cross-seed penalties and horizon must be nonnegative")
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("expected finite mono audio")
    if time_bounds_s is None:
        if peak_anchored_window:
            # V4 time_mid is the ENERGY PEAK, not the bbox centre.
            # Descending FM calls frequently peak close to their end.
            start = time_mid - 1.15 * duration
            stop = time_mid + 0.85 * duration
        else:
            start = time_mid - duration / 2
            stop = time_mid + duration / 2
    else:
        if len(time_bounds_s) != 2:
            raise ValueError("time_bounds_s must be (start_s, end_s)")
        start, stop = (float(time_bounds_s[0]), float(time_bounds_s[1]))
        if not np.isfinite([start, stop]).all() or start >= stop:
            raise ValueError("invalid time_bounds_s")
    start = max(0.0, start - search_margin_ms / 1000)
    stop = min(len(y) / sr, stop + search_margin_ms / 1000)
    first = max(0, int(start * sr) - n_fft)
    last = min(len(y), int(stop * sr) + n_fft)
    if last - first < n_fft:
        return None
    # Limit reassignment computation to the local window. Keep the full
    # 20-150 kHz band so large FM sweeps do not get cut off by a seed.
    # Only this local window is used; avoid scanning the entire recording
    # for NaN/Inf values on every chirp in a multi-second WAV.
    segment = np.asarray(y[first:last], dtype=np.float64)
    if not np.isfinite(segment).all():
        raise ValueError("expected finite mono audio")
    r = reassigned_spectrogram(
        segment, sr, n_fft=n_fft, hop=hop,
        fmin=20000, fmax=min(150000, sr / 2),
        noise_percentile=20, snr_min_db=snr_min_db,
        snr_full_db=snr_full_db,
    )
    _profile_fft = time.perf_counter() if diagnostics is not None else None
    freqs = r["freqs_hz"]
    times_all = r["times_s"] + first / sr
    keep = (times_all >= start) & (times_all <= stop)
    t = times_all[keep]
    regular = r["stft_power"][:, keep]
    reassigned = r["reassigned_power"][:, keep]
    snr = r["snr_db"][:, keep]
    if len(t) < 4 or len(freqs) < 2 or not reassigned.any():
        return None

    evidence = build_tuned_evidence(regular, reassigned, snr)

    time_candidates = np.flatnonzero(
        abs(t - time_mid) <= max(anchor_time_radius_ms / 1000.0, hop / (2 * sr))
    )
    if seed_freq_hz is not None and np.isfinite(seed_freq_hz):
        freq_candidates = np.flatnonzero(
            abs(freqs - seed_freq_hz) <= anchor_freq_radius_khz * 1000.0
        )
    else:
        freq_candidates = np.arange(len(freqs))
    if not len(time_candidates) or not len(freq_candidates):
        return None
    seeds = evidence[np.ix_(freq_candidates, time_candidates)]
    if seeds.max() < (0.08 if duration < 0.0012 else 0.13):
        if diagnostics is not None:
            diagnostics.update({"model_success": False, "stop_reason": "weak_seed"})
        return None
    a, b = np.unravel_index(np.argmax(seeds), seeds.shape)
    anchor_row = int(freq_candidates[a])
    anchor_col = int(time_candidates[b])

    df = sr / n_fft
    dt = hop / sr
    if max_step_hz is not None:
        upper_step = max_step_hz
    elif experimental_endpoints:
        upper_step = 6000.0
    else:
        upper_step = (110000000 if duration < 0.0012 else 45000000) * dt
    max_velocity = max(2, min(int(round(upper_step / df)), len(freqs) - 1))
    velocities = np.arange(max_velocity + 1)
    rows, columns = evidence.shape

    if left_gap_radius_khz is not None and (
        not np.isfinite(left_gap_radius_khz) or left_gap_radius_khz <= 0
    ):
        raise ValueError("left_gap_radius_khz must be positive or None")

    def follow(direction, prior_velocity=None, min_col=0, limits=None, max_col=None):
        """Exact vectorized DP over frequency-bin and slope-bin states.

        Precompute the admissible predecessor frequencies for every
        possible velocity, then maximize across predecessor velocities in
        one NumPy operation per frame. This preserves the old transition
        scores and tie-breaking, without the Python loop over velocities.
        """
        # Keep the existing rightward limit; steep FM onsets need more room.
        left_step = upper_step
        if max_step_hz is None and not experimental_endpoints:
            left_step = 6000.0 if duration < 0.0012 else 80_000_000 * dt

        left_max_velocity = max(2, min(int(round(left_step / df)), rows - 1))
        velocities = np.arange(left_max_velocity + 1 if direction == -1 else max_velocity + 1)
        use_normal = direction == -1 and left_normal_search
        history = []
        score = np.full((rows, len(velocities)), -1e9)
        if prior_velocity is None:
            score[anchor_row, :] = 0.0
        else:
            score[anchor_row, :] = (
                -cross_seed_velocity_penalty * (velocities - prior_velocity) ** 2
            )

        row_indices = np.arange(rows)
        prev = row_indices[:, None] + direction * velocities[None, :]
        admissible = (prev >= 0) & (prev < rows)
        safe_prev = np.clip(prev, 0, rows - 1)
        previous_rows = np.where(admissible, prev, -1).astype(np.int32)
        # Layout: [candidate velocity, previous velocity].
        transition_cost = jump_penalty * (
            velocities[:, None] - velocities[None, :]
        ) ** 2
        backtrace = []
        compare_left = direction == -1 and left_power_radius is not None
        endpoints = []
        best_score = -1e9
        best_depth = 0
        best_row = anchor_row
        best_velocity = 0

        for depth in range(1, columns):
            col = anchor_col + direction * depth
            if col < min_col or col >= columns or (max_col is not None and col > max_col):
                break

            transitions = score[safe_prev, :] - transition_cost[None, :, :]
            if use_normal:
                # A different predecessor can imply a different secant. Score
                # every transition before selecting the winning predecessor.
                span = len(history) + 1
                speeds = np.arange(span * left_max_velocity + 1) / span
                peaks = _left_normal_peaks(evidence, speeds, dt, df, col)
                delta = _left_displacements(velocities, safe_prev, history)
                transitions += 2.5 * peaks[row_indices[:, None, None], delta]
            choices = np.argmax(transitions, axis=2)
            if use_normal:
                history = [np.broadcast_to(velocities, choices.shape)] + [
                    step[safe_prev, choices] for step in history[:2]
                ]
            best_transition = np.take_along_axis(
                transitions, choices[..., None], axis=2
            )[..., 0]
            if not use_normal:
                best_transition = best_transition + 2.5 * evidence[:, col, None]
            new = best_transition - gap_penalty
            if (prior_velocity is not None
                    and depth * dt < prior_horizon_ms / 1000.0):
                predicted_row = anchor_row - prior_velocity * depth
                new -= cross_seed_position_penalty * (
                    row_indices[:, None] - predicted_row
                ) ** 2
            new[~admissible] = -1e9
            if limits is not None and col in limits:
                center, radius = limits[col]
                new[np.abs(freqs - center) > radius] = -np.inf
                if np.max(new) < -1e8:
                    break
            previous_velocities = np.where(
                admissible, choices, -1
            ).astype(np.int16)
            backtrace.append((previous_rows, previous_velocities))
            score = new
            row, vel = np.unravel_index(np.argmax(score), score.shape)
            if score[row, vel] > best_score:
                best_score = float(score[row, vel])
                best_depth = depth
                best_row = int(row)
                best_velocity = int(vel)
                if compare_left:
                    endpoints.append((depth, best_row, best_velocity))

        if best_depth == 0:
            return []

        def trace(length, row, vel):
            path = []
            for step in range(length, 0, -1):
                path.append((anchor_col + direction * step, row))
                previous_rows, previous_vel = backtrace[step - 1]
                row, vel = int(previous_rows[row, vel]), int(previous_vel[row, vel])
                if row < 0:
                    break
            return path

        original = trace(best_depth, best_row, best_velocity)
        if not compare_left:
            return original
        # Each previous record was optimal at a shorter search horizon.
        # Skip coincident onsets before reconstructing the whole path.
        alternatives = (
            trace(length, row, vel) for length, row, vel in endpoints[:-1]
            if length >= 3 and abs(row - original[-length][1]) * df >= 3000
        )
        return _choose_left_power(original, alternatives, reassigned, df, dt,
                                  left_power_radius, diagnostics)

    branch_events = []
    observe_branches = bool(ridge_branch_diagnostics and diagnostics is not None)
    compare_branches = observe_branches or ridge_preference_config is not None
    overrides = []
    if ridge_preference_config is not None and right_lookahead_frames != 4:
        raise ValueError('ridge preference requires four-frame lookahead')
    commit_frames = 1 if ridge_preference_config is None else ridge_preference_config.get('commit_frames', 1)
    if commit_frames not in (1, 2, 4):
        raise ValueError('commit_frames must be 1, 2 or 4')

    def follow_right_locally(prior_velocity):
        """Commit one transition at a time using a rolling score horizon."""
        reward = 2.5 * evidence[:, anchor_col + 1:] - gap_penalty
        depths = np.arange(1, reward.shape[1] + 1)
        if prior_velocity is not None:
            early = depths * dt < prior_horizon_ms / 1000.0
            predicted_rows = anchor_row - prior_velocity * depths[early]
            reward[:, early] -= cross_seed_position_penalty * (
                np.arange(rows)[:, None] - predicted_rows
            ) ** 2

        next_rows = np.arange(rows)[:, None] - velocities
        valid = next_rows >= 0
        next_rows = np.maximum(next_rows, 0)
        slope_cost = jump_penalty * (velocities[:, None] - velocities) ** 2
        initial_cost = np.zeros(len(velocities))
        if prior_velocity is not None:
            initial_cost = cross_seed_velocity_penalty * (velocities - prior_velocity) ** 2
        cost = np.min(slope_cost + initial_cost, axis=1)

        row = anchor_row
        path = []
        cumulative = 0.0
        best_score = -np.inf
        best_length = 0
        if compare_branches:
            interpolate = RegularGridInterpolator(
                (freqs, t), evidence, bounds_error=False, fill_value=np.nan)
            seed_profile = _normal_ridge_profile(
                interpolate, t[anchor_col], freqs[anchor_row],
                prior_velocity if prior_velocity is not None else 0., dt, df)
        previous_velocity = prior_velocity
        pending_velocities = []
        for i in range(reward.shape[1]):
            if pending_velocities:
                velocity = pending_velocities.pop(0)
                previous_velocity = velocity
                row = int(next_rows[row, velocity])
                cumulative += reward[row, i] - cost[velocity]
                cost = slope_cost[:, velocity]
                path.append((anchor_col + i + 1, row))
                if cumulative > best_score:
                    best_length = len(path)
                    best_score = cumulative
                continue
            stop = min(i + right_lookahead_frames, reward.shape[1])
            future = np.zeros((rows, len(velocities)))
            future_by_frame = {} if compare_branches else None
            for j in range(stop - 1, i, -1):
                if compare_branches:
                    future_by_frame[j] = future
                options = reward[next_rows, j] + future[next_rows, velocities]
                options[~valid] = -np.inf
                future = np.max(options[:, :, None] - slope_cost, axis=1)
            options = reward[next_rows[row], i] + future[next_rows[row], velocities] - cost
            options[~valid[row]] = -np.inf
            velocity = int(np.argmax(options))
            if compare_branches:
                # Distinct vertical local maxima reachable on the next frame.
                # Keep the actual chosen transition even if it is off-peak.
                col = anchor_col + i + 1
                v_valid = np.flatnonzero(valid[row])
                peaks = []
                for v in v_valid:
                    r0 = int(next_rows[row, v])
                    value = evidence[r0, col]
                    if (value > 0 and
                            (r0 == 0 or value >= evidence[r0 - 1, col]) and
                            (r0 == rows - 1 or value >= evidence[r0 + 1, col]) and
                            ((r0 > 0 and value > evidence[r0 - 1, col]) or
                             (r0 < rows - 1 and value > evidence[r0 + 1, col]))):
                        peaks.append(int(v))
                # Compare distinct peaks, not adjacent samples of one peak.
                peaks = sorted(peaks, key=lambda v: (-options[v], v))
                distinct = []
                for v in peaks:
                    if all(abs(v - other) >= 2 for other in distinct):
                        distinct.append(v)
                include_selected = bool(ridge_preference_config and
                                        ridge_preference_config.get("include_selected_peak"))
                if include_selected:
                    # Compare the actual DP choice, even when off-peak. A single
                    # reachable lower maximum suffices. Keep distinct peaks.
                    distinct = [velocity] + [v for v in distinct if v >= velocity + 2]
                # P4: inspect the best four-frame continuation from every
                # admissible first descent, even if its first cell is off-peak.
                # Require a later reachable local maximum separated from the
                # original DP path by at least two frequency bins.
                if (ridge_preference_config and ridge_preference_config.get("four_frame_bifurcation")
                        and stop-i == 4 and include_selected):
                    def preview(v0):
                        rr, vv = row, v0
                        result = []
                        for j in range(i, stop):
                            if j != i:
                                f = future_by_frame[j]
                                opts = reward[next_rows[rr], j] + f[next_rows[rr], velocities] - slope_cost[:, vv]
                                opts[~valid[rr]] = -np.inf
                                vv = int(np.argmax(opts))
                            rr = int(next_rows[rr, vv])
                            result.append(rr)
                        return result
                    base_rows = preview(velocity)
                    for v in v_valid:
                        if v <= velocity or v in distinct:
                            continue
                        for offset, rr in enumerate(preview(int(v))[1:], 1):
                            cc = col + offset
                            value = evidence[rr, cc]
                            if (base_rows[offset]-rr >= 2 and value > 0
                                    and (rr == 0 or value >= evidence[rr-1, cc])
                                    and (rr == rows-1 or value >= evidence[rr+1, cc])
                                    and ((rr > 0 and value > evidence[rr-1, cc])
                                         or (rr < rows-1 and value > evidence[rr+1, cc]))):
                                distinct.append(int(v))
                                break
                if len(distinct) >= 2:
                    predicted = float(previous_velocity if previous_velocity is not None else velocity)
                    continuation = (velocity if include_selected else
                                    min(distinct, key=lambda v: (abs(v - predicted), -options[v])))
                    descending = [v for v in distinct if v > continuation]
                    if descending:
                        alternatives = sorted(set([continuation, velocity] + descending))
                        candidates = []
                        for v0 in alternatives:
                            points = []
                            rr, vv = row, v0
                            for j in range(i, stop):
                                if j != i:
                                    f = future_by_frame[j]
                                    opts = reward[next_rows[rr], j] + f[next_rows[rr], velocities] - slope_cost[:, vv]
                                    opts[~valid[rr]] = -np.inf
                                    vv = int(np.argmax(opts))
                                rr = int(next_rows[rr, vv])
                                cc = anchor_col + j + 1
                                points.append((t[cc], freqs[rr], vv))
                            candidates.append(dict(
                                velocity_bins=int(v0), selected=bool(v0 == velocity),
                                role=("continuation" if v0 == continuation else
                                      "descending" if v0 > continuation else "other"),
                                original_score=float(options[v0]), points=points))
                        # Alternatives can share a point. Sample each unique normal
                        # once, then restore the original order within each path.
                        unique_points = dict.fromkeys(
                            point for candidate in candidates for point in candidate["points"]
                        )
                        positions = np.concatenate([
                            _normal_positions(*point, dt, df) for point in unique_points
                        ])
                        profiles = interpolate(positions).reshape(-1, len(_NORMAL_U))
                        for point, samples in zip(unique_points, profiles):
                            unique_points[point] = _normal_summary(samples)
                        for candidate in candidates:
                            points = [
                                dict(unique_points[point], time_s=float(point[0]),
                                     freq_hz=float(point[1]), velocity_bins=int(point[2]))
                                for point in candidate["points"]
                            ]
                            candidate["points"] = points
                            candidate.update(_branch_profile_summary(points))
                        original_velocity = velocity
                        if ridge_preference_config is not None:
                            proposed = _prefer_descending(candidates, ridge_preference_config, seed_profile)
                            if proposed is not None and proposed != velocity:
                                velocity = proposed
                                chosen = next(c for c in candidates if c["velocity_bins"] == proposed)
                                pending_velocities = [
                                    point["velocity_bins"] for point in chosen["points"][1:commit_frames]]
                                overrides.append((col, original_velocity, velocity))
                        if observe_branches:
                            branch_events.append(dict(
                                time_s=float(t[col]), origin_time_s=float(t[col-1]),
                                origin_freq_hz=float(freqs[row]),
                                predicted_velocity_bins=predicted,
                                velocity_bin_khz_ms=float(df / dt / 1e6),
                                chosen_velocity_bins=velocity,
                                seed_profile=seed_profile,
                                candidates=candidates))
            previous_velocity = velocity
            row = int(next_rows[row, velocity])
            cumulative += reward[row, i] - cost[velocity]
            cost = slope_cost[:, velocity]
            path.append((anchor_col + i + 1, row))
            if cumulative > best_score:
                best_length = len(path)
                best_score = cumulative
        return path[:best_length]

    _profile_dp_begin = time.perf_counter() if diagnostics is not None else None
    left = follow(-1)
    prior_velocity = None
    if len(left) >= 3:
        ordered = sorted(left + [(anchor_col, anchor_row)])
        last_rows = np.asarray([row for _, row in ordered[-8:]])
        prior_velocity = float(np.clip(
            np.median(-np.diff(last_rows)), 0, max_velocity
        ))
    right = (follow(1, prior_velocity) if right_lookahead_frames is None
             else follow_right_locally(prior_velocity))
    path = sorted(set(left + [(anchor_col, anchor_row)] + right))
    minimum_duration = (min(0.00025, 0.3 * duration) if duration < 0.0012 else 0.0005)

    _profile_dp_end = time.perf_counter() if diagnostics is not None else None
    minimum_points = 3 if duration < 0.0012 else 4
    if len(path) < minimum_points:
        if diagnostics is not None:
            diagnostics.update({"model_success": False, "stop_reason": "too_few_points"})
        return None
    if t[path[-1][0]] - t[path[0][0]] < minimum_duration:
        if diagnostics is not None:
            diagnostics.update({"model_success": False, "stop_reason": "too_short"})
        return None

    def sample(track, cone_limits=None):
        sample_cols, sample_rows = np.asarray(track).T
        # The reassigned image is already concentrated around the ridge.
        # Refine the FFT-cell centre with its original (unsmoothed) power in a
        # bounded +/-3-bin neighborhood. A Gaussian proximity kernel stops a
        # distant harmonic pulling the centroid away from the selected path.
        ridge_frequencies = freqs[sample_rows].astype(float).copy()
        if subbin_refine:
            for j, (ri, ci) in enumerate(zip(sample_rows, sample_cols)):
                if left_normal_search and ci < anchor_col:
                    continue
                neighbors = np.arange(max(0, ri - 3), min(rows, ri + 4))
                if cone_limits is not None and ci in cone_limits:
                    center, width = cone_limits[ci]
                    neighbors = neighbors[abs(freqs[neighbors] - center) <= width]
                weights = np.maximum(0.0, reassigned[neighbors, ci]) * np.exp(
                    -0.5 * ((neighbors - ri) / 2.25) ** 2
                )
                if np.sum(weights) > 1e-30:
                    ridge_frequencies[j] = float(
                        np.dot(freqs[neighbors], weights) / np.sum(weights)
                    )
        amplitude = np.sqrt(regular[sample_rows, sample_cols] / max(regular.max(), 1e-30))
        curve = np.column_stack([t[sample_cols], ridge_frequencies, amplitude])
        if left_normal_search:
            _position_left_peaks(
                curve, sample_rows, sample_cols, np.searchsorted(sample_cols, anchor_col),
                evidence, regular, t, freqs, dt, df,
            )
        return curve

    curve = sample(path)
    cuts = []
    lower, upper = -np.inf, np.inf
    if check_gap_alignment and len(curve) >= 13:
        from .gap_alignment import trim_misaligned_bridges
        support = RegularGridInterpolator(
            (freqs, t), evidence, bounds_error=False, fill_value=0.0,
        )(curve[:, [1, 0]])
        retained, cuts = trim_misaligned_bridges(
            curve, support, t[anchor_col], minimum_duration,
            max_gap_frames=max_gap_frames, left_fragment_min_db=left_fragment_min_db,
        )
        if cuts:
            original_path = path
            original_curve = curve
            if retained[-1, 0] < curve[-1, 0]:
                upper = retained[-1, 0]
                right = [(c, r) for c, r in right if t[c] <= upper]
            if retained[0, 0] > curve[0, 0]:
                # The global backward DP may have bent away from a real
                # onset to reach the other fragment. Refit only that side.
                lower = max(sum(c["gap_s"]) / 2 for c in cuts
                            if c["gap_s"][1] <= t[anchor_col])
                left = follow(-1, min_col=np.searchsorted(t, lower))
            path = sorted(left + [(anchor_col, anchor_row)] + right)
            curve = sample(path)
            if (len(path) < minimum_points or curve[0, 0] < lower
                    or curve[-1, 0] - curve[0, 0] < minimum_duration):
                # A new optimum may be shorter. Keep the supported portion
                # of the original path rather than losing the detection.
                curve = retained
                path = [point for point, row in zip(original_path, original_curve)
                        if retained[0, 0] <= row[0] <= retained[-1, 0]]
    replay_left = None
    completion_options = {}
    if left_gap_radius_khz is not None or cone_khz_per_ms is not None:
        from .gap_alignment import gap_cones, left_gap_predictions
        support_at = RegularGridInterpolator(
            (freqs, t), evidence, bounds_error=False, fill_value=0.0,
        )
        support = support_at(curve[:, [1, 0]])
        pivot = path.index((anchor_col, anchor_row))
    if cone_khz_per_ms is not None:
        completion_options = dict(cone_khz_per_ms=cone_khz_per_ms, support_at=support_at)
        searches = []
        for direction in (-1, 1):
            limits = {}
            for indices, centers, widths in gap_cones(
                    curve, support, pivot, direction, cone_khz_per_ms):
                cols = [path[i][0] for i in indices]
                limits.update(zip(cols, zip(centers, widths)))
                searches.append(dict(direction=direction, times_s=t[cols].tolist(),
                                     center_hz=centers.tolist(), radius_hz=widths.tolist()))
            if not limits or not any(
                max(abs(freqs[row] - limits[c][0]), abs(point[1] - limits[c][0])) > limits[c][1]
                for (c, row), point in zip(path, curve) if c in limits
            ):
                continue
            cone_limits = limits.copy()
            # Keep the reliable segment that defined the cone fixed.
            near = min(limits, key=lambda c: abs(c - anchor_col))
            for c, row in path:
                if 0 < direction * (c - anchor_col) < abs(near - anchor_col):
                    limits[c] = (freqs[row], 0.)
            if direction < 0:
                constrained = follow(-1, min_col=np.searchsorted(t, lower), limits=limits)
                replay_left = sample(constrained + [path[pivot]], cone_limits)[:-1]
            else:
                trial = follow(1, prior_velocity, limits=limits, max_col=path[-1][0])[::-1]
                if not trial or trial[-1][0] < near - 1:
                    trial = [point for point in path[pivot+1:] if point[0] < near]
                if (trial and len(trial) + pivot + 1 >= minimum_points
                        and t[trial[-1][0]] - t[path[0][0]] >= minimum_duration):
                    right = trial
                    path = path[:pivot + 1] + right
                    curve = sample(path, cone_limits)
                    if right[-1][0] < max(limits):
                        upper = t[right[-1][0]]
        if diagnostics is not None:
            diagnostics["cone_search"] = searches
    elif left_gap_radius_khz is not None:
        limits = {}
        searches = []
        for indices, predicted, slope in left_gap_predictions(curve, support, pivot):
            cols = [path[i][0] for i in indices]
            limits.update((c, (f, left_gap_radius_khz * 1000)) for c, f in zip(cols, predicted))
            searches.append(dict(start_s=float(t[cols[0]]), end_s=float(t[cols[-1]]),
                                 slope_khz_ms=float(slope * 1e-6)))
        if any(c in limits and abs(freqs[row] - limits[c][0]) > limits[c][1]
               for c, row in path):
            constrained = follow(-1, min_col=np.searchsorted(t, lower), limits=limits)
            replay_left = sample(constrained + [path[pivot]])[:-1]
        if diagnostics is not None:
            diagnostics["left_gap_search"] = searches
    if diagnostics is not None:
        diagnostics["gap_alignment"] = cuts
    last_col = right[-1][0] if right else anchor_col
    if diagnostics is not None and ridge_preference_config is not None:
        diagnostics["ridge_preference_overrides"] = [
            dict(time_s=float(t[col]), original_velocity=int(v0), chosen_velocity=int(v1))
            for col,v0,v1 in overrides if col <= last_col]
    if observe_branches:
        diagnostics["ridge_branch_diagnostics"] = {
            "metric": "0.5ms=5kHz", "evidence_scale": "positive dB contrast / 32",
            "lookahead_frames": right_lookahead_frames,
            "events": [event for event in branch_events if event["time_s"] <= t[last_col]],
            "mode": "rolling" if right_lookahead_frames is not None else "unsupported_global",
        }
        diagnostics["ridge_branch_diagnostics"]["dp_points_s_hz"] = [
            [float(t[col]), float(freqs[row])] for col, row in path
        ]
    _profile_path = time.perf_counter() if diagnostics is not None else None
    completion_diag = None
    if normal_edge_completion is None:
        normal_edge_completion = experimental_endpoints
    if complete_ends and normal_edge_completion:
        from .ridge_completion import extend_ridge_along_normal
        curve, completion_diag = extend_ridge_along_normal(
            curve, times_s=t, freqs_hz=freqs, evidence=evidence, snr_db=snr,
            stft_power=regular,
            min_snr_db=0.0 if experimental_endpoints else extension_min_snr_db,
            max_weak_frames=4 if experimental_endpoints else 2,
            **completion_options,
        )
    elif complete_ends:
        from .ridge_completion import extend_ridge_edges
        curve, completion_diag = extend_ridge_edges(
            y, sr, curve, bounds_s=(start, stop),
            n_fft=n_fft, hop=hop,
            # Fixed permissive probe, independent of the swept final thresholds.
            # Geometry, bounded window and all downstream safety guards remain.
            min_snr_db=0.0 if experimental_endpoints else extension_min_snr_db,
            max_weak_frames=4 if experimental_endpoints else 2,
            return_diagnostics=True,
            **completion_options,
        )
    if (cuts or np.isfinite(upper)) and complete_ends:
        # Completion must not reconnect a rejected fragment.
        keep = (curve[:, 0] >= lower) & (curve[:, 0] <= upper)
        completion_diag["left_points"] -= int(np.sum(curve[:, 0] < lower))
        completion_diag["right_points"] -= int(np.sum(curve[:, 0] > upper))
        curve = curve[keep]
        completion_diag.update(start_time_s=float(curve[0, 0]), end_time_s=float(curve[-1, 0]))
        span = t[-1] - t[0] if normal_edge_completion else stop - start
        completion_diag["coverage_fraction"] = float(
            np.clip((curve[-1, 0] - curve[0, 0]) / span, 0, 1)
        )
    if diagnostics is not None and endpoint_score_config is not None:
        from .endpoint_stop_score import V1_STANDARD_CONFIG, extract_indicators, propose_right_stop
        if endpoint_score_config == "default":
            endpoint_score_config = V1_STANDARD_CONFIG
        indicators = extract_indicators(
            curve, times_s=t, freqs_hz=freqs, evidence=evidence, snr_db=snr,
        )
        score_diagnostic = propose_right_stop(
            indicators, start_s=float(t[anchor_col]), **endpoint_score_config,
        )
        score_diagnostic["indicators"] = indicators
        score_diagnostic["start_s"] = float(t[anchor_col])
        diagnostics["endpoint_stop_score_v0"] = score_diagnostic
    _profile_completed = time.perf_counter() if diagnostics is not None else None
    tail_diag = None
    if trim_weak_tail:
        # Apply confidence checks to the ENTIRE observed ridge (global DP
        # plus any completion), before the frequency-only tail correction.
        # Original STFT power and SNR are compared at each ridge location.
        from .ridge_confidence import trim_weak_right_tail
        protected_until = None
        if ridge_preference_config and ridge_preference_config.get("protect_descending_tail"):
            protected_until = _protected_descent_end(
                right, overrides, t, evidence, snr,
                min_snr_db=tail_min_snr_db)
        curve, tail_diag = trim_weak_right_tail(
            curve, times_s=t, freqs_hz=freqs,
            protected_until_s=protected_until,
            stft_power=regular, snr_db=snr,
            min_snr_db=tail_min_snr_db,
            min_relative_db=tail_min_relative_db,
            return_diagnostics=True,
        )
    _profile_trimmed = time.perf_counter() if diagnostics is not None else None
    endpoint_diag = None
    if refine_endpoints:
        from .endpoint_refinement import refine_ridge_endpoint
        curve, endpoint_diag = refine_ridge_endpoint(
            curve, tail_fraction=endpoint_tail_fraction,
            times_s=t, freqs_hz=freqs, stft_power=regular,
            return_diagnostics=True,
        )
    echo_diag = None
    if trim_echo_rebound:
        from .ridge_confidence import trim_rebound_echo_tail
        curve, echo_diag = trim_rebound_echo_tail(
            curve, return_diagnostics=True,
        )
    experimental_diag = None
    if experimental_endpoints:
        from .asymmetric_endpoints import refine_asymmetric_endpoints
        curve, experimental_diag = refine_asymmetric_endpoints(
            curve, times_s=t, freqs_hz=freqs, evidence=evidence, snr_db=snr,
            anchor_time_s=float(t[anchor_col]),
            left_snr_db=experimental_left_snr_db,
            right_evidence_pct=experimental_right_evidence_pct,
            min_points=3 if duration < 0.0012 else 4,
            min_duration_s=minimum_duration,
        )
    # The tail filters use whole-track statistics and relative indices.
    # Apply the new left path only after they have decided the original end.
    if replay_left is not None and curve is not None:
        suffix = curve[curve[:, 0] >= t[anchor_col]]
        if len(suffix) and suffix[0, 0] == t[anchor_col]:
            proposed = np.concatenate((replay_left, suffix))
            if (len(proposed) >= minimum_points and
                    proposed[-1, 0] - proposed[0, 0] >= minimum_duration):
                curve = proposed
    if diagnostics is not None:
        _profile_end = time.perf_counter()
        diagnostics["timings_ms"] = {
            "reassignment_fft": round(1000 * (_profile_fft - _profile_start), 3),
            "evidence_and_setup": round(1000 * (_profile_dp_begin - _profile_fft), 3),
            "global_dp": round(1000 * (_profile_dp_end - _profile_dp_begin), 3),
            "ridge_sampling": round(1000 * (_profile_path - _profile_dp_end), 3),
            "completion": round(1000 * (_profile_completed - _profile_path), 3),
            "confidence": round(1000 * (_profile_trimmed - _profile_completed), 3),
            "endpoint": round(1000 * (_profile_end - _profile_trimmed), 3),
            "total": round(1000 * (_profile_end - _profile_start), 3),
        }
        diagnostics.update({
            "tracking_method": "reassignment_flattop",
            "tracking_algorithm": "second_order_global_dp",
            "cross_seed_velocity_bins_per_frame": prior_velocity,
            "cross_seed_position_penalty": float(cross_seed_position_penalty),
            "subbin_refine": bool(subbin_refine),
            "endpoint_refinement": endpoint_diag,
            "ridge_completion": completion_diag,
            "tail_confidence": tail_diag,
            "echo_tail_confidence": echo_diag,
            "trim_weak_tail": bool(trim_weak_tail),
            "trim_echo_rebound": bool(trim_echo_rebound),
            "complete_ends": bool(complete_ends),
            "peak_anchored_window": bool(peak_anchored_window),
            "refine_endpoints": bool(refine_endpoints),
            "reassignment_n_fft": int(n_fft),
            "reassignment_hop": int(hop),
            "evidence_profile": "experimental_unclipped_512_h28",
            "reassignment_snr_min_db": float(snr_min_db),
            "reassignment_snr_full_db": float(snr_full_db),
            "search_margin_ms": float(search_margin_ms),
            "right_lookahead_frames": right_lookahead_frames,
            "anchor_time_offset_ms": float((t[anchor_col] - time_mid) * 1000.0),
            "anchor_freq_offset_khz": (
                float((freqs[anchor_row] - seed_freq_hz) / 1000.0)
                if seed_freq_hz is not None and np.isfinite(seed_freq_hz) else None
            ),
            "reassignment_valid_fraction": r["valid_fraction"],
            "model_success": curve is not None,
            "final_points": int(len(curve)) if curve is not None else 0,
        })
        if experimental_endpoints:
            diagnostics["experimental_endpoint_refinement"] = experimental_diag
            if curve is None:
                diagnostics["stop_reason"] = experimental_diag["stop_reason"]
    if diagnostics is not None and curve is not None:
        sample_evidence = RegularGridInterpolator(
            (freqs, t), evidence, bounds_error=False, fill_value=0.0,
        )
        diagnostics["ridge_evidence"] = sample_evidence(curve[:, [1, 0]]).tolist()
        # Sample the final positions, independently of optional endpoint scoring.
        sample_snr = RegularGridInterpolator(
            (freqs, t), snr, bounds_error=False, fill_value=0.0,
        )
        diagnostics["ridge_snr_db"] = sample_snr(curve[:, [1, 0]]).tolist()
    if diagnostics is not None and endpoint_score_config is not None:
        diagnostics["endpoint_stop_score_v0"]["current_time_s"] = (
            None if curve is None else float(curve[-1, 0])
        )
    return curve


def track_reassigned_candidate(y, sr, candidate: dict, *, use_broad_seed=True,
                               diagnostics=None, **kwargs):
    """Track directly from a detector candidate using its true time bounds.

    Adaptive V4 reports `time_mid` at its strongest peak, not necessarily
    the middle of the chirp. Use the *bbox* to set the analysis limits, while
    keeping the peak time and peak frequency together as the seed. When a
    valid coarse broad-FM seed is present, use its own matched time coordinate.
    """
    seed_time = float(candidate["time_mid"])
    seed_freq = float(candidate["peak_freq_hz"])
    if use_broad_seed:
        coarse_freq = candidate.get("broad_fm_seed_freq_hz")
        coarse_time = candidate.get("coarse_seed_time_s")
        if (coarse_freq is not None and coarse_time is not None
                and np.isfinite(coarse_freq) and np.isfinite(coarse_time)):
            seed_time = float(coarse_time)
            seed_freq = float(coarse_freq)
    bounds = None
    if candidate.get("t_start") is not None and candidate.get("t_end") is not None:
        a, b = float(candidate["t_start"]), float(candidate["t_end"])
        if np.isfinite([a, b]).all() and a < b:
            bounds = (a, b)
    return track_reassigned_ridge(
        y, sr,
        time_mid=seed_time,
        duration=float(candidate["duration"]),
        seed_freq_hz=seed_freq,
        time_bounds_s=bounds,
        diagnostics=diagnostics,
        **kwargs,
    )


def track_and_group_candidates(
    y, sr, candidates=None, *, tracking_kwargs=None, grouping_kwargs=None,
    cleanup_h2=True,
):
    """Track Adaptive V4 candidates and group their overlapping trajectories.

    Returns a dict with 'groups', 'untracked_candidate_indices',
    'candidate_count' and 'tracking_diagnostics'. Each group contains
    independent trajectories unless the shared frequency/slope supports a
    conservative stitch. Grouping is NOT evidence of a single bat passage.

    If candidates is None, the stable Adaptive V4 candidate detector is used.
    None of the annotated/manual tracks is required.
    Confirmed H2 tails are removed before grouping unless cleanup_h2=False.
    """
    from .chirp_union import group_overlapping_chirps
    if candidates is None:
        from .detection import detect_candidates_snr_blobs
        candidates = detect_candidates_snr_blobs(
            y, sr, slope_filter_mode="adaptive_v4"
        )
    candidates = list(candidates)
    kwargs = dict(tracking_kwargs or {})
    groups_kwargs = dict(grouping_kwargs or {})
    successes = []
    indices = []
    failed = []
    diagnostics = []
    for index, candidate in enumerate(candidates):
        detail = {}
        curve = track_reassigned_candidate(
            y, sr, candidate, diagnostics=detail, **kwargs
        )
        diagnostics.append(detail)
        if curve is None:
            failed.append(index)
        else:
            successes.append(curve)
            indices.append(index)
    if cleanup_h2 and len(successes) >= 2:
        from .harmonic_cleanup import clean_h2_tracks
        tracks = {}
        for index, curve in zip(indices, successes):
            detail = diagnostics[index]
            if len(curve) >= 3 and "ridge_evidence" in detail and "ridge_snr_db" in detail:
                tracks[index] = np.column_stack((
                    curve[:, 0]*1000, curve[:, 1]/1000,
                    detail["ridge_evidence"], detail["ridge_snr_db"],
                ))
        cuts = {}
        cleaned = clean_h2_tracks(tracks, diagnostics=cuts)
        for pos, index in enumerate(indices):
            if index not in cuts:
                continue
            n = len(cleaned[index])
            successes[pos] = successes[pos][:n].copy()
            detail = diagnostics[index]
            detail["h2_cleanup"] = cuts[index]
            detail["final_points"] = n
            for field in ("ridge_evidence", "ridge_snr_db"):
                detail[field] = detail[field][:n]
            if "endpoint_stop_score_v0" in detail:
                detail["endpoint_stop_score_v0"]["current_time_s"] = float(successes[pos][-1, 0])
    return {
        "groups": group_overlapping_chirps(
            successes, source_ids=indices, **groups_kwargs
        ),
        "untracked_candidate_indices": failed,
        "candidate_count": len(candidates),
        "tracking_diagnostics": diagnostics,
    }
