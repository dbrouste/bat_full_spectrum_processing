"""Conservative STFT-guided completion for reassigned bat-call ridges.

The completion recovers observed ridge energy rather than extrapolating points
outside the recording. All times are absolute (seconds).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import stft
from .gap_alignment import project_cone


def _cone_seed(ordered, support_at):
    """Only supported samples can move the apex or influence the fitted slope."""
    if support_at is None:
        raise ValueError("cone search requires support_at(frequency_time_pairs)")
    good = ordered[support_at(ordered[:, [1, 0]]) >= .26]
    return list(good[-5:, :2])


def extend_ridge_edges(y, sr, curve, *, bounds_s, n_fft=512, hop=24,
                       max_extension_ms=5.0, search_radius_khz=10.0,
                       frequency_penalty=0.14, min_snr_db=17.0,
                       max_weak_frames=2, slope_momentum=0.75,
                       min_extension_points=5,
                       extend_left=True, extend_right=True,
                       return_diagnostics=False, cone_khz_per_ms=None, support_at=None):
    """Complete a partial descending-FM ridge from a bounded signal region.

    Candidate points must follow an extrapolated local slope and match a
    strong local STFT SNR. The original points and amplitudes are unchanged.
    Small isolated apparent extensions are discarded. Optional diagnostics
    report the number of points added on each side. In cone mode, supply
    support_at for sampling Evidence at (frequency_hz, time_s) coordinates.
    """
    x = np.asarray(y)
    path = np.asarray(curve, dtype=float)
    if x.ndim != 1 or sr <= 0:
        raise ValueError("expected finite mono recording and positive sr")
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 3:
        raise ValueError("curve must be Nx3 with at least three observations")
    if not np.isfinite(path).all() or not np.all(np.diff(path[:, 0]) > 0):
        raise ValueError("curve must be finite and strictly ordered by time")
    if len(bounds_s) != 2 or not np.isfinite(bounds_s).all():
        raise ValueError("bounds_s must contain two finite values")
    lower, upper = map(float, bounds_s)
    if lower >= upper or n_fft < 32 or not 1 <= hop <= n_fft or len(x) < n_fft:
        raise ValueError("invalid bounds, FFT size or hop")
    if not (max_extension_ms > 0 and search_radius_khz > 0
            and frequency_penalty >= 0 and min_snr_db >= 0
            and max_weak_frames >= 0 and 0 <= slope_momentum < 1
            and min_extension_points >= 1):
        raise ValueError("invalid extension parameters")

    left_bound = max(lower, path[0, 0] - max_extension_ms / 1000)
    right_bound = min(upper, path[-1, 0] + max_extension_ms / 1000)
    pad = 0.003
    s0 = max(0, int((left_bound - pad) * sr))
    s1 = min(len(x), int((right_bound + pad) * sr))
    if s1 - s0 < n_fft:
        result = path.copy()
        diag = {"left_points": 0, "right_points": 0}
        return (result, diag) if return_diagnostics else result
    # Keep the original float64 numerical path without copying an entire
    # multi-second WAV at every detection. Validate only the local segment.
    segment = np.asarray(x[s0:s1], dtype=np.float64)
    if not np.isfinite(segment).all():
        raise ValueError("expected finite mono recording and positive sr")
    freqs, times_local, coeff = stft(
        segment, fs=sr, window="flattop", nperseg=n_fft,
        noverlap=n_fft-hop, boundary=None, padded=False,
    )
    times = times_local + s0 / sr
    use = (freqs >= 20000) & (freqs <= min(150000, sr / 2))
    freqs = freqs[use]
    power = abs(coeff[use, :]) ** 2
    if len(freqs) < 2 or power.size == 0:
        result = path.copy()
        diag = {"left_points": 0, "right_points": 0}
        return (result, diag) if return_diagnostics else result
    log_power = 10 * np.log10(np.maximum(power, 1e-30))
    baseline = np.percentile(log_power, 20, axis=1)
    snr = gaussian_filter(
        np.maximum(0, log_power - baseline[:, None]), (.6, .35)
    )
    scale = max(float(np.max(power)), 1e-30)
    weak_skipped = {"left": 0, "right": 0}

    def side(direction):
        if direction == -1:
            seed = path[:min(6, len(path))]
            edge = path[0]
            stop = left_bound
        else:
            seed = path[-min(6, len(path)):]
            edge = path[-1]
            stop = right_bound
        if cone_khz_per_ms is not None:
            history = _cone_seed(path[::direction], support_at)
            if len(history) < 5:
                return []
            seed = np.asarray(history)
        fit_t = seed[:, 0] * 1000
        slope = float(
            np.polyfit(fit_t - fit_t[0], seed[:, 1], 1)[0] * 1000
        )
        # Do not impose downward FM on a CF or ascending call.
        if not np.isfinite(slope) or slope >= -1e5:
            return []
        reference_frame = int(np.argmin(abs(times - edge[0])))
        last_time, last_freq = float(edge[0]), float(edge[1])
        missing = 0
        saved = []
        for j in range(
            reference_frame + direction,
            len(times) if direction == 1 else -1, direction
        ):
            tj = float(times[j])
            if (direction < 0 and tj < stop) or (direction > 0 and tj > stop):
                break
            if (tj - last_time) * direction <= 0:
                continue
            pred = last_freq + slope * (tj - last_time)
            radius = search_radius_khz * 1000
            if cone_khz_per_ms is not None:
                pred, width = project_cone(history, tj, cone_khz_per_ms)
                radius = min(radius, width)
            candidate = np.flatnonzero(abs(freqs - pred) <= radius)
            if not len(candidate):
                if cone_khz_per_ms is None:
                    break
                missing += 1
                if missing > max_weak_frames:
                    break
                continue
            scores = (
                snr[candidate, j] - frequency_penalty *
                ((freqs[candidate] - pred) / 1000) ** 2
            )
            best = int(candidate[int(np.argmax(scores))])
            if snr[best, j] < min_snr_db:
                missing += 1
                weak_skipped["left" if direction == -1 else "right"] += 1
                if missing > max_weak_frames:
                    break
                # A weak frame can be BRIDGED when a coherent ridge resumes,
                # but must never become a returned trajectory point itself.
                continue
            near = np.arange(max(0, best - 2), min(len(freqs), best + 3))
            if cone_khz_per_ms is not None:
                near = near[abs(freqs[near] - pred) <= radius]
            weights = np.maximum(0, snr[near, j] - 1) * np.exp(
                -.5 * ((freqs[near] - freqs[best]) / 2500) ** 2
            )
            next_freq = (
                float(freqs[best]) if not weights.sum()
                else float(np.dot(freqs[near], weights) / weights.sum())
            )
            if cone_khz_per_ms is not None:
                if support_at([[next_freq, tj]])[0] < .26:
                    missing += 1
                    weak_skipped["left" if direction == -1 else "right"] += 1
                    if missing > max_weak_frames:
                        break
                    continue
                history = [*history[-4:], (tj, next_freq)]
            missing = 0
            # Enforce the chirp's direction but permit small local jitter.
            if direction < 0 and next_freq < last_freq - 750:
                break
            if direction > 0 and next_freq > last_freq + 750:
                break
            if cone_khz_per_ms is None:
                observed_slope = (next_freq - last_freq) / (tj - last_time)
                slope = (
                    slope_momentum * slope + (1 - slope_momentum) *
                    np.clip(observed_slope, -120e6, -.1e6)
                )
            saved.append([
                tj, next_freq, float(np.sqrt(power[best, j] / scale))
            ])
            last_time, last_freq = tj, next_freq
        return saved if len(saved) >= min_extension_points else []

    before = side(-1) if extend_left else []
    after = side(1) if extend_right else []
    completed = np.concatenate([
        np.asarray(before[::-1], dtype=float).reshape(-1, 3),
        path.copy(),
        np.asarray(after, dtype=float).reshape(-1, 3),
    ])
    # Suppress rounding-induced duplicate timestamps.
    keep = np.concatenate(([True], np.diff(completed[:, 0]) > 0))
    completed = completed[keep]
    diag = {
        "left_points": len(before),
        "right_points": len(after),
        "weak_skipped_left": weak_skipped["left"],
        "weak_skipped_right": weak_skipped["right"],
        "min_snr_db": float(min_snr_db),
        "start_time_s": float(completed[0, 0]),
        "end_time_s": float(completed[-1, 0]),
        "coverage_fraction": float(np.clip(
            (completed[-1, 0] - completed[0, 0]) / (upper - lower), 0, 1
        )),
    }
    return (completed, diag) if return_diagnostics else completed


def extend_ridge_along_normal(curve, *, times_s, freqs_hz, evidence,
                              snr_db, stft_power, min_snr_db,
                              max_weak_frames, min_extension_points=5,
                              cone_khz_per_ms=None, support_at=None):
    """Extend a descending ridge on the same evidence grid used for trimming."""
    dt_ref, df_ref = 0.0005, 5000.0
    hop = float(times_s[1] - times_s[0])
    offsets = np.linspace(-1.0, 1.0, 49)
    time_indices = np.arange(len(times_s))
    freq_indices = np.arange(len(freqs_hz))
    power_scale = max(float(stft_power.max()), 1e-30)

    def side(direction):
        ordered = curve if direction == 1 else curve[::-1]
        history = list(ordered[-4:, :2])
        last_time, last_freq = ordered[-1, :2]
        if cone_khz_per_ms is not None:
            history = _cone_seed(ordered, support_at)
            if len(history) < 5:
                return [], 0
        edge = last_time
        frames = times_s[::direction]
        saved = []
        missing = skipped = 0
        for center in frames[(frames - edge) * direction > 0]:
            if (center - last_time) * direction <= 0:
                continue
            fit_t, fit_f = np.asarray(history).T
            slope = np.polyfit((fit_t - last_time) / dt_ref, fit_f / df_ref, 1)[0]
            if slope >= -0.01:
                break
            normal = np.array([-slope, 1.0]) / np.hypot(slope, 1.0)
            radius = min(0.6, hop / (2 * dt_ref * normal[0]))
            steps = offsets * radius
            sample_t = center + steps * normal[0] * dt_ref
            if cone_khz_per_ms is not None:
                predicted_f, _ = project_cone(history, center, cone_khz_per_ms)
            else:
                predicted_f = last_freq + slope * (center - last_time) * df_ref / dt_ref
            sample_f = predicted_f + steps * normal[1] * df_ref
            valid = (
                ((sample_t - last_time) * direction > 0)
                & (abs(sample_t - edge) <= 0.005)
                & (sample_t >= times_s[0]) & (sample_t <= times_s[-1])
                & (sample_f >= freqs_hz[0]) & (sample_f <= freqs_hz[-1])
                & ((sample_f - last_freq) * direction <= 750)
            )
            coords = (
                np.interp(sample_f, freqs_hz, freq_indices),
                np.interp(sample_t, times_s, time_indices),
            )
            support = map_coordinates(evidence, coords, order=1)
            local_snr = map_coordinates(snr_db, coords, order=1)
            valid &= (support > 0) & (local_snr >= min_snr_db)
            if cone_khz_per_ms is not None:
                axis, width = project_cone(history, sample_t, cone_khz_per_ms)
                valid &= (abs(sample_f - axis) <= width) & (support >= .26)
            if not valid.any():
                missing += 1
                skipped += 1
                if missing > max_weak_frames:
                    break
                continue
            best = int(np.argmax(np.where(valid, support, -np.inf)))
            last_time, last_freq = sample_t[best], sample_f[best]
            power = map_coordinates(stft_power, np.asarray(coords)[:, best:best + 1],
                                    order=1)[0]
            saved.append((last_time, last_freq, np.sqrt(power / power_scale)))
            history = [*history[1:], (last_time, last_freq)]
            missing = 0
        return (saved if len(saved) >= min_extension_points else []), skipped

    before, skipped_left = side(-1)
    after, skipped_right = side(1)
    completed = np.concatenate((
        np.asarray(before[::-1]).reshape(-1, 3),
        curve,
        np.asarray(after).reshape(-1, 3),
    ))
    return completed, {
        "search_direction": "local_normal",
        "left_points": len(before),
        "right_points": len(after),
        "weak_skipped_left": skipped_left,
        "weak_skipped_right": skipped_right,
        "min_snr_db": float(min_snr_db),
        "start_time_s": float(completed[0, 0]),
        "end_time_s": float(completed[-1, 0]),
        "coverage_fraction": float(
            (completed[-1, 0] - completed[0, 0]) / (times_s[-1] - times_s[0])
        ),
    }
