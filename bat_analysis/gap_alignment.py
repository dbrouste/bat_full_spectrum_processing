"""Check ridge continuity across gaps in tuned Evidence."""
import numpy as np


def project_cone(history, times, cone_khz_per_ms):
    """Project in either time direction from the last supported observation."""
    points = np.asarray(history)[-5:, :2]
    origin, frequency = points[-1]
    x = points[:, 0] - origin
    x -= x.mean()
    slope = np.dot(x, points[:, 1] - frequency) / np.dot(x, x)
    delta = times - origin
    return frequency + slope * delta, abs(delta) * (cone_khz_per_ms * 1e6)


def gap_cones(curve, support, pivot, direction, cone_khz_per_ms):
    """Bound the missing frames and first reconnection, looking away from pivot."""
    indices = np.arange(len(curve))[pivot::direction]
    weak = np.asarray(support)[indices] < .26
    runs = np.flatnonzero(np.diff(np.r_[False, weak, False])).reshape(-1, 2)
    for begin, end in runs:
        if end - begin < 3 or begin < 5 or weak[begin-5:begin].any():
            continue
        history = curve[indices[begin-5:begin]]
        gap = indices[begin:end+1]
        center, radius = project_cone(history, curve[gap, 0], cone_khz_per_ms)
        yield gap, center, radius


def left_gap_predictions(curve, support, anchor_index, threshold=0.26):
    """Predict through low-support runs from the last five reliable frames.

    Paths are chronological. The backward scan starts at the anchor. Include
    the first possible reconnection on the far side of each gap.
    """
    weak = np.asarray(support[:anchor_index + 1]) < threshold
    runs = np.flatnonzero(np.diff(np.r_[False, weak, False])).reshape(-1, 2)
    for start, stop in runs[::-1]:
        if stop - start < 3 or stop + 5 > len(weak) or weak[stop:stop + 5].any():
            continue
        fit = curve[stop:stop + 5, :2]
        x = fit[:, 0] - fit[0, 0]
        slope, intercept = np.polyfit(x, fit[:, 1], 1)
        indices = np.arange(max(0, start - 1), stop)
        predicted = intercept + slope * (curve[indices, 0] - fit[0, 0])
        yield indices, predicted, slope


def _project(points, midpoint_ms):
    """Theil–Sen line in ms and kHz, centered at the gap midpoint."""
    t = points[:, 0] * 1000 - midpoint_ms
    f = points[:, 1] / 1000
    i, j = np.triu_indices(len(t), 1)
    slope = np.median((f[j] - f[i]) / (t[j] - t[i]))
    offsets = f - slope * t
    prediction = np.median(offsets)
    return slope, prediction, np.median(np.abs(offsets - prediction))


def trim_misaligned_bridges(curve, support, anchor_s, min_duration_s, *,
                            max_gap_frames=3, left_fragment_min_db=-35.0):
    """Keep the anchor component. Input columns are seconds, Hz, amplitude.

    The Evidence cutoff is the default DP break-even reward (0.65 / 2.5).
    Check flat bridges geometrically in both directions. On the left only,
    also compare peak amplitudes across longer gaps, even for aligned ridges.
    """
    if len(curve) < 13 or not curve[0, 0] <= anchor_s <= curve[-1, 0]:
        return curve, []
    support = np.asarray(support)
    weak = support < 0.26
    kept, cuts = _trim_bridges(curve, support, weak, anchor_s, min_duration_s,
                               max_gap_frames, left_fragment_min_db)
    if cuts:
        return kept, cuts

    # A single supported frame can split a dropout and invalidate the
    # slope fit on the anchor side. Retry only the geometric check.
    isolated = np.flatnonzero(weak[:-2] & ~weak[1:-1] & weak[2:]) + 1
    spikes = [i for i in isolated if i >= 3 and weak[i-3:i].all()
              and curve[i+1, 0] < anchor_s]
    if not spikes:
        return kept, cuts
    adjusted = support.copy()
    adjusted[spikes] = 0.
    return _trim_bridges(curve, adjusted, adjusted < 0.26, anchor_s, min_duration_s,
                         max_gap_frames, left_fragment_min_db=None)


def _trim_bridges(curve, support, weak, anchor_s, min_duration_s,
                  max_gap_frames, left_fragment_min_db):
    events = []
    runs = np.flatnonzero(np.diff(np.r_[False, weak, False])).reshape(-1, 2)
    lo, hi = 0, len(curve)
    for start, stop in runs:
        if stop - start < 3 or start < 5 or stop + 5 > len(curve):
            continue
        left_end = start
        if start >= 6 and anchor_s >= curve[stop, 0]:
            # A false bridge can pull the last supported points upward.
            # Move only the slope fit, keeping the actual gap edges fixed.
            left_end = max(
                range(max(6, start - 5), start + 1),
                key=lambda end: np.sum(support[end - 6:end]),
            )
        left = slice(max(0, left_end - 6), left_end)
        right = slice(stop, stop + 6)
        if any(weak[s].any() or np.median(support[s]) < 0.4 for s in (left, right)):
            continue
        t0, f0 = curve[start - 1, :2]
        t1, f1 = curve[stop, :2]
        if t0 < anchor_s < t1:
            continue
        span_ms = (t1 - t0) * 1000
        mid = (t0 + t1) * 500
        ma, fa, noise_a = _project(curve[left], mid)
        mb, fb, noise_b = _project(curve[right], mid)
        bridge = (f1 - f0) / 1000 / span_ms
        # Allow slope changes, local scatter and a 4 kHz localization margin.
        tolerance = 4 + 0.5 * span_ms * abs(ma - mb) + 2 * (noise_a + noise_b)
        if max(ma, mb) >= 0 or abs(bridge) >= 0.5 * min(-ma, -mb):
            continue
        if fb - fa <= tolerance:
            continue
        if anchor_s >= t1:
            lo = int(stop)
        else:
            hi = int(start)
        events.append(dict(gap_s=[float(t0), float(t1)],
                           slopes_khz_ms=[float(ma), float(mb)],
                           offset_khz=float(fb - fa), tolerance_khz=float(tolerance)))
        if anchor_s <= t0:
            break
    if hi - lo < 5 or curve[hi - 1, 0] - curve[lo, 0] < min_duration_s:
        lo, hi, events = 0, len(curve), []

    if left_fragment_min_db is not None:
        # Scan from the anchor outward. Compare the peaks on the original
        # path, excluding the gap itself. Column 2 is sqrt(normalized power).
        for start, stop in runs[::-1]:
            if start == 0 or stop - start <= max_gap_frames or stop <= lo:
                continue
            if stop >= len(curve) or curve[stop, 0] > anchor_s:
                continue
            if hi - stop < 5 or curve[hi - 1, 0] - curve[stop, 0] < min_duration_s:
                continue
            left_peak = max(1e-15, float(curve[:start, 2].max()))
            main_peak = max(1e-15, float(curve[stop:, 2].max()))
            relative_db = 20 * np.log10(left_peak / main_peak)
            if relative_db < left_fragment_min_db:
                lo = int(stop)
                events.append(dict(gap_s=[float(curve[start - 1, 0]), float(curve[stop, 0])],
                                   gap_frames=int(stop - start), relative_db=float(relative_db)))
                break
    return (curve[lo:hi] if events else curve), events
