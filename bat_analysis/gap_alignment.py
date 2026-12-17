"""Reject unsupported flat bridges between offset descending FM fragments."""
import numpy as np


def _project(points, midpoint_ms):
    """Theil–Sen line in ms and kHz, centered at the gap midpoint."""
    t = points[:, 0] * 1000 - midpoint_ms
    f = points[:, 1] / 1000
    i, j = np.triu_indices(len(t), 1)
    slope = np.median((f[j] - f[i]) / (t[j] - t[i]))
    offsets = f - slope * t
    prediction = np.median(offsets)
    return slope, prediction, np.median(np.abs(offsets - prediction))


def trim_misaligned_bridges(curve, support, anchor_s, min_duration_s):
    """Keep the anchor component. Input columns are seconds, Hz, amplitude.

    The Evidence cutoff is the default DP break-even reward (0.65 / 2.5).
    A weak run alone is insufficient. Both flanks must descend coherently
    and project to incompatible positions across an abnormally flat gap.
    """
    events = []
    if len(curve) < 13 or not curve[0, 0] <= anchor_s <= curve[-1, 0]:
        return curve, events
    weak = np.asarray(support) < 0.26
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
    if not events or hi - lo < 5 or curve[hi - 1, 0] - curve[lo, 0] < min_duration_s:
        return curve, []
    return curve[lo:hi], events
