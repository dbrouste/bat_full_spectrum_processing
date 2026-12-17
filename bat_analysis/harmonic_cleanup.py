"""H2 endpoint cleanup for dense, automatic tracks of one WAV.

Each row contains absolute time (ms), frequency (kHz), tuned evidence, SNR (dB).
Use after tracking and before simplification. No annotation is written.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CleanupConfig:
    tolerance_khz: float = 3.0  # in fundamental units
    slope_khz_ms: float = 8.0
    lock_ms: float = .35
    persistence_ms: float = .12
    max_step_ms: float = .12
    overrun_ms: float = .20
    evidence_min: float = .25
    snr_min_db: float = 10.
    max_overrun_ms: float = .40

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("Expected finite positive diagnostic thresholds")


def _track(points):
    a = np.asarray(points, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 4 or len(a) < 3
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[:, 1] <= 0) or np.any(a[:, 2] < 0)):
        raise ValueError("Expected ordered dense [ms, kHz, evidence, SNR dB] rows")
    return a.T


def _supported(evidence, snr, cfg):
    return (evidence >= cfg.evidence_min) & (snr >= cfg.snr_min_db)


def _deadline(parent_end, cfg):
    # Allow one ULP when converting absolute timestamps to milliseconds.
    return np.nextafter(parent_end + cfg.max_overrun_ms, np.inf)


def _delayed_lock(t, delta, coherent, parent_end, cfg):
    """Recover a contaminated H2 onset only for tails beyond the hard limit."""
    if t[-1] <= _deadline(parent_end, cfg):
        return None
    valid = np.flatnonzero(coherent)
    if not len(valid) or parent_end > t[valid[-1]] + cfg.overrun_ms:
        return None
    # Require one uninterrupted run up to the end of H1. A crossing or two
    # fragments separated by unsupported samples must not establish a link.
    gaps = (np.diff(valid) != 1) | (np.diff(t[valid]) > cfg.max_step_ms)
    if gaps.any():
        valid = valid[np.flatnonzero(gaps)[-1]+1:]
    duration = 2 * cfg.lock_ms
    first, last = valid[0], valid[-1]
    if (len(valid) < 4 or t[first] > t[0] + duration
            or t[last] < t[first] + duration):
        return None
    slope = np.polyfit(t[valid] - t[last], delta[valid], 1)[0]
    if abs(slope) > cfg.slope_khz_ms:
        return None
    lock = int(np.searchsorted(t, t[first] + duration))
    return lock, delta, coherent, float(slope), "delayed"


def _match(child, parent, cfg):
    t, f, ev, snr = child
    x, y, e, s = parent
    # H2 may enter the observable band well after H1 starts. Only compare
    # observations in their common interval, never extrapolate the parent.
    delta = f/2 - np.interp(t, x, y, left=np.nan, right=np.nan)
    shared = np.flatnonzero(np.isfinite(delta))
    if len(shared) < 4 or t[shared[0]] - t[0] > cfg.overrun_ms:
        return None
    right = np.clip(np.searchsorted(x, t), 1, len(x)-1)
    observed = (x[right] - x[right-1] <= cfg.max_step_ms) | (t == x[right])
    delta[~observed] = np.nan
    supported = (_supported(ev, snr, cfg)
                 & _supported(np.interp(t, x, e), np.interp(t, x, s), cfg))
    coherent = supported & (abs(delta) <= cfg.tolerance_khz)
    # Require a sustained initial match, not an isolated 2:1 crossing.
    for j in shared[3:]:
        if t[j] - t[shared[0]] < cfg.lock_ms:
            continue
        window = slice(shared[0], j+1)
        if (np.max(np.diff(t[window])) > cfg.max_step_ms
                or np.mean(coherent[window]) < .8):
            break
        # Don't let a single off-band entry point dictate the slope.
        valid = np.flatnonzero(coherent[:j+1])
        slope = np.polyfit(t[valid] - t[j], delta[valid], 1)[0]
        if abs(slope) > cfg.slope_khz_ms:
            break
        return j, delta, coherent, float(slope), "initial"
    return _delayed_lock(t, delta, coherent, x[-1], cfg)


def diagnose_h2(h2, parents, config=CleanupConfig()):
    """Compare one putative H2 with all plausible H1s, keyed by identifier.

    The proposed index is inclusive. Only a unique parent permits a cut.
    An earlier acoustic break takes precedence over the hard time limit.
    """
    t, f, ev, snr = child = _track(h2)
    matches = {}
    for key, points in parents.items():
        parent = _track(points)
        match = _match(child, parent, config)
        if match is not None:
            matches[key] = (parent, match)

    result = dict(config=asdict(config), candidates=list(matches),
                  original_end_ms=float(t[-1]), proposed_end_ms=float(t[-1]),
                  proposed_index=len(t)-1, removed_ms=0., action="keep")
    if len(matches) != 1:
        return dict(result, reason="ambiguous" if matches else "unmatched")

    key, (parent, (lock, delta, coherent, slope, method)) = next(iter(matches.items()))
    end = float(parent[0, -1])
    overrun = float(t[-1] - end)
    limit = _deadline(end, config)
    last_allowed = int(np.searchsorted(t, limit, side="right")) - 1
    weak = ~_supported(ev, snr, config)
    divergent = abs(delta) > config.tolerance_khz
    result.update(parent_id=key, parent_end_ms=end, overrun_ms=overrun, match_method=method,
                  lock_ms=float(t[lock]), initial_slope_gap_khz_ms=abs(slope),
                  time_ms=t.tolist(), weak=weak.tolist(),
                  error_khz=[float(abs(d)) if np.isfinite(d) else None for d in delta])

    # A later loud ridge need not belong to this emission. Look for a
    # persistent break after lock, with no subsequent harmonic recovery.
    bad = divergent | weak
    start = None
    for j in range(lock+1, len(t)):
        if not bad[j] or t[j] - t[j-1] > config.max_step_ms:
            start = None
            continue
        if start is None:
            start = j
        if t[j] - t[start] < config.persistence_ms:
            continue
        if coherent[j+1:].any():
            continue
        # Weakness alone is insufficient without an excessive overrun
        # and a loss of support close to the end of the shared track.
        drift = divergent[start:j+1].all()
        if not drift and not (overrun > config.overrun_ms
                              and t[start] <= end + config.overrun_ms):
            continue
        k = start-1
        if k > last_allowed or t[k] - t[0] < config.lock_ms:
            break
        return dict(result, action="propose_trim",
                    reason="frequency_divergence" if drift else "weak_gap_and_overrun",
                    proposed_index=k, proposed_end_ms=float(t[k]),
                    proposed_frequency_khz=float(f[k]), removed_ms=float(t[-1]-t[k]),
                    break_start_ms=float(t[start]), confirmed_ms=float(t[j]))
    if last_allowed < len(t)-1:
        return dict(result, action="propose_trim", reason="max_overrun",
                    proposed_index=last_allowed, proposed_end_ms=float(t[last_allowed]),
                    proposed_frequency_khz=float(f[last_allowed]),
                    removed_ms=float(t[-1]-t[last_allowed]))
    if overrun > config.overrun_ms:
        return dict(result, action="review", reason="unconfirmed_overrun")
    return dict(result, reason="no_confirmed_break")


def clean_h2_tracks(tracks, *, config=CleanupConfig(), diagnostics=None):
    """Return automatic tracks with confirmed H2 tails removed, keyed by ID.

    Supply only newly tracked candidates, never manual or edited annotations.
    All comparisons use the original dense samples. The input is not mutated.
    Optionally collect the decision for each shortened track in diagnostics.
    """
    original = {key: _track(points).T for key, points in tracks.items()}
    cleaned = original.copy()
    # Sweep the time axis. Consider both directions, including parents that
    # start a little later than the putative H2. Never compare separate calls.
    neighbours = {key: {} for key in original}
    active = {}
    for key in sorted(original, key=lambda k: original[k][0, 0]):
        track = original[key]
        start = track[0, 0]
        active = {k: p for k, p in active.items() if p[-1, 0] >= start}
        for other, parent in active.items():
            neighbours[key][other] = parent
            neighbours[other][key] = track
        active[key] = track
    for key, parents in neighbours.items():
        if not parents:
            continue
        report = diagnose_h2(original[key], parents, config)
        if report["action"] == "propose_trim":
            cleaned[key] = original[key][:report["proposed_index"]+1].copy()
            if diagnostics is not None:
                diagnostics[key] = report
    return cleaned
