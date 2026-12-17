import numpy as np
import pytest

from bat_analysis.gap_alignment import trim_misaligned_bridges
from bat_analysis import reassignment_tracking as tracker


def fragments():
    # Two 30 kHz/ms descents separated by seven low-support frames.
    t = np.arange(24) * 0.0001
    f = 130000 - 3000 * np.clip(np.arange(24), 0, 7)
    f -= 3000 * np.maximum(0, np.arange(24) - 15)
    support = np.ones(len(t))
    support[8:15] = 0.1
    return np.column_stack((t, f, support)), support


@pytest.mark.parametrize("anchor,keep", [(3, slice(None, 8)), (19, slice(15, None))])
def test_parallel_displaced_fragments_keep_only_anchor_side(anchor, keep):
    points, evidence = fragments()
    result, cuts = trim_misaligned_bridges(points, evidence, points[anchor, 0], .0005)
    np.testing.assert_array_equal(result, points[keep])
    assert len(cuts) == 1
    assert cuts[0]["offset_khz"] == pytest.approx(24.)
    assert cuts[0]["offset_khz"] > cuts[0]["tolerance_khz"]


@pytest.mark.parametrize("case", [
    "aligned", "curved", "supported", "weak_flank", "short_gap",
    "anchor_inside", "short_result", "flat", "rising",
])
def test_conservative_guards(case):
    points, evidence = fragments()
    anchor, duration = 19, .0005
    if case == "aligned":
        points[:, 1] = 130000 - 30e6 * points[:, 0]
    elif case == "curved":
        points[:, 1] = 130000 - 40e6 * points[:, 0] + 6e9 * points[:, 0]**2
    elif case == "supported":
        evidence[:] = .8
    elif case == "weak_flank":
        evidence[:8] = .3
    elif case == "short_gap":
        evidence[10:15] = 1
    elif case == "anchor_inside":
        anchor = 11
    elif case == "short_result":
        duration = .001
    elif case == "flat":
        points[:, 1] = 45000
    elif case == "rising":
        points[:, 1] *= -1
        points[:, 1] += 150000
    result, cuts = trim_misaligned_bridges(points, evidence, points[anchor, 0], duration)
    assert not cuts
    np.testing.assert_array_equal(result, points)


def test_left_fit_avoids_rebound_without_moving_gap_edges():
    # A steep descent turns up four frames before support falls below 0.26.
    t = np.arange(30) * .0001
    f = np.full(len(t), 124000.)
    f[:7] = 130000 - 2000 * np.arange(7)
    f[7:11] = 118000 + 1500 * np.arange(1, 5)
    f[20:] -= 2000 * np.arange(10)
    evidence = np.ones(len(t))
    evidence[0] = .6
    evidence[7:11] = .45
    evidence[11:20] = .1
    points = np.column_stack((t, f, evidence))

    result, cuts = trim_misaligned_bridges(points, evidence, t[25], .0005)
    np.testing.assert_array_equal(result, points[20:])
    assert len(cuts) == 1
    assert cuts[0]["gap_s"] == pytest.approx([t[10], t[20]])
    assert cuts[0]["slopes_khz_ms"] == pytest.approx([-20., -20.])

    # The same gap to the right of the anchor still uses adjacent frames.
    result, cuts = trim_misaligned_bridges(points, evidence, t[3], .0005)
    assert not cuts
    np.testing.assert_array_equal(result, points)

    # If the rebound has stronger support, keep the rising flank.
    evidence[7:11] = 1.5
    result, cuts = trim_misaligned_bridges(points, evidence, t[25], .0005)
    assert not cuts
    np.testing.assert_array_equal(result, points)


def test_tracker_replays_left_side_without_crossing_gap(monkeypatch):
    sr = 384000
    times = .001 + np.arange(30) * 28 / sr
    freqs = np.arange(20000, 110000, 750.)
    evidence = np.zeros((len(freqs), len(times)))
    for col in range(len(times)):
        row = 95 - 2 * min(col, 8) - 2 * max(col - 16, 0)
        evidence[row, col] = .1 if 8 < col < 16 else 1.
    evidence[67, 22] = 2.
    monkeypatch.setattr(tracker, "reassigned_spectrogram", lambda *a, **kw: dict(
        times_s=times, freqs_hz=freqs, stft_power=evidence,
        reassigned_power=evidence, snr_db=evidence * 32, valid_fraction=1.))
    monkeypatch.setattr(tracker, "build_tuned_evidence", lambda *a: evidence)
    options = dict(time_mid=times[22], duration=.004, seed_freq_hz=freqs[67],
                   n_fft=512, hop=28, trim_weak_tail=False, trim_echo_rebound=False)
    audio = np.zeros(sr // 100)
    baseline = tracker.track_reassigned_ridge(audio, sr, check_gap_alignment=False, **options)
    diag = {}
    result = tracker.track_reassigned_ridge(audio, sr, diagnostics=diag, **options)
    assert baseline[0, 0] == times[0]
    assert result[0, 0] == times[16]
    np.testing.assert_array_equal(result[result[:, 0] >= times[22]], baseline[22:])
    assert len(diag["gap_alignment"]) == 1
    assert len(diag["ridge_evidence"]) == len(result)
