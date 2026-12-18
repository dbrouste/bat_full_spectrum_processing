import numpy as np
import pytest

from bat_analysis.gap_alignment import left_gap_predictions, trim_misaligned_bridges
from bat_analysis import reassignment_tracking as tracker


def fragments():
    # Two 30 kHz/ms descents separated by seven low-support frames.
    t = np.arange(24) * 0.0001
    f = 130000 - 3000 * np.clip(np.arange(24), 0, 7)
    f -= 3000 * np.maximum(0, np.arange(24) - 15)
    support = np.ones(len(t))
    support[8:15] = 0.1
    return np.column_stack((t, f, support)), support


def test_left_gap_uses_only_five_supported_frames_toward_anchor():
    points, evidence = fragments()
    points[20:, 1] += 9000
    indices, predicted, slope = next(left_gap_predictions(points, evidence, 19))
    np.testing.assert_array_equal(indices, np.arange(7, 15))
    np.testing.assert_allclose(predicted, 109000 + (15 - indices) * 3000)
    assert slope == pytest.approx(-30e6)
    assert not list(left_gap_predictions(points, evidence, 18))
    evidence[17] = .1
    assert not list(left_gap_predictions(points, evidence, 19))


def test_faint_aligned_fragment_needs_a_long_left_gap():
    points, evidence = fragments()
    points[:, 1] = 130000 - 30e6 * points[:, 0]
    points[:8, 2] = .01  # -40 dB in amplitude, despite strong local Evidence
    times = points[:, 0]
    evidence[12:15] = 1.
    points[8:12, 2] = 1.  # exclude the gap from the left peak

    result, cuts = trim_misaligned_bridges(points, evidence, times[19], .0005)
    np.testing.assert_array_equal(result, points[12:])
    assert cuts == [dict(gap_s=[times[7], times[12]], gap_frames=4, relative_db=-40.)]

    for options in (dict(max_gap_frames=4), dict(left_fragment_min_db=None),
                    dict(left_fragment_min_db=-40.)):
        assert not trim_misaligned_bridges(points, evidence, times[19], .0005, **options)[1]
    for anchor, duration in [(3, .0005), (10, .0005), (19, .0015)]:
        assert not trim_misaligned_bridges(points, evidence, times[anchor], duration)[1]
    points[1, 2] = .02  # one stronger observation protects the whole fragment
    assert not trim_misaligned_bridges(points, evidence, times[19], .0005)[1]
    points[1, 2] = .01
    evidence[11] = .26
    assert not trim_misaligned_bridges(points, evidence, times[19], .0005)[1]


def test_tracker_replays_aligned_gap_only_for_faint_left_peak(monkeypatch):
    sr = 384000
    times = .001 + np.arange(32) * 28 / sr
    freqs = np.arange(20000, 110000, 750.)
    evidence = np.zeros((len(freqs), len(times)))
    cols = np.arange(len(times))
    evidence[90 - cols, cols] = 1.
    evidence[:, 7:13] *= .05
    evidence[68, 22] = 2.
    power = evidence.copy()
    power[:, :7] *= 1e-4
    monkeypatch.setattr(tracker, "reassigned_spectrogram", lambda *a, **kw: dict(
        times_s=times, freqs_hz=freqs, stft_power=power,
        reassigned_power=evidence, snr_db=evidence * 32, valid_fraction=1.))
    monkeypatch.setattr(tracker, "build_tuned_evidence", lambda *a: evidence)
    options = dict(time_mid=times[22], duration=.004, seed_freq_hz=freqs[68],
                   complete_ends=False, trim_weak_tail=False, trim_echo_rebound=False)
    audio = np.zeros(sr // 100)
    old = tracker.track_reassigned_ridge(audio, sr, left_fragment_min_db=None, **options)
    diag = {}
    new = tracker.track_reassigned_ridge(audio, sr, diagnostics=diag, **options)
    assert old[0, 0] == times[0]
    assert diag["gap_alignment"][0]["gap_frames"] == 6
    np.testing.assert_array_equal(new, old[13:])


def test_left_gap_search_preserves_right_steps(monkeypatch):
    sr = 384000
    times = .001 + np.arange(36) * 28 / sr
    freqs = np.arange(20000, 110000, 750.)
    evidence = np.zeros((len(freqs), len(times)))
    evidence[90, :12] = 1.
    for col in range(20, len(times)):
        evidence[90 - 2 * (col - 20), col] = 1.
    evidence[74, 28] = 2.
    monkeypatch.setattr(tracker, "reassigned_spectrogram", lambda *a, **kw: dict(
        times_s=times, freqs_hz=freqs, stft_power=evidence,
        reassigned_power=evidence, snr_db=evidence * 32, valid_fraction=1.))
    monkeypatch.setattr(tracker, "build_tuned_evidence", lambda *a: evidence)
    opts = dict(time_mid=times[28], duration=.005, seed_freq_hz=freqs[74],
                complete_ends=False, trim_weak_tail=False, trim_echo_rebound=False)
    audio = np.zeros(sr // 100)
    opts["cone_khz_per_ms"] = None
    old = tracker.track_reassigned_ridge(audio, sr, **opts)
    new = tracker.track_reassigned_ridge(audio, sr, left_gap_radius_khz=3, **opts)
    assert old[0, 0] == times[0]
    assert new[0, 0] == times[20]
    np.testing.assert_array_equal(new[new[:, 0] >= times[28]], old[28:])


@pytest.mark.parametrize("anchor,keep", [(3, slice(None, 8)), (19, slice(15, None))])
def test_parallel_displaced_fragments_keep_only_anchor_side(anchor, keep):
    points, evidence = fragments()
    result, cuts = trim_misaligned_bridges(points, evidence, points[anchor, 0], .0005)
    np.testing.assert_array_equal(result, points[keep])
    assert len(cuts) == 1
    assert cuts[0]["offset_khz"] == pytest.approx(24.)
    assert cuts[0]["offset_khz"] > cuts[0]["tolerance_khz"]


def test_isolated_support_inside_left_gap_retries_alignment_without_changing_evidence():
    points, evidence = fragments()
    evidence[13] = .272
    original = evidence.copy()
    result, cuts = trim_misaligned_bridges(points, evidence, points[19, 0], .0005)
    np.testing.assert_array_equal(result, points[15:])
    np.testing.assert_array_equal(evidence, original)
    assert len(cuts) == 1
    assert cuts[0]["gap_s"] == pytest.approx(points[[7, 15], 0])
    assert cuts[0]["offset_khz"] == pytest.approx(24.)


@pytest.mark.parametrize("anchor,spikes", [(3, [13]), (14, [13]), (19, [12, 13])])
def test_retry_needs_one_isolated_frame_after_three_weak_frames_left_of_anchor(anchor, spikes):
    points, evidence = fragments()
    evidence[spikes] = .272
    result, cuts = trim_misaligned_bridges(points, evidence, points[anchor, 0], .0005)
    assert not cuts
    np.testing.assert_array_equal(result, points)


def test_existing_geometric_cut_keeps_its_original_edges():
    points, evidence = fragments()
    evidence[10] = .272  # only two weak frames precede this point
    result, cuts = trim_misaligned_bridges(points, evidence, points[19, 0], .0005)
    np.testing.assert_array_equal(result, points[15:])
    assert len(cuts) == 1
    assert cuts[0]["gap_s"] == pytest.approx(points[[10, 15], 0])


def test_isolated_support_retry_does_not_create_a_faint_fragment_cut():
    points, evidence = fragments()
    points[:, 1] = 130000 - 30e6 * points[:, 0]
    points[:8, 2] = .001
    evidence[11] = .272  # two three-frame gaps, neither qualifies for a level cut
    result, cuts = trim_misaligned_bridges(points, evidence, points[19, 0], .0005)
    assert not cuts
    np.testing.assert_array_equal(result, points)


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
