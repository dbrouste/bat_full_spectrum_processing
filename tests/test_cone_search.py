import numpy as np
import pytest

from bat_analysis import reassignment_tracking as tracker
from bat_analysis.gap_alignment import gap_cones, project_cone
from bat_analysis.ridge_completion import extend_ridge_along_normal


@pytest.mark.parametrize("direction", [-1, 1])
def test_cone_follows_five_reliable_samples_through_first_reconnection(direction):
    t = np.arange(21) * .0001
    curve = np.column_stack((t, 90000 - 20e6 * t, np.ones_like(t)))
    evidence = np.ones_like(t)
    gap = 10 + direction * np.arange(1, 5)
    evidence[gap[:3]] = .1
    curve[gap, 1] = 70000
    pivot = 10 - direction * 4
    idx, center, radius = next(gap_cones(curve, evidence, pivot, direction, 10))
    np.testing.assert_array_equal(idx, gap)
    np.testing.assert_allclose(center, 90000 - 20e6 * t[gap])
    np.testing.assert_allclose(radius, [1000, 2000, 3000, 4000])
    evidence[pivot] = .25
    assert not list(gap_cones(curve, evidence, pivot, direction, 10))


def test_apex_is_last_observation_and_only_last_five_determine_slope():
    t = np.arange(6) * .0001
    history = np.column_stack((t, 100000 - 30e6 * t))
    history[0, 1] = 20000
    history[-1, 1] += 300
    center, radius = project_cone(history, t[-1], 10)
    assert center == history[-1, 1] and radius == 0
    np.testing.assert_allclose(project_cone(history, .0006, 10),
                               project_cone(history[1:], .0006, 10))


@pytest.mark.parametrize("direction", [-1, 1])
def test_cone_rejects_flat_bridge_on_either_side(monkeypatch, direction):
    sr = 384000
    times = .001 + np.arange(37) * 28 / sr
    freqs = np.arange(20000, 130000, 750.)
    evidence = np.zeros((len(freqs), len(times)))
    for col in range(37):
        offset = direction * (col - 18)
        row = 80 - 2 * (col - 18) if offset <= 0 else 80
        evidence[row, col] = .05 if 0 < offset <= 6 else 1.
    anchor = 18 - direction * 9
    seed = 80 - 2 * (anchor - 18)
    evidence[seed, anchor] = 2.
    monkeypatch.setattr(tracker, "reassigned_spectrogram", lambda *a, **kw: dict(
        times_s=times, freqs_hz=freqs, stft_power=evidence,
        reassigned_power=evidence, snr_db=evidence * 32, valid_fraction=1.))
    monkeypatch.setattr(tracker, "build_tuned_evidence", lambda *a: evidence)
    args = dict(time_mid=times[anchor], duration=.006, seed_freq_hz=freqs[seed],
                complete_ends=False, trim_weak_tail=False, trim_echo_rebound=False,
                right_lookahead_frames=None)
    audio = np.zeros(sr // 100)
    old = tracker.track_reassigned_ridge(audio, sr, cone_khz_per_ms=None, **args)
    new = tracker.track_reassigned_ridge(audio, sr, cone_khz_per_ms=10, **args)
    default = tracker.track_reassigned_ridge(audio, sr, **args)
    explicit = tracker.track_reassigned_ridge(audio, sr, cone_khz_per_ms=20, **args)
    np.testing.assert_array_equal(default, explicit)
    assert len(old) == 37
    assert new[0 if direction < 0 else -1, 0] == times[18]


def test_normal_extensions_recenter_after_each_supported_step():
    times = np.linspace(0, .004, 161)
    freqs = np.linspace(50000, 140000, 181)
    ridge = 125000 - 15e6 * times
    evidence = np.exp(-.5 * ((freqs[:, None] - ridge) / 750)**2)
    curve = np.column_stack((times, ridge, np.ones(len(times))))[60:68]
    completed, info = extend_ridge_along_normal(
        curve, times_s=times, freqs_hz=freqs, evidence=evidence,
        snr_db=20*evidence, stft_power=evidence, min_snr_db=10, max_weak_frames=2,
        cone_khz_per_ms=10, support_at=lambda points: np.ones(len(points)))
    assert info["left_points"] >= 5 and info["right_points"] >= 5
    assert np.all(np.diff(completed[:, 0]) > 0)
