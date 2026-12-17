import numpy as np
import pytest

from bat_analysis import reassignment_tracking as tracker


def test_power_choice_preserves_ties_and_uses_total_not_mean():
    original = [(i, 0) for i in range(8)]
    short = [(i, 4) for i in range(4, 8)]
    power = np.ones((6, 8))
    power[4] = 2
    diag = {}
    choose = tracker._choose_left_power
    assert choose(original, [short], power, 750, .01, 0, diag) is original
    power[4] = 1.9
    assert choose(original, [short], power, 750, .01, 0, diag) is original
    power[4] = 3
    assert choose(original, [short], power, 750, .01, 0, diag) is short
    event = diag["left_power"][-1]
    assert event["before"] == pytest.approx(.08)
    assert event["after"] == pytest.approx(.12)
    assert event["changed"] and event["forks"] == 1


def test_adjacent_bins_are_clipped_at_both_band_edges():
    low = [(i, 0) for i in range(8)]
    high = [(i, 5) for i in range(4, 8)]
    power = np.zeros((6, 8))
    power[0], power[5], power[4] = 2, 3, 2
    assert tracker._choose_left_power(low, [high], power, 750, 1, 0, None) is low
    assert tracker._choose_left_power(low, [high], power, 750, 1, 1, None) is high


def test_reject_truncation_and_insufficient_separation():
    original = [(i, 0) for i in range(9)]
    power = np.ones((6, 9))
    power[1:] = 100
    alternatives = [original[-4:], [(7, 5), (8, 5)], [(6, 5), (7, 5), (8, 3)]]
    diag = {}
    assert tracker._choose_left_power(original, alternatives, power, 750, 1, 0, diag) is original
    assert diag["left_power"][0]["forks"] == 0


def test_default_recovers_steep_left_fork_and_can_be_disabled(monkeypatch):
    sr = 384000
    times = .001 + np.arange(28) * 28 / sr
    freqs = np.arange(20000, 110000, 750.)
    evidence = np.zeros((len(freqs), len(times)))
    power = np.zeros_like(evidence)
    evidence[30, :], power[30, :] = .8, 1.
    for col in range(8, 16):
        row = 30 + (16 - col) * 2
        evidence[row, col], power[row, col] = 1., 5.
    evidence[30, 21] = 2.
    monkeypatch.setattr(tracker, "reassigned_spectrogram", lambda *a, **kw: dict(
        times_s=times, freqs_hz=freqs, stft_power=power,
        reassigned_power=power, snr_db=evidence * 32, valid_fraction=1.))
    monkeypatch.setattr(tracker, "build_tuned_evidence", lambda *args: evidence)
    audio = np.zeros(sr // 100)
    diag = {}
    opts = dict(time_mid=times[21], duration=.004, seed_freq_hz=freqs[30],
                subbin_refine=False, complete_ends=False, trim_weak_tail=False,
                trim_echo_rebound=False, diagnostics=diag)
    new = tracker.track_reassigned_ridge(audio, sr, **opts)
    assert diag["left_power"][0]["changed"]
    assert new[0, 1] > freqs[40]
    old = tracker.track_reassigned_ridge(audio, sr, left_power_radius=None, **opts)
    assert "left_power" not in diag
    assert old[0, 0] == times[0] and old[0, 1] == freqs[30]
    np.testing.assert_array_equal(new[new[:, 0] >= times[21]], old[21:])


@pytest.mark.parametrize("value", [-1, 2, True, 0.5])
def test_invalid_power_radius(value):
    with pytest.raises(ValueError, match="left_power_radius"):
        tracker.track_reassigned_ridge(np.zeros(4096), 384000, time_mid=.005,
                                       duration=.002, left_power_radius=value)
