"""Regression tests for conservative SNR-gated right-edge stopping."""
import numpy as np
import pytest

from bat_analysis.ridge_confidence import (
    trim_weak_right_tail, trim_rebound_echo_tail,
)


def sample_track(weak_tail=0, *, all_strong=False):
    times = np.linspace(.005, .009, 61)
    freqs = np.linspace(25000, 140000, 231)
    columns = np.arange(4, 57)
    track_times = times[columns]
    track_freqs = np.linspace(117000., 55000., len(columns))
    curve = np.column_stack([
        track_times, track_freqs, np.ones(len(columns))
    ])
    power = np.full((len(freqs), len(times)), 1e-12)
    snr = np.zeros_like(power)
    for k, (ci, fi) in enumerate(zip(columns, track_freqs)):
        ri = int(np.argmin(abs(freqs - fi)))
        good = (k < len(columns) - weak_tail or all_strong)
        power[ri, ci] = 1.0 if good else 1e-5
        snr[ri, ci] = 24.0 if good else 3.0
    return curve, times, freqs, power, snr


def weaken_points(curve, times, freqs, power, snr, start, stop):
    """Make the selected curve indices unsupported without changing neighbors."""
    for k in range(start, stop):
        ci = int(np.argmin(abs(times - curve[k, 0])))
        ri = int(np.argmin(abs(freqs - curve[k, 1])))
        power[ri, ci] = 1e-5
        snr[ri, ci] = 3.0


def test_trims_only_sustained_weak_right_suffix():
    curve, t, f, power, snr = sample_track(weak_tail=12)
    unchanged = curve.copy()
    result, d = trim_weak_right_tail(
        curve, times_s=t, freqs_hz=f,
        stft_power=power, snr_db=snr, return_diagnostics=True)
    assert d["trimmed_right_points"] >= 11
    assert d["trailing_weak_points"] >= 12
    assert d["trim_reason"] == "weak_right_suffix"
    assert np.array_equal(result, unchanged[:len(result)])
    assert result[-1, 0] < curve[-1, 0]


def test_preserves_true_low_amplitude_tail_with_snr_support():
    curve, t, f, power, snr = sample_track(all_strong=True)
    # A true chirp often fades: do not trim a coherent 12 dB tail.
    for ci, fi in zip(range(45, 57), curve[-12:, 1]):
        ri = int(np.argmin(abs(f - fi)))
        power[ri, ci] = .07
        snr[ri, ci] = 15.
    result, d = trim_weak_right_tail(
        curve, times_s=t, freqs_hz=f,
        stft_power=power, snr_db=snr, return_diagnostics=True)
    np.testing.assert_array_equal(result, curve)
    assert d["trimmed_right_points"] == 0


def test_short_track_and_inner_weak_patch_unchanged():
    curve, t, f, power, snr = sample_track(all_strong=True)
    snr[:, 20:25] = 0
    original = curve.copy()
    assert np.array_equal(
        trim_weak_right_tail(
            curve, times_s=t, freqs_hz=f,
            stft_power=power, snr_db=snr), original
    )
    np.testing.assert_array_equal(
        trim_weak_right_tail(
            curve[:8], times_s=t, freqs_hz=f,
            stft_power=power, snr_db=snr), curve[:8]
    )


def test_stops_at_late_power_gap_even_if_strong_ridge_resumes():
    curve, t, f, power, snr = sample_track(all_strong=True)
    weaken_points(curve, t, f, power, snr, 35, 41)
    result, d = trim_weak_right_tail(
        curve, times_s=t, freqs_hz=f,
        stft_power=power, snr_db=snr, return_diagnostics=True)
    np.testing.assert_array_equal(result, curve[:35])
    assert d["trailing_weak_points"] == 0
    assert d["trimmed_right_points"] == len(curve) - 35
    assert d["late_gap_start_index"] == 35
    assert d["late_gap_length"] == 6
    assert d["trim_reason"] == "late_power_gap"


def test_preserves_short_late_gap_with_strong_recovery():
    curve, t, f, power, snr = sample_track(all_strong=True)
    weaken_points(curve, t, f, power, snr, 39, 42)  # Fewer than four frames
    result, d = trim_weak_right_tail(
        curve, times_s=t, freqs_hz=f,
        stft_power=power, snr_db=snr, return_diagnostics=True)
    np.testing.assert_array_equal(result, curve)
    assert d["trim_reason"] is None


def test_preserves_early_internal_power_gap():
    curve, t, f, power, snr = sample_track(all_strong=True)
    weaken_points(curve, t, f, power, snr, 17, 23)
    result, d = trim_weak_right_tail(
        curve, times_s=t, freqs_hz=f,
        stft_power=power, snr_db=snr, return_diagnostics=True)
    np.testing.assert_array_equal(result, curve)
    assert d["trim_reason"] is None


def test_invalid_matrices_and_thresholds():
    curve, t, f, power, snr = sample_track()
    with pytest.raises(ValueError, match="inconsistent shapes"):
        trim_weak_right_tail(
            curve, times_s=t, freqs_hz=f,
            stft_power=power[:-1], snr_db=snr)
    with pytest.raises(ValueError, match="thresholds"):
        trim_weak_right_tail(
            curve, times_s=t, freqs_hz=f,
            stft_power=power, snr_db=snr, min_snr_db=-1)
    with pytest.raises(ValueError, match="thresholds"):
        trim_weak_right_tail(
            curve, times_s=t, freqs_hz=f,
            stft_power=power, snr_db=snr, late_gap_min_fraction=0)


def test_trims_sustained_echo_rebound_after_steep_fm_descent():
    t = 3.681 + np.arange(49) * .0000625
    frequency = np.r_[np.linspace(108000, 50500, 34),
                      [56500, 54800, 57000, 55800, 56800],
                      np.linspace(57000, 53000, 10)]
    curve = np.column_stack([t, frequency, np.ones(len(t))])
    original = curve.copy()
    result, diagnostics = trim_rebound_echo_tail(
        curve, return_diagnostics=True,
    )
    np.testing.assert_array_equal(result, original[:34])
    np.testing.assert_array_equal(curve, original)
    assert diagnostics["trimmed_right_points"] == 15
    assert diagnostics["trim_reason"] == "echo_rebound"
    assert diagnostics["rebound_khz"] == pytest.approx(6.0)


@pytest.mark.parametrize("change", ["small", "isolated", "early", "no_drop"])
def test_preserves_normal_jitter_and_unestablished_rebounds(change):
    t = .005 + np.arange(50) * .0000625
    frequency = np.linspace(100000, 50000, 50)
    if change == "small":
        frequency[36:] += 3000
    elif change == "isolated":
        frequency[36] += 7000
    elif change == "early":
        frequency[8:13] += 7000
    else:
        frequency = np.linspace(70000, 60000, 50)
        frequency[36:] += 7000
    curve = np.column_stack([t, frequency, np.ones(len(t))])
    result, diagnostics = trim_rebound_echo_tail(
        curve, return_diagnostics=True,
    )
    np.testing.assert_array_equal(result, curve)
    assert diagnostics["trimmed_right_points"] == 0
    assert diagnostics["trim_reason"] is None


def test_optional_anchor_prevents_late_gap_from_deleting_seed():
    curve,t,f,power,snr=sample_track(all_strong=True)
    weaken_points(curve,t,f,power,snr,35,41)
    legacy=trim_weak_right_tail(curve,times_s=t,freqs_hz=f,stft_power=power,snr_db=snr)
    assert legacy[-1,0]<curve[44,0]
    guarded,d=trim_weak_right_tail(curve,times_s=t,freqs_hz=f,
        stft_power=power,snr_db=snr,anchor_time_s=curve[44,0],return_diagnostics=True)
    np.testing.assert_array_equal(guarded,curve)
    assert d['anchor_index']==44 and d['anchor_preserved']


def test_optional_anchor_keeps_guard_active_after_seed():
    curve,t,f,power,snr=sample_track(all_strong=True)
    weaken_points(curve,t,f,power,snr,35,41)
    result,d=trim_weak_right_tail(curve,times_s=t,freqs_hz=f,
        stft_power=power,snr_db=snr,anchor_time_s=curve[20,0],return_diagnostics=True)
    np.testing.assert_array_equal(result,curve[:35])
    assert d['trim_reason']=='late_power_gap'
    assert result[-1,0]>=curve[20,0]


def test_anchor_preserves_observed_seed_in_weak_suffix_without_changing_points():
    curve,t,f,power,snr=sample_track(weak_tail=20)
    before=curve.copy()
    result,d=trim_weak_right_tail(curve,times_s=t,freqs_hz=f,
        stft_power=power,snr_db=snr,anchor_time_s=curve[47,0],return_diagnostics=True)
    np.testing.assert_array_equal(result,before[:48])
    np.testing.assert_array_equal(curve,before)
    assert d['trim_reason']=='weak_right_suffix'


@pytest.mark.parametrize('anchor',[float('nan'),0.,1.])
def test_anchor_must_be_finite_and_inside_observed_track(anchor):
    curve,t,f,power,snr=sample_track(all_strong=True)
    with pytest.raises(ValueError,match='anchor'):
        trim_weak_right_tail(curve,times_s=t,freqs_hz=f,stft_power=power,snr_db=snr,anchor_time_s=anchor)


def test_anchor_mode_cannot_accidentally_enable_for_baseline():
    from bat_analysis.reassignment_tracking import track_reassigned_ridge
    with pytest.raises(ValueError,match='requires experimental'):
        track_reassigned_ridge(np.zeros(2048),384000,time_mid=.002,duration=.002,
                               experimental_anchor_preserving_confidence=True)
