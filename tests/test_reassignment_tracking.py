"""Non-regression and experimental trajectory tracking tests."""
import numpy as np
import pytest
from bat_analysis.reassignment_tracking import track_reassigned_ridge
from bat_analysis.modelling import process_full_spectrum


def test_modelling_defaults_to_reassignment_flattop(monkeypatch):
    called = []

    def fake_tracker(*args, **kwargs):
        called.append(kwargs["time_mid"])
        return np.array([[0.010, 45000.0, 0.5], [0.011, 43000.0, 0.4]])

    monkeypatch.setattr(
        "bat_analysis.reassignment_tracking.track_reassigned_ridge",
        fake_tracker,
    )
    result = process_full_spectrum(
        np.zeros(8000), 384000, time_mid=0.010, duration=0.004,
        seed_freq_hz=45000.0,
    )
    assert called == [0.010]
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result[:, 0], [0.0075, 0.0085])


def test_reassignment_tracks_downward_sweep():
    sr = 384000
    t = np.arange(int(0.020 * sr)) / sr
    # 100 -> 70 kHz from 4 to 16 ms, surrounded by silence.
    k = (t >= .004) & (t <= .016)
    phase = 2 * np.pi * (100000 * t - .5 * (30000/.012) * (t-.004)**2)
    x = np.zeros(t.size)
    x[k] = .8 * np.sin(phase[k])
    diagnostics = {}
    r = track_reassigned_ridge(x, sr, time_mid=.010, duration=.012,
                               seed_freq_hz=85000, n_fft=512, hop=64,
                               diagnostics=diagnostics)
    assert r is not None and len(r) >= 3
    assert r.shape[1] == 3
    assert np.all(np.diff(r[:,0]) > 0)
    assert 20000 <= r[:,1].min() and r[:,1].max() <= 150000
    assert np.all((r[:,2] >= 0) & (r[:,2] <= 1 + 1e-10))
    evidence = np.asarray(diagnostics["ridge_evidence"])
    assert evidence.shape == r[:, 0].shape
    assert np.isfinite(evidence).all() and np.max(evidence) > 0


def test_modelling_explicit_reassignment_mode():
    sr = 384000
    t = np.arange(int(.02 * sr)) / sr
    x = np.sin(2*np.pi*(85000*t - 2e6*t*t))
    diag = {}
    result = process_full_spectrum(
        x, sr, time_mid=.01, duration=.008,
        seed_freq_hz=45000, tracking_method="reassignment_flattop",
        reassignment_n_fft=512, reassignment_hop=64, diagnostics=diag,
    )
    assert result is None or result.shape[1] == 3
    assert "model_success" in diag


def test_unknown_tracking_method_rejected():
    with pytest.raises(ValueError, match="tracking_method"):
        process_full_spectrum(np.zeros(1024), 384000,
                              time_mid=.001, duration=.001,
                              tracking_method="unknown")


def test_subbin_refinement_keeps_path_but_refines_frequency():
    sr = 384000
    tt = np.arange(int(0.015 * sr)) / sr
    x = np.zeros_like(tt)
    on = (tt >= .005) & (tt <= .008)
    tau = tt[on] - .005
    x[on] = (np.sin(2 * np.pi * (110000 * tau
                                - .5 * (50000 / .003) * tau ** 2))
             * np.sin(np.pi * tau / .003) ** 2)
    args = dict(time_mid=.0065, duration=.003, seed_freq_hz=85000,
                n_fft=512, hop=24, right_lookahead_frames=None)
    raw = track_reassigned_ridge(x, sr, subbin_refine=False, **args)
    precise = track_reassigned_ridge(x, sr, subbin_refine=True, **args)
    assert raw is not None and precise is not None
    np.testing.assert_allclose(raw[:, 0], precise[:, 0])
    np.testing.assert_allclose(raw[:, 2], precise[:, 2])
    assert np.isfinite(precise).all()
    assert np.max(np.abs(raw[:, 1] - precise[:, 1])) <= 3 * sr / 512 + 1e-9


def test_short_harmonic_sweep_can_be_tracked():
    sr = 384000
    tt = np.arange(int(.015 * sr)) / sr
    x = np.zeros_like(tt)
    on = (tt >= .006) & (tt < .00655)
    tau = tt[on] - .006
    freq0, delta = 137000, 30000
    x[on] = np.sin(2 * np.pi * (freq0 * tau
                                  - .5 * (delta / .00055) * tau ** 2))
    result = track_reassigned_ridge(
        x, sr, time_mid=.006275, duration=.00055, seed_freq_hz=122000,
        n_fft=192, hop=16,
    )
    assert result is not None
    assert len(result) >= 3
    assert np.all(np.diff(result[:, 0]) > 0)


def test_resolution_auto_and_explicit_override():
    from bat_analysis.reassignment_tracking import choose_reassignment_resolution
    assert choose_reassignment_resolution(0.00055) == (192, 16)
    assert choose_reassignment_resolution(0.003) == (512, 24)
    assert choose_reassignment_resolution(0.00055, n_fft=512, hop=24) == (512, 24)
    assert choose_reassignment_resolution(0.00055, n_fft=256) == (256, 16)
    with pytest.raises(ValueError, match="positive"):
        choose_reassignment_resolution(0.0)


def test_detector_candidate_pairs_time_frequency_and_bbox(monkeypatch):
    from bat_analysis import reassignment_tracking as tracking
    captured = {}
    def fake_track(y, sr, **kwargs):
        captured.update(kwargs)
        return np.ones((4, 3))
    monkeypatch.setattr(tracking, "track_reassigned_ridge", fake_track)
    signal = np.zeros(1024)
    candidate = dict(time_mid=0.011, duration=0.003,
                     peak_freq_hz=90000., t_start=0.010, t_end=0.013,
                     broad_fm_seed_freq_hz=108000.,
                     coarse_seed_time_s=0.0104)
    tracking.track_reassigned_candidate(signal, 384000, candidate)
    assert captured["time_bounds_s"] == (0.010, 0.013)
    assert captured["time_mid"] == 0.0104
    assert captured["seed_freq_hz"] == 108000.
    candidate["broad_fm_seed_freq_hz"] = float("nan")
    tracking.track_reassigned_candidate(signal, 384000, candidate)
    assert captured["time_mid"] == 0.011
    assert captured["seed_freq_hz"] == 90000.
    assert captured["duration"] == 0.003


def test_seed_radius_and_bounds_in_diagnostics():
    sr = 384000
    t = np.arange(int(0.020 * sr)) / sr
    y = np.zeros_like(t)
    on = (t >= 0.008) & (t <= 0.011)
    tau = t[on] - 0.008
    y[on] = np.sin(2 * np.pi * (110000 * tau -
                                0.5 * (45000 / .003) * tau**2))
    diag = {}
    curve = track_reassigned_ridge(
        y, sr, time_mid=0.0095, duration=0.003,
        seed_freq_hz=85000., time_bounds_s=(.008, .011),
        diagnostics=diag,
    )
    assert curve is not None
    assert abs(diag["anchor_time_offset_ms"]) <= 0.5 + 1e-6
    assert diag["reassignment_n_fft"] == 512
    assert diag["reassignment_hop"] == 28


def test_modelling_uses_coarse_time_only_with_its_frequency(monkeypatch):
    from bat_analysis import reassignment_tracking as trk
    seen = []
    def fake(y, sr, **kwargs):
        seen.append(kwargs)
        return np.array([[0.0105, 100000.0, 0.8],
                         [0.0110, 90000.0, 0.7],
                         [0.0115, 80000.0, 0.5]])
    monkeypatch.setattr(trk, "track_reassigned_ridge", fake)
    signal = np.zeros(10000)
    common = dict(time_mid=.011, duration=.003, seed_freq_hz=92000.,
                  broad_fm_seed_freq_hz=108000.,
                  chirp_start_s=.009, chirp_end_s=.013,
                  tracking_method="reassignment_flattop")
    process_full_spectrum(
        signal, 384000, **common,
        broad_fm_seed_time_s=.0104,
    )
    assert seen[-1]["time_mid"] == .0104
    assert seen[-1]["seed_freq_hz"] == 108000.
    assert seen[-1]["time_bounds_s"] == (.009, .013)
    process_full_spectrum(signal, 384000, **common)
    assert seen[-1]["time_mid"] == .011
    assert seen[-1]["seed_freq_hz"] == 92000.


def test_cross_seed_penalty_validation_and_diagnostics():
    sr = 384000
    t = np.arange(int(0.020 * sr)) / sr
    y = np.zeros_like(t)
    active = (t >= .007) & (t <= .011)
    tau = t[active] - .007
    y[active] = np.sin(2 * np.pi * (120000 * tau -
                                    .5 * (70000 / .004) * tau**2))
    kwargs = dict(time_mid=.009, duration=.004,
                  seed_freq_hz=85000)
    with pytest.raises(ValueError, match="cross-seed"):
        track_reassigned_ridge(y, sr, cross_seed_position_penalty=-1, **kwargs)
    diag = {}
    curve = track_reassigned_ridge(y, sr, diagnostics=diag, **kwargs)
    assert curve is not None
    assert diag["cross_seed_position_penalty"] == 0.01
    assert "cross_seed_velocity_bins_per_frame" in diag
    legacy_slope = track_reassigned_ridge(
        y, sr, cross_seed_velocity_penalty=0.0,
        cross_seed_position_penalty=0.0, **kwargs)
    assert legacy_slope is not None


def test_four_frame_right_lookahead_is_default_and_tracks_a_clean_sweep():
    sr = 384000
    t = np.arange(int(0.015 * sr)) / sr
    audio = np.sin(2 * np.pi * (90000 * t - 2e6 * t**2))
    options = dict(time_mid=0.007, duration=0.006, seed_freq_hz=62000)
    result = track_reassigned_ridge(audio, sr, **options)
    explicit_four = track_reassigned_ridge(audio, sr, right_lookahead_frames=4, **options)
    np.testing.assert_array_equal(result, explicit_four)
    assert track_reassigned_ridge(audio, sr, right_lookahead_frames=None, **options) is not None
    assert result is not None
    right = result[result[:, 0] >= options["time_mid"]]
    assert len(right) >= 10
    expected_hz = 90000 - 4e6 * right[:, 0]
    assert np.median(np.abs(right[:, 1] - expected_hz)) < 2000

    with pytest.raises(ValueError, match="right_lookahead_frames"):
        track_reassigned_ridge(audio, sr, right_lookahead_frames=0, **options)


def test_left_normal_is_vertical_for_flat_track_and_oblique_for_descent():
    from bat_analysis.reassignment_tracking import _left_normal_peaks
    evidence = np.zeros((5, 5))
    evidence[3, 3] = 1
    peaks = _left_normal_peaks(evidence, [0, 1], 0.0000625, 625., 2)
    assert peaks[2, 0] == 0
    assert peaks[2, 1] == pytest.approx(0.5)
    assert _left_normal_peaks(evidence, [1], 0.0000625, 625., 3)[3, 0] == 1
    assert _left_normal_peaks(evidence, [1], 0.0000625, 625., 4)[2, 0] == 0


def test_left_normal_does_not_wrap_at_window_boundary():
    from bat_analysis.reassignment_tracking import _left_normal_peaks
    evidence = np.zeros((5, 5))
    evidence[-1, :] = 1
    peaks = _left_normal_peaks(evidence, [0, 3], 0.0000625, 625., 2)
    assert not peaks[0].any()
    assert peaks[-2, 0] == 1


def test_left_secant_uses_four_steps_per_predecessor():
    from bat_analysis.reassignment_tracking import _left_displacements
    velocities = np.arange(4)
    prev = np.maximum(np.arange(11)[:, None] - velocities, 0)
    history = [np.broadcast_to(velocities, prev.shape),
               np.zeros_like(prev), np.full_like(prev, 2)]
    history[1][7, 1] = 3
    # Candidate row 10, current step 3. Predecessor 1 has steps 1,3,2.
    delta = _left_displacements(velocities, prev, history)
    np.testing.assert_array_equal(delta[10, 3], [5, 9, 7, 8])
    assert _left_displacements(velocities, prev, [])[0, 3, 0] == 3


def test_normal_peak_moves_both_coordinates_and_resamples_power():
    from bat_analysis.reassignment_tracking import _position_left_peaks
    dt, df = 0.0000625, 625.
    evidence = np.zeros((6, 6))
    evidence[4, 3] = 1
    power = np.arange(36.).reshape(6, 6)
    curve = np.array([[2*dt, 3*df, 0.], [3*dt, 2*df, 1.]])
    _position_left_peaks(curve, np.array([3, 2]), np.array([2, 3]), 1,
                         evidence, power, np.arange(6)*dt, np.arange(6)*df, dt, df)
    u = 1 / np.sqrt(2)
    np.testing.assert_allclose(curve[0], [(2+u)*dt, (3+u)*df, np.sqrt((20+7*u)/35)])
    np.testing.assert_array_equal(curve[1], [3*dt, 2*df, 1.])


def test_crossing_normal_peaks_keep_times_ordered():
    from bat_analysis.reassignment_tracking import _position_left_peaks
    dt, df = 0.0000625, 625.
    evidence = np.zeros((8, 8))
    evidence[6, 3] = evidence[3, 2] = 1
    rows, cols = np.array([5, 4, 3]), np.array([2, 3, 4])
    curve = np.column_stack((cols*dt, rows*df, np.ones(3)))
    _position_left_peaks(curve, rows, cols, 2, evidence, evidence,
                         np.arange(8)*dt, np.arange(8)*df, dt, df)
    assert curve[1, 0] < 3*dt
    assert np.all(np.diff(curve[:, 0]) > 0)
