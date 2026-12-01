import numpy as np
from scipy.ndimage import gaussian_filter

from bat_analysis import reassignment_tracking as tracker
from bat_analysis.fast_modelling import process_reassigned_fast
from bat_analysis.modelling import process_full_spectrum


def test_tuned_evidence_preserves_gradients_above_32_db():
    regular = np.ones((8, 20))
    focused = regular.copy()
    regular[3, 10:12] = [1e5, 1e8]
    focused[3, 10:12] = [1e5, 1e8]
    snr = np.full_like(regular, 40.)
    actual = tracker.build_tuned_evidence(regular, focused, snr)
    floor = np.percentile(10*np.log10(regular), 20, axis=1)
    expected = (0.7*np.maximum(0, 10*np.log10(gaussian_filter(focused,(.9,.5),mode="constant"))-floor[:,None])
                + (1-.7)*np.maximum(0,10*np.log10(regular)-floor[:,None]))/32
    np.testing.assert_allclose(actual, expected)
    assert actual[3,11] > actual[3,10] > 1
    snr[3,11] = -21
    assert tracker.build_tuned_evidence(regular, focused, snr)[3,11] == 0


def test_tuned_defaults_reach_both_model_entrypoints(monkeypatch):
    calls = []
    def observe(y, sr, **kwargs):
        calls.append(kwargs)
        raise StopIteration
    monkeypatch.setattr(tracker, "reassigned_spectrogram", observe)
    import pytest
    y = np.zeros(12000)
    for model in (process_reassigned_fast, process_full_spectrum):
        with pytest.raises(StopIteration):
            model(y, 384000, time_mid=.01, duration=.0008, seed_freq_hz=80000)
        assert calls[-1]["n_fft"] == 512
        assert calls[-1]["hop"] == 28
        assert calls[-1]["snr_min_db"] == 10
        assert calls[-1]["snr_full_db"] == 23.5
    with pytest.raises(StopIteration):
        tracker.track_reassigned_ridge(y,384000,time_mid=.01,duration=.0008,n_fft=192,hop=16)
    assert calls[-1]["n_fft"] == 192
    assert calls[-1]["hop"] == 16
