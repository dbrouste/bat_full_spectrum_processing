import numpy as np
from scipy.interpolate import RegularGridInterpolator
from bat_analysis import reassignment_tracking as tracking


def test_normal_profile_width_and_contrast():
    t = np.linspace(0, .005, 101)
    f = np.arange(20000, 100001, 100.)
    sigma = 600.
    image = np.broadcast_to((.1 + .8*np.exp(-.5*((f-60000)/sigma)**2))[:, None], (len(f), len(t)))
    interp = RegularGridInterpolator((f,t), image, bounds_error=False, fill_value=np.nan)
    profile = tracking._normal_ridge_profile(interp, .0025, 60000, 0, .0001, 100.)
    assert abs(profile["contrast"]-.8)<.002
    assert abs(profile["width_khz_eq"]-2.355*sigma/1000)<.03
    edge = tracking._normal_ridge_profile(interp, .0025, f[0], 0, .0001, 100.)
    assert edge["width_khz_eq"] is None


def test_branch_observation_preserves_tracking(monkeypatch):
    sr=384000
    fft, hop=512, 28
    df=sr/fft
    f=np.arange(20000,150000,df)
    t=np.arange(80)*hop/sr
    anchor=60
    image=np.zeros((len(f),len(t)))
    for col in range(80):
        for row, value in [(anchor, 1.5 if col==25 else 1.0),
                           (anchor-4, .85 if col>=26 else 0.)]:
            image[:,col] += value*np.exp(-.5*((np.arange(len(f))-row)/.55)**2)
    def spec(*args,**kwargs):
        return dict(freqs_hz=f,times_s=t,stft_power=np.ones_like(image),
                    reassigned_power=np.ones_like(image),snr_db=np.full_like(image,40),
                    valid_fraction=1.)
    monkeypatch.setattr(tracking,"reassigned_spectrogram",spec)
    # use start=0, all frames in window
    kw=dict(time_mid=t[25],duration=.008,seed_freq_hz=f[anchor],n_fft=fft,hop=hop,
            max_step_hz=6000,complete_ends=False,trim_weak_tail=False,
            trim_echo_rebound=False,subbin_refine=False,search_margin_ms=0,
            ridge_preference_config=None)
    # Fake spectral output covers only the actual retained time window.
    monkeypatch.setattr(tracking,"build_tuned_evidence",lambda *a:image)
    audio=np.ones(4000)
    base=tracking.track_reassigned_ridge(audio,sr,**kw)
    diagnostics={}
    replay=tracking.track_reassigned_ridge(audio,sr,diagnostics=diagnostics,
                                           ridge_branch_diagnostics=True,**kw)
    np.testing.assert_array_equal(base,replay)
    events=diagnostics["ridge_branch_diagnostics"]["events"]
    assert events
    for event in events:
        candidates=event["candidates"]
        assert sum(c["selected"] for c in candidates)==1
        assert any(c["role"]=="continuation" for c in candidates)
        assert any(c["role"]=="descending" for c in candidates)
        assert all(1<=len(c["points"])<=4 for c in candidates)
        assert all(c["evidence_n"]==len(c["points"]) for c in candidates)

def test_default_preference_and_explicit_disable(monkeypatch):
    sr=384000
    fft,hop=512,28
    f=np.arange(20000,150000,sr/fft)
    t=np.arange(80)*hop/sr
    image=np.zeros((len(f),len(t)))
    for col in range(80):
        for row,value in [(60,1.5 if col==25 else 1.0),
                          (56,.85 if col>=26 else 0.)]:
            image[:,col]+=value*np.exp(-.5*((np.arange(len(f))-row)/.55)**2)
    monkeypatch.setattr(tracking,"reassigned_spectrogram",lambda *a,**k:
        dict(freqs_hz=f,times_s=t,stft_power=np.ones_like(image),
             reassigned_power=np.ones_like(image),snr_db=np.full_like(image,40),
             valid_fraction=1.))
    monkeypatch.setattr(tracking,"build_tuned_evidence",lambda *a:image)
    kw=dict(time_mid=t[25],duration=.008,seed_freq_hz=f[60],n_fft=fft,hop=hop,
            max_step_hz=6000,complete_ends=False,trim_weak_tail=False,
            trim_echo_rebound=False,subbin_refine=False,search_margin_ms=0)
    audio=np.ones(4000)
    d1,d2,d3,d4={},{},{},{}
    config=tracking.default_ridge_preference_config()
    assert config==dict(e_min=.8,evidence_weights=(4,3,2,1),min_descent_gain_bins=.5,
                        include_selected_peak=True,protect_descending_tail=True,
                        four_frame_bifurcation=True)
    a=tracking.track_reassigned_ridge(audio,sr,diagnostics=d1,**kw)
    b=tracking.track_reassigned_ridge(audio,sr,diagnostics=d2,ridge_preference_config=config,**kw)
    np.testing.assert_array_equal(a,b)
    assert d1["ridge_preference_config"]==d2["ridge_preference_config"]==config
    tracking.track_reassigned_ridge(audio,sr,diagnostics=d3,ridge_preference_config=None,**kw)
    assert d3["ridge_preference_config"] is None
    assert "ridge_preference_overrides" not in d3
    tracking.track_reassigned_ridge(audio,sr,diagnostics=d4,right_lookahead_frames=None,**kw)
    assert d4["ridge_preference_config"] is None
