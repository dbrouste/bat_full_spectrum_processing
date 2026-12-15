"""Synthetic D04.1a checks; no real corpus, labels or reserved data."""
import numpy as np
import pytest
from bat_analysis.asymmetric_endpoints import refine_asymmetric_endpoints as refine
from bat_analysis.endpoint_stop_score import (
    INDICATORS, V0_REVIEW_CONFIG, V1_D04_CONFIG, V1_STANDARD_CONFIG, propose_right_stop,
)
from bat_analysis.reassignment_tracking import track_reassigned_ridge


def fixture_profiles(e=None, snr=None):
    t = np.arange(12)*.001
    f = np.array([70000., 75000., 80000.])
    curve = np.column_stack([t, np.full(12, 75000.), np.linspace(.2, .8, 12)])
    ep = np.array(e if e is not None else [.1,.2,.4,.5,1.,.8,.7,.6,.3,.1,.9,.9])
    sp = np.array(snr if snr is not None else [5,5,5,20,20,20,20,20,20,20,20,20], dtype=float)
    return curve, dict(times_s=t, freqs_hz=f, evidence=np.tile(ep,(3,1)),
        snr_db=np.tile(sp,(3,1)), anchor_time_s=.004,
        left_snr_db=10., right_evidence_pct=50.)


def test_separate_left_snr_and_right_evidence_keep_exact_interior():
    x,kw=fixture_profiles()
    x[:, 1] = np.clip(78000. - 1500. * (np.arange(len(x)) - 4), 70000., 80000.)
    out,diag=refine(x,**kw)
    np.testing.assert_array_equal(out,x[3:8])
    assert diag['evidence_max']==1 and diag['normalization_frozen']
    assert not np.shares_memory(out,x)


def test_left_does_not_use_relative_evidence_and_strong_right_is_retained():
    x,kw=fixture_profiles(e=[.01,.01,.01,.2,1,.9,.9,.9,.9,.9,.9,.9],snr=[12]*12)
    out,diag=refine(x,**kw)
    np.testing.assert_array_equal(out,x)


def test_normalization_is_not_recomputed_after_left_peak_removed():
    x,kw=fixture_profiles(e=[2,.2,.4,1,1,1,.95,.4,.3,.1,.9,.9])
    out,diag=refine(x,**kw)
    np.testing.assert_array_equal(out,x[3:6])
    assert diag['evidence_max']==2 and diag['right_evidence_threshold']==1
    assert diag['evidence_max_time_s']==0


def test_weak_gap_cannot_rejoin_later_strong_noise():
    x,kw=fixture_profiles()
    x[:, 1] = np.clip(78000. - 1500. * (np.arange(len(x)) - 4), 70000., 80000.)
    out,_=refine(x,**kw)
    assert out[-1,0]==x[7,0]
    assert np.all(out[:,0]<x[10,0])


def test_each_harmonic_uses_only_its_own_trajectory_maximum():
    x,kw=fixture_profiles()
    first,_=refine(x,**kw)
    kw['evidence']=kw['evidence']*.1
    kw['evidence'][0,:]=1e6  # unrelated frequency, not this path
    second,diag=refine(x,**kw)
    np.testing.assert_array_equal(first,second)
    assert diag['evidence_max']==pytest.approx(.1)


@pytest.mark.parametrize('kind',['zero','missing'])
def test_unavailable_maximum_rejects_explicitly(kind):
    x,kw=fixture_profiles()
    kw['evidence'][:]=0 if kind=='zero' else np.nan
    out,diag=refine(x,**kw)
    assert out is None and diag['stop_reason']=='experimental_evidence_max_unavailable'


def test_missing_support_stops_without_mutating_read_only_inputs():
    x,kw=fixture_profiles();kw['snr_db'][:,2]=np.nan
    x[:, 1] = np.clip(78000. - 1500. * (np.arange(len(x)) - 4), 70000., 80000.)
    original=x.copy()
    for a in [x,kw['evidence'],kw['snr_db']]:a.setflags(write=False)
    out,_=refine(x,**kw)
    np.testing.assert_array_equal(out,x[3:8])
    np.testing.assert_array_equal(x,original)


@pytest.mark.parametrize('change',[dict(left_snr_db=-1),dict(right_evidence_pct=0),
    dict(right_evidence_pct=101),dict(left_snr_db=None),dict(right_evidence_pct=np.inf)])
def test_invalid_thresholds_fail_before_tracking(change):
    x,kw=fixture_profiles();kw.update(change)
    with pytest.raises(ValueError):refine(x,**kw)


def test_no_supported_seed_or_too_short_candidate_is_not_hidden_as_baseline():
    x,kw=fixture_profiles();kw['left_snr_db']=25
    out,d=refine(x,**kw)
    assert out is None and d['stop_reason']=='experimental_anchor_below_left_snr'
    x,kw=fixture_profiles();kw['min_duration_s']=.01
    out,d=refine(x,**kw)
    assert out is None and d['stop_reason']=='experimental_insufficient_retained_support'


def synthetic_audio():
    sr=384000;t=np.arange(int(.018*sr))/sr
    rng=np.random.default_rng(12);y=rng.normal(0,1e-5,len(t))
    active=(t>=.004)&(t<=.012);u=t[active]-.004
    y[active]+=.6*np.sin(2*np.pi*(95000*u-.5*(35000/.008)*u*u))*np.sin(np.pi*u/.008)**2
    return y,sr,dict(time_mid=.008,duration=.008,seed_freq_hz=77500.)


@pytest.mark.parametrize("profile, options", [
    (V0_REVIEW_CONFIG, {}),
    (V1_STANDARD_CONFIG, {}),
    (V1_D04_CONFIG, dict(experimental_endpoints=True, experimental_left_snr_db=12,
                         experimental_right_evidence_pct=50)),
])
def test_v1_stop_diagnostic_preserves_returned_curve(profile, options):
    y, sr, kw = synthetic_audio()
    before, after = {}, {}
    reference = track_reassigned_ridge(
        y, sr, diagnostics=before, endpoint_score_config=None, **kw, **options,
    )
    curve = track_reassigned_ridge(
        y, sr, diagnostics=after, endpoint_score_config=profile, **kw, **options,
    )
    assert reference is not None
    np.testing.assert_array_equal(curve, reference)
    assert "endpoint_stop_score_v0" not in before
    diagnostic = after["endpoint_stop_score_v0"]
    assert diagnostic["current_time_s"] == reference[-1, 0]
    assert len(diagnostic["score"]) == len(diagnostic["indicators"]["time_s"])
    expected = propose_right_stop(
        diagnostic["indicators"], start_s=diagnostic["start_s"], **profile,
    )
    np.testing.assert_array_equal(diagnostic["score"], expected["score"])


@pytest.mark.parametrize("options", [
    {},
    dict(experimental_endpoints=True, experimental_left_snr_db=12,
         experimental_right_evidence_pct=50),
])
def test_default_diagnostic_uses_standard_profile_in_both_modes(options):
    y, sr, kw = synthetic_audio()
    diag = {}
    curve = track_reassigned_ridge(y, sr, diagnostics=diag, **kw, **options)
    stop = diag["endpoint_stop_score_v0"]
    expected = propose_right_stop(
        stop["indicators"], start_s=stop["start_s"], **V1_STANDARD_CONFIG,
    )
    np.testing.assert_array_equal(stop["score"], expected["score"])
    assert stop["proposed_index"] == expected["proposed_index"]
    assert stop["proposed_time_s"] == expected["proposed_time_s"]
    assert not np.shares_memory(curve, stop["indicators"]["time_s"])
    plain = track_reassigned_ridge(y, sr, **kw, **options)
    np.testing.assert_array_equal(curve, plain)


def test_no_score_work_without_diagnostics_or_when_disabled(monkeypatch):
    y, sr, kw = synthetic_audio()
    diag = {"endpoint_stop_score_v0": {"proposed_time_s": 1.0}}
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected endpoint score extraction")
    monkeypatch.setattr("bat_analysis.endpoint_stop_score.extract_indicators", forbidden)
    track_reassigned_ridge(y, sr, **kw)
    track_reassigned_ridge(y, sr, diagnostics=diag, endpoint_score_config=None, **kw)
    assert "endpoint_stop_score_v0" not in diag


@pytest.mark.parametrize("profile", [V1_STANDARD_CONFIG, V1_D04_CONFIG])
def test_v1_single_crossing_stops_at_preceding_sample(profile):
    assert set(profile["weights"]) == set(profile["scales"]) == set(INDICATORS)
    assert sum(profile["weights"].values()) == pytest.approx(1.0)
    times = np.arange(5) * 0.0001
    indicators = {"time_s": times}
    for name, (keep, stop) in profile["scales"].items():
        indicators[name] = [keep, stop, keep, stop, keep]
    result = propose_right_stop(indicators, start_s=times[1], **profile)
    np.testing.assert_allclose(result["score"], [0, 1, 0, 1, 0])
    assert result["proposed_index"] == 2
    assert result["proposed_time_s"] == times[2]


def test_disabled_default_is_exact_and_has_no_new_diagnostics(monkeypatch):
    y,sr,kw=synthetic_audio();before=y.copy();a={};b={}
    normal=track_reassigned_ridge(y,sr,diagnostics=a,**kw)
    def forbidden(*args,**kwargs):raise AssertionError('disabled experiment executed')
    monkeypatch.setattr('bat_analysis.asymmetric_endpoints.refine_asymmetric_endpoints',forbidden)
    disabled=track_reassigned_ridge(y,sr,diagnostics=b,experimental_endpoints=False,
        experimental_left_snr_db=-123,experimental_right_evidence_pct=999,**kw)
    np.testing.assert_array_equal(normal,disabled)
    np.testing.assert_array_equal(y,before)
    assert 'experimental_endpoint_refinement' not in a and 'experimental_endpoint_refinement' not in b
    np.testing.assert_equal(
        {k:v for k,v in a.items() if k!='timings_ms'},
        {k:v for k,v in b.items() if k!='timings_ms'},
    )


def test_experiment_keeps_legacy_guards_and_freezes_a_threshold_independent_probe(monkeypatch):
    import bat_analysis.ridge_confidence as confidence
    import bat_analysis.endpoint_refinement as endpoint
    import bat_analysis.asymmetric_endpoints as asymmetric
    called=[]
    for module,name in [(confidence,'trim_weak_right_tail'),(endpoint,'refine_ridge_endpoint'),
                         (confidence,'trim_rebound_echo_tail'),(asymmetric,'refine_asymmetric_endpoints')]:
        original=getattr(module,name)
        def wrap(*a,_original=original,_name=name,**kw):
            called.append(_name);return _original(*a,**kw)
        monkeypatch.setattr(module,name,wrap)
    y,sr,kw=synthetic_audio();a={};b={}
    one=track_reassigned_ridge(y,sr,experimental_endpoints=True,experimental_left_snr_db=8,
        experimental_right_evidence_pct=20,refine_endpoints=True,diagnostics=a,**kw)
    two=track_reassigned_ridge(y,sr,experimental_endpoints=True,experimental_left_snr_db=12,
        experimental_right_evidence_pct=50,refine_endpoints=True,diagnostics=b,**kw)
    expected=['trim_weak_right_tail','refine_ridge_endpoint','trim_rebound_echo_tail','refine_asymmetric_endpoints']
    assert called==expected*2
    assert one is not None and two is not None
    da=a['experimental_endpoint_refinement'];db=b['experimental_endpoint_refinement']
    assert da['evidence_max']==db['evidence_max']
    assert da['source_points']==db['source_points']
    assert da['evidence_max_time_s']==db['evidence_max_time_s']
    assert all(np.isfinite(out).all() and np.all(np.diff(out[:,0])>0) for out in [one,two])


def test_enabled_mode_requires_explicit_parameters():
    y,sr,kw=synthetic_audio()
    with pytest.raises(ValueError,match='require both'):
        track_reassigned_ridge(y,sr,experimental_endpoints=True,**kw)



def test_pre_peak_dip_keeps_the_observed_curve_to_first_post_peak_crossing():
    x, kw = fixture_profiles(e=[.1,.2,.4,.5,.3,.2,.8,1.,.5,.3,.9,.9])
    out, diag = refine(x, **kw)
    np.testing.assert_array_equal(out, x[3:9])
    assert diag['right_scan_start_index'] == 7


def test_missing_evidence_prevents_a_jump_to_the_peak():
    x, kw = fixture_profiles(e=[.1,.2,.4,.5,.7,.8,.9,np.nan,1.,.8,.7,.6])
    out, diag = refine(x, **kw)
    assert diag['right_scan_start_index'] == 4
    assert out[-1, 0] < x[6, 0]


def test_post_peak_variation_cuts_a_nearly_horizontal_tail():
    x, kw = fixture_profiles()
    out, diag = refine(x, **kw)
    np.testing.assert_array_equal(out, x[3:7])
    assert diag['right_variation_index'] == 6
    assert diag['right_variation_drop_pct'] == pytest.approx(70.0)
