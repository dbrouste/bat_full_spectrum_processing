import numpy as np
from benchmark.ridge_divergence import divergence_profile


def test_horizontal_divergence_and_agreement():
    t=np.linspace(0,.004,81)
    f=80000-5e6*t
    auto=np.column_stack((t,np.maximum(f,70000)))
    r=divergence_profile(t,f,auto)
    assert r["onset"] is not None
    assert 2 <= r["onset"]["time_ms"] <= 3
    assert r["onset"]["peak_error_khz_eq"]>3
    same=divergence_profile(t,f,np.column_stack((t,f)))
    assert same["onset"] is None


def test_truncation_not_divergence():
    t=np.linspace(0,.004,81)
    f=80000-5e6*t
    r=divergence_profile(t,f,np.column_stack((t[:40],f[:40])))
    assert r["onset"] is None
    assert r["coverage"]<1

from benchmark.ridge_divergence import locate_onset_backward


def test_backward_detects_two_samples_with_relative_slope():
    x=np.array([0., .05, .10, .15, .20])
    e=np.array([0., .1, .2, 3., 6.])
    r=locate_onset_backward(x,e,x,np.full(5,-20.),np.array([-20,-20,-18,-4,-6]))
    assert r["index"]==3
    assert r["last_agreement_ms"]==.10
    assert r["peak_error_khz_eq"]==6.
    assert not r["uncertain"]


def test_backward_single_sample_and_missing_normals():
    x=np.array([0., .05, .10, .15])
    r=locate_onset_backward(x,[0.,.1,np.nan,5.],x,[-20]*4,[-20,-20,np.nan,0.])
    assert r["index"]==3
    assert r["uncertain"]
    assert r["missing_normals"]==1


def test_backward_rejects_truncation_and_constant_offset():
    x=np.linspace(0,1,5)
    assert locate_onset_backward(x,[0,0,0,np.nan,np.nan],x,[-20]*5,[0]*5) is None
    assert locate_onset_backward(x,[5]*5,x,[-20]*5,[0]*5) is None
    assert locate_onset_backward(x,[0,0,0,3,6],x,[-20]*5,[-19]*5) is None


def test_backward_adaptive_profile_detects_short_tail():
    t=np.array([0.,.0038,.004])
    f=np.array([100000.,50000.,45000.])
    auto=np.array([[0,100000],[.0038,50000],[.0044,50000]])
    r=divergence_profile(t,f,auto,method="peak_backward")
    assert len(r["times_ms"])>=201
    assert r["onset"] is not None
    assert r["onset"]["last_agreement_ms"]>=3.7
