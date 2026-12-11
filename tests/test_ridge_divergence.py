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
