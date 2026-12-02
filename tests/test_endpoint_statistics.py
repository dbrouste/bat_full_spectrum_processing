import numpy as np
from benchmark.endpoint_statistics import measure, evidence_map

def test_geometry():
    ts=np.linspace(0,.01,101)
    fs=np.linspace(20000,100000,81)
    e=np.ones((len(fs),len(ts)))
    rows=measure(np.array([.003,.005]),np.array([80000,60000]),ts,fs,e,e*20)
    assert len(rows)==28
    for row in rows:
        assert abs(row["evidence_relative_pct"]-100)<1e-9
        assert abs(row["normal_distance_khz_eq"])<1e-9
        assert abs(row["snr_relative_db"])<1e-9
    assert np.isclose(rows[0]["time_ms"],3.3)
    assert np.isclose(rows[14]["time_ms"],4.7)
    assert np.isclose(rows[6]["time_ms"],3)
    assert np.isclose(rows[20]["time_ms"],5)

def test_real_grid():
    sr=384000
    t=np.arange(3840)/sr
    y=.1*np.sin(2*np.pi*(90000*t-4e6*t*t))
    tt=np.array([.003,.005])
    f=90000-8e6*tt
    rows=measure(tt,f,*evidence_map(y,sr,tt))
    assert len(rows)==28
    assert all(np.isfinite(r["snr_db"]) for r in rows)
