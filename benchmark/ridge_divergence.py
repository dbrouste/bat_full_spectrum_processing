"""Reference-only divergence: descending manual tail versus horizontal auto."""
from __future__ import annotations
import numpy as np
from chirp_geometry import compare_normal_curves


def divergence_profile(t, f, curve, *, samples=61, horizontal=2., descending=3.,
                       near=1., growth=1., terminal=1.5):
    """Seconds/Hz in; signed normal distances in canonical kHz_eq.

    Manual and automatic slopes are measured at matched normal intersections
    over a five-sample rolling window. A divergence is a sustained positive
    separation in the descending manual tail, with a preceding agreement.
    Never extrapolate. Uncovered normals are reported separately.
    """
    if curve is None or len(curve)<2:
        return None
    mt=np.asarray(t)*1000
    mf=np.asarray(f)/1000
    at=np.asarray(curve)[:,0]*1000
    af=np.asarray(curve)[:,1]/1000
    x=np.linspace(mt[0],mt[-1],samples)
    g=compare_normal_curves(mt,mf,at,af,x)
    err=g["signed_normal_khz_eq"]
    ht=g["matched_times_ms"]
    hf=g["matched_freqs_khz"]
    rf=g["reference_freqs_khz"]
    ms=np.full(samples,np.nan)
    ps=np.full(samples,np.nan)
    for i in range(2,samples-2):
        sl=slice(i-2,i+3)
        if np.isfinite(ht[sl]).all() and ht[i+2]-ht[i-2]>1e-8:
            ms[i]=(rf[i+2]-rf[i-2])/(x[i+2]-x[i-2])
            ps[i]=(hf[i+2]-hf[i-2])/(ht[i+2]-ht[i-2])
    # A persistent mismatch in the final third. Require a horizontal auto
    # and descending reference on at least three consecutive normal samples.
    mismatch=(ms<=-descending)&(abs(ps)<=horizontal)&(err>near)
    onset=None
    for k in range(2,samples-4):
        if not mismatch[k:k+3].all():
            continue
        if not np.isfinite(err[k:k+3]).all():
            continue
        if not np.any(np.isfinite(err[:k]) & (abs(err[:k])<=near)):
            continue
        tail=np.flatnonzero(mismatch[k:] & np.isfinite(err[k:]))+k
        # Require the error to rise and the mismatch to reach the final third.
        if len(tail)<3 or tail[-1]<int(2*(samples-1)/3):
            continue
        j=tail[-1]
        if err[j]<terminal or err[j]-np.nanmin(err[max(0,k-5):k+1])<growth:
            continue
        # Backtrack to last agreement before persistent mismatch, without
        # crossing an uncovered sample; report uncertainty interval.
        a=k
        while a>0 and np.isfinite(err[a-1]) and err[a-1]>near:
            a-=1
        onset=dict(index=int(a),time_ms=float(x[a]),
                   last_agreement_ms=float(x[a-1]) if a and np.isfinite(err[a-1]) and abs(err[a-1])<=near else None,
                   confirmed_ms=float(x[k]),last_mismatch_ms=float(x[j]),
                   peak_error_khz_eq=float(np.max(err[tail])),
                   onset_auto_time_ms=float(ht[a]) if np.isfinite(ht[a]) else None,
                   duration_ms=float(x[j]-x[a]))
        break
    def clean(v):return [float(z) if np.isfinite(z) else None for z in v]
    return dict(times_ms=clean(x),signed_normal_khz_eq=clean(err),
                matched_times_ms=clean(ht),manual_slope_khz_ms=clean(ms),
                auto_slope_khz_ms=clean(ps),onset=onset,
                coverage=float(g["coverage_fraction"]),
                end_normal_khz_eq=float(err[-1]) if np.isfinite(err[-1]) else None)
