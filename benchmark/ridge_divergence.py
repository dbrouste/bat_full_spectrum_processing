"""Reference-only divergence: descending manual tail versus horizontal auto."""
from __future__ import annotations
import numpy as np
from chirp_geometry import compare_normal_curves


def divergence_profile(t, f, curve, *, samples=61, horizontal=2., descending=3.,
                       near=1., growth=1., terminal=1.5, relative_horizontal=.5,
                       min_run=3, method="legacy", max_step_ms=.02, backward_options=None):
    """Seconds/Hz in; signed normal distances in canonical kHz_eq.

    Manual and automatic slopes are measured around the reference and
    matched normal intersection times on their own time axes. A divergence is a sustained positive
    separation in the descending manual tail, with a preceding agreement.
    Never extrapolate. Uncovered normals are reported separately.
    """
    if curve is None or len(curve)<2:
        return None
    mt=np.asarray(t)*1000
    mf=np.asarray(f)/1000
    at=np.asarray(curve)[:,0]*1000
    af=np.asarray(curve)[:,1]/1000
    if method not in ("legacy", "peak_backward"):
        raise ValueError("Unknown divergence localization method")
    if method == "peak_backward":
        if max_step_ms <= 0:
            raise ValueError("max_step_ms must be positive")
        samples=max(samples, int(np.ceil((mt[-1]-mt[0])/max_step_ms))+1)
    x=np.linspace(mt[0],mt[-1],samples)
    g=compare_normal_curves(mt,mf,at,af,x)
    err=g["signed_normal_khz_eq"]
    ht=g["matched_times_ms"]
    hf=g["matched_freqs_khz"]
    rf=g["reference_freqs_khz"]
    # Estimate the two slopes on their own local time axes. The normal
    # intersections need not move at the same rate along both trajectories.
    ms=np.full(samples,np.nan)
    ps=np.full(samples,np.nan)
    half=max(.05,min(.15,(mt[-1]-mt[0])/30))
    for i in range(samples):
        lo,hi=max(mt[0],x[i]-half),min(mt[-1],x[i]+half)
        if hi>lo:
            ms[i]=(np.interp(hi,mt,mf)-np.interp(lo,mt,mf))/(hi-lo)
        if np.isfinite(ht[i]):
            lo,hi=max(at[0],ht[i]-half),min(at[-1],ht[i]+half)
            if hi>lo:
                ps[i]=(np.interp(hi,at,af)-np.interp(lo,at,af))/(hi-lo)
    if method == "peak_backward":
        onset=locate_onset_backward(x,err,ht,ms,ps, **(backward_options or {}))
    else:
        onset=locate_onset(x,err,ht,ms,ps,horizontal=horizontal,descending=descending,
                           near=near,growth=growth,terminal=terminal,
                           relative_horizontal=relative_horizontal,min_run=min_run)
    def clean(v):return [float(z) if np.isfinite(z) else None for z in v]
    return dict(times_ms=clean(x),signed_normal_khz_eq=clean(err),
                matched_times_ms=clean(ht),manual_slope_khz_ms=clean(ms),
                auto_slope_khz_ms=clean(ps),onset=onset,
                coverage=float(g["coverage_fraction"]),
                end_normal_khz_eq=float(err[-1]) if np.isfinite(err[-1]) else None)


def locate_onset(x,err,ht,ms,ps, *, horizontal=2., descending=3.,
                 near=1., growth=1., terminal=1.5, relative_horizontal=.5,
                 min_run=3):
    """Threshold crossing with a nearby preceding agreement; not exact physical bifurcation."""
    x,err,ht,ms,ps=(np.asarray(v,dtype=float) for v in (x,err,ht,ms,ps))
    # Find a sustained positive normal-error increase from a nearby
    # previously aligned sample. Confirm with a descending manual slope
    # and a substantially flatter auto slope; no extrapolation.
    samples=len(x)
    flat=(ms<=-descending)&(abs(ps)<=horizontal)&(abs(ps)<=relative_horizontal*abs(ms))
    onset=None
    for k in range(1,samples-min_run+1):
        if not np.isfinite(err[k]) or err[k]<=near:
            continue
        if not np.isfinite(err[k-1]) or abs(err[k-1])>near:
            continue
        j=k
        while j+1<samples and np.isfinite(err[j+1]) and err[j+1]>near:
            j+=1
        if j-k+1<min_run or j<int(2*(samples-1)/3):
            continue
        flat_run=flat[k:j+1]
        if not any(flat_run[i:i+min_run].all() for i in range(len(flat_run)-min_run+1)):
            continue
        if err[j]<terminal or err[j]-err[k-1]<growth:
            continue
        confirmed=next(i for i in range(k,j-min_run+2) if flat[i:i+min_run].all())
        onset=dict(index=k,time_ms=float(x[k]),last_agreement_ms=float(x[k-1]),
                   confirmed_ms=float(x[confirmed]),last_mismatch_ms=float(x[j]),
                   peak_error_khz_eq=float(np.max(err[k:j+1])),
                   onset_auto_time_ms=float(ht[k]) if np.isfinite(ht[k]) else None,
                   duration_ms=float(x[j]-x[k]))
        break
    return onset


def locate_onset_backward(x, err, ht, ms, ps, *, near=.5, peak_min=2.,
                          growth_min=2., min_growth_rate=2.,
                          descending=1., relative_horizontal=.65):
    """Find a large positive separation, then bracket its onset backwards.

    No minimum mismatch duration or absolute automatic slope cutoff.
    Rates are kHz_eq/ms; slopes are kHz/ms. Missing normal intersections
    are not assigned errors. An onset bracket containing missing normals
    is flagged uncertain rather than interpolated across the gap.
    This is a reference-only screening measure, not a tracker decision.
    """
    x,err,ht,ms,ps=(np.asarray(v,dtype=float) for v in (x,err,ht,ms,ps))
    valid=np.isfinite(err)
    agreement=valid & (np.abs(err)<=near)
    peak_mask=(valid & (err>=peak_min) & (ms<=-descending)
               & (np.abs(ps)<=relative_horizontal*np.abs(ms)))
    # Test strongest qualifying point first. A high error without a preceding
    # agreement is not a localized bifurcation.
    candidates=np.flatnonzero(peak_mask)
    for peak in sorted(candidates, key=lambda i: err[i], reverse=True):
        previous=np.flatnonzero(agreement[:peak])
        if not len(previous):
            continue
        a=int(previous[-1])
        delta=float(err[peak]-err[a])
        dt=float(x[peak]-x[a])
        if dt<=0 or delta<growth_min or delta/dt<min_growth_rate:
            continue
        indices=np.flatnonzero(valid[a+1:peak+1])+a+1
        # A negative mismatch is not a continuous positive divergence.
        if np.any(err[indices]<-near):
            continue
        crossing=indices[err[indices]>near]
        if not len(crossing):
            continue
        k=int(crossing[0])
        missing=int(np.count_nonzero(~valid[a+1:peak+1]))
        return dict(index=k,time_ms=float(x[k]),last_agreement_ms=float(x[a]),
                    confirmed_ms=float(x[peak]),last_mismatch_ms=float(x[peak]),
                    peak_error_khz_eq=float(err[peak]),growth_khz_eq=delta,
                    growth_rate_khz_eq_ms=delta/dt,
                    onset_auto_time_ms=float(ht[k]) if np.isfinite(ht[k]) else None,
                    duration_ms=float(x[peak]-x[k]),
                    onset_bracket_ms=float(x[k]-x[a]),
                    missing_normals=missing,uncertain=bool(missing),
                    manual_slope_khz_ms=float(ms[peak]),
                    auto_slope_khz_ms=float(ps[peak]))
    return None
