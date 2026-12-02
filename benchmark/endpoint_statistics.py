"""D03: independent manual endpoint measurements on tuned tracker evidence."""
import argparse
from html import escape
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.interpolate import RegularGridInterpolator
from bat_analysis.reassignment import reassigned_spectrogram
from bat_analysis.reassignment_tracking import build_tuned_evidence
from benchmark.manual_annotations import validated_manual_chirps
from laboratory.dataset import collect_annotations

OFFSETS = np.arange(-300, 301, 100)
METRICS = ["snr_db", "snr_relative_db", "evidence", "evidence_relative_pct"]
PERCENTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]
DT_REF, DF_REF = .0005, 5000.
NORMAL_RADIUS_KHZ_EQ = 3.


def segment_peak(interpolate, origin, direction, axes, radius):
    """Maximize bilinear evidence along a clipped straight segment."""
    if not np.isfinite(origin).all():
        return np.full(2, np.nan), np.nan
    lo, hi = -radius, radius
    crossings = [0.]
    for axis, start, step in zip(axes, origin, direction):
        if step == 0:
            if not axis[0] <= start <= axis[-1]:
                return np.full(2, np.nan), np.nan
            continue
        cuts = (axis - start) / step
        lo, hi = max(lo, min(cuts[0], cuts[-1])), min(hi, max(cuts[0], cuts[-1]))
        crossings.extend(cuts[(cuts > -radius) & (cuts < radius)])
    if lo > hi:
        return np.full(2, np.nan), np.nan
    knots = np.unique(np.clip([lo, hi, *crossings], lo, hi))

    def points(distances):
        coordinates = origin + distances[:, None] * direction
        return np.column_stack([np.clip(v, axis[0], axis[-1])
                                for v, axis in zip(coordinates.T, axes)])

    values = interpolate(points(knots))
    midpoint_values = interpolate(points((knots[:-1] + knots[1:]) / 2))
    # Within one grid cell, interpolation along the normal is quadratic.
    quadratic = 2 * (values[:-1] + values[1:] - 2 * midpoint_values)
    linear = values[1:] - values[:-1] - quadratic
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = -linear / (2 * quadratic)
    interior = (quadratic < 0) & (fraction > 0) & (fraction < 1)
    vertices = knots[:-1][interior] + np.diff(knots)[interior] * fraction[interior]
    distances = np.r_[knots, vertices]
    coordinates = points(distances)
    values = interpolate(coordinates)
    if not np.isfinite(values).any():
        return np.full(2, np.nan), np.nan
    best = np.flatnonzero(np.isclose(values, np.nanmax(values), rtol=1e-12, atol=1e-12))
    best = best[np.argmin(np.abs(distances[best]))]
    return coordinates[best], distances[best]


def evidence_map(y, sr, t):
    duration = t[-1] - t[0]
    margin = (1.5 + .5 * np.clip((1.5-duration*1000)/.5, 0, 1))/1000
    start, stop = max(0, t[0]-margin), min(len(y)/sr, t[-1]+margin)
    first, last = max(0, int(start*sr)-512), min(len(y), int(stop*sr)+512)
    r = reassigned_spectrogram(y[first:last], sr, n_fft=512, hop=28,
        fmin=20000, fmax=min(150000, sr/2), noise_percentile=20,
        snr_min_db=10, snr_full_db=23.5)
    times = r["times_s"] + first/sr
    keep = (times >= start) & (times <= stop)
    snr = r["snr_db"][:, keep]
    evidence = build_tuned_evidence(r["stft_power"][:, keep],
                                   r["reassigned_power"][:, keep], snr)
    return times[keep], r["freqs_hz"], evidence, snr


def measure(t, f, times, freqs, evidence, snr):
    """Seconds/Hz; normal distances use 0.5 ms / 5 kHz coordinates."""
    if len(times) < 2 or len(freqs) < 2:
        raise ValueError("insufficient evidence grid")
    e = RegularGridInterpolator((times, freqs), evidence.T, bounds_error=False,
                                fill_value=np.nan)
    s = RegularGridInterpolator((times, freqs), snr.T, bounds_error=False,
                                fill_value=np.nan)
    axes = times, freqs
    trajectory = np.column_stack((t, f))
    maxima = []
    for interpolate in (e, s):
        peaks = [segment_peak(interpolate, (a + b) / 2, (b - a) / 2, axes, 1.)[0]
                 for a, b in zip(trajectory[:-1], trajectory[1:])]
        values = interpolate(peaks)
        maxima.append(np.nanmax(values) if np.isfinite(values).any() else np.nan)
    emax, smax = maxima
    rows = []
    for side, i, sign in [("left", 0, -1), ("right", -1, 1)]:
        j = 1 if i == 0 else -2
        slope = (f[j]-f[i])/(t[j]-t[i])
        for offset in OFFSETS:
            x = t[i]+sign*offset*1e-6
            if t[0] <= x <= t[-1]:
                z = np.interp(x, t, f)
                k = np.clip(np.searchsorted(t, x, side="right")-1, 0, len(t)-2)
                local_slope = (f[k+1]-f[k])/(t[k+1]-t[k])
            elif offset < 0:
                z = np.nan
                local_slope = slope
            else:
                z = f[i]+slope*(x-t[i])
                local_slope = slope
            tangent = np.array([1., local_slope*DT_REF/DF_REF])
            normal = np.array([-tangent[1], tangent[0]])/np.linalg.norm(tangent)
            exact = np.array([x, z])
            peak, displacement = segment_peak(
                e, exact, normal * np.array([DT_REF, DF_REF]) / (DF_REF / 1000),
                axes, NORMAL_RADIUS_KHZ_EQ)
            for method, point, distance in [("exact", exact, 0.),
                                             ("normal", peak, displacement)]:
                value, noise = float(e(point)[0]), float(s(point)[0])
                rows.append(dict(side=side, offset_us=int(offset), method=method,
                    time_ms=point[0]*1000, frequency_khz=point[1]/1000,
                    normal_distance_khz_eq=distance, slope_khz_ms=local_slope/1e6,
                    duration_ms=(t[-1]-t[0])*1000, evidence=value, evidence_max=emax,
                    evidence_relative_pct=100*value/emax if emax>0 else np.nan,
                    snr_db=noise, snr_max_db=smax, snr_relative_db=noise-smax))
    return rows


def statistics(df):
    rows = []
    keys = ["partition", "side", "method", "offset_us", "nature", "harmonic_order", "snr_class"]
    for stratum, group_keys in [
        ("all", keys[:4]), ("nature", keys[:5]),
        ("nature_snr", keys[:5]+["snr_class"]), ("nature_order_snr", keys),
    ]:
        for key, group in df.groupby(group_keys, dropna=False, observed=True):
            for metric in METRICS:
                x = group[metric].dropna()
                row = dict(zip(group_keys, key))
                row.update(stratum=stratum, metric=metric, count=len(x), missing=len(group)-len(x),
                           low_count=len(x)<20, minimum=x.min(), maximum=x.max(),
                           mean=x.mean(), std=x.std())
                row.update({f"p{p}": x.quantile(p/100) for p in PERCENTILES})
                rows.append(row)
    return pd.DataFrame(rows)


def run(wav_root, annotations, manifest, output):
    import plotly.express as px
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    split = pd.read_csv(manifest, dtype=str)
    if not {"wav", "partition"} <= set(split):
        raise ValueError("manifest must contain wav and partition columns")
    split = split[split.partition.isin(("development", "calibration", "validation"))].copy()
    split["wav"] = split.wav.str.replace("\\", "/", regex=False)
    if split.wav.isna().any() or split.wav.str.casefold().duplicated().any():
        raise ValueError("duplicate WAV in manifest")
    root = wav_root.resolve()
    for wav in split.wav:
        path = Path(wav)
        if (path.anchor or ".." in path.parts or
                not (root / path).resolve().is_relative_to(root) or
                any(part.casefold() in {"test", "p3", "holdout", "heldout"}
                    for part in (*path.parts, *(root / path).resolve().parts))):
            raise ValueError(f"unsafe WAV path: {wav}")
    records = collect_annotations(annotations, wav_root)
    output.mkdir(parents=True, exist_ok=True)
    rows, errors, examples = [], [], []
    for item in split.itertuples():
        if item.wav not in records:
            errors.append(dict(wav=item.wav, error="missing annotation record"))
            continue
        chirps = validated_manual_chirps(records[item.wav])
        if not chirps:
            continue
        try:
            y, sr = sf.read(wav_root/item.wav)
            if y.ndim == 2:
                y = y.mean(axis=1)
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(dict(wav=item.wav, error=str(exc)))
            continue
        for c in chirps:
            try:
                pts = sorted(c["points"], key=lambda p:p["t_ms"])
                t = np.array([p["t_ms"] for p in pts], float)/1000
                f = np.array([p["f_khz"] for p in pts], float)*1000
                if len(t)<2 or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(np.diff(t)<=0):
                    raise ValueError("invalid trajectory")
                times, freqs, e, s = evidence_map(y, sr, t)
                measured = measure(t, f, times, freqs, e, s)
                order = c.get("harmonic_order")
                nature = "fundamental" if order == 1 else "harmonic" if isinstance(order,int) and order>1 else "unknown"
                for row in measured:
                    row.update(wav=item.wav, session=getattr(item, "session", str(Path(item.wav).parent)),
                        chirp_id=c.get("chirp_id"), partition=item.partition,
                        nature=nature, harmonic_order=order)
                rows.extend(measured)
                score = measured[6]["evidence_relative_pct"]
                examples.append((score, item.wav, c.get("chirp_id"), t, f, times, freqs, e, measured))
                # Bound retained maps to 25 representative rank samples.
                if len(examples)>50:
                    examples.sort(key=lambda x: (not np.isfinite(x[0]), x[0]))
                    examples = [examples[k] for k in np.linspace(0,len(examples)-1,25).astype(int)]
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(dict(wav=item.wav, chirp_id=c.get("chirp_id"), error=str(exc)))
    pd.DataFrame(errors, columns=["wav","chirp_id","error"]).to_csv(output/"endpoint_errors.csv",index=False)
    if not rows:
        raise ValueError("no valid manual endpoint measurements")
    df = pd.DataFrame(rows)
    df["snr_class"] = pd.cut(df.snr_max_db, [-np.inf,15,25,35,np.inf],
        labels=["<15","15-25","25-35",">=35"], right=False)
    endpoints = df[df.offset_us==0]
    df.to_csv(output/"endpoint_profiles.csv", index=False)
    endpoints.to_csv(output/"endpoint_measurements.csv", index=False)
    stats = statistics(df)
    stats.to_csv(output/"endpoint_statistics.csv", index=False)
    config = dict(protocol="D03-v1", fft=512, hop=28, noise_percentile=20,
        snr_fade_db=[10,23.5], offsets_us=OFFSETS.tolist(), normal_khz_eq=3,
        dt_ref_ms=.5, df_ref_khz=5, evidence_scale="native contrast / maximum on the same manual trajectory",
        normal_maximum="continuous bilinear interpolation, clipped to the evidence grid",
        snr_definition="STFT dB minus frequency-wise temporal 20th percentile",
        window="manual bounds with tracker bounded margin", manifest=str(manifest),
        annotations=str(annotations), wav_root=str(wav_root),
        commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        errors=len(errors))
    (output/"endpoint_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    figs=[]
    for metric in METRICS:
        figs.extend([px.histogram(endpoints,x=metric,color="side",facet_col="method",barmode="overlay"),
                     px.ecdf(endpoints,x=metric,color="side",facet_col="method"),
                     px.box(endpoints,x="snr_class",y=metric,color="side",facet_col="nature"),
                     px.scatter(endpoints,x="snr_max_db",y=metric,color="side",hover_data=["wav","chirp_id"])])
        fig=go.Figure()
        for (side,method), g in df.groupby(["side","method"]):
            q=g.groupby("offset_us")[metric].quantile([.1,.25,.5,.75,.9]).unstack()
            for p in [.1,.9,.25,.75,.5]:
                fig.add_scatter(x=q.index,y=q[p],name=f"{side} {method} P{int(p*100)}",
                    mode="lines",line=dict(dash="solid" if p==.5 else "dot"))
        fig.update_layout(title=metric+" endpoint profiles")
        figs.append(fig)
    figs.append(px.scatter(endpoints,x="snr_db",y="evidence_relative_pct",color="side"))
    for metric in METRICS:
        paired=endpoints.pivot_table(index=["partition","wav","chirp_id","side"],columns="method",values=metric).reset_index()
        if {"exact","normal"}<=set(paired):
            figs.append(px.scatter(paired,x="exact",y="normal",color="side",title=metric+" exact vs normal"))
    examples.sort(key=lambda x: (not np.isfinite(x[0]), x[0]))
    chosen=[examples[k] for k in np.linspace(0,len(examples)-1,min(25,len(examples))).astype(int)] if examples else []
    grid=make_subplots(rows=5,cols=5,subplot_titles=[
        f"{escape(str(x[2]))} / {x[0]:.0f}%" if np.isfinite(x[0]) else
        f"{escape(str(x[2]))} / N/A" for x in chosen])
    for k,(_,wav,cid,t,f,ts,fs,e,measured) in enumerate(chosen):
        rr,cc=divmod(k,5)
        grid.add_trace(go.Heatmap(x=ts*1000,y=fs/1000,z=e,showscale=False),row=rr+1,col=cc+1)
        grid.add_trace(go.Scatter(x=t*1000,y=f/1000,mode="lines+markers",line=dict(color="white"),
            name="Annotation manuelle", legendgroup="manual", showlegend=k == 0,
            text=escape(f"{wav} · {cid}"),
            hovertemplate="%{text}<br>%{x:.3f} ms · %{y:.2f} kHz<extra></extra>"),row=rr+1,col=cc+1)
        for method, label, color, symbol in [
            ("exact", "Point exact", "#ffb000", "circle-open"),
            ("normal", "Maximum sur la normale", "#00e5ff", "x"),
        ]:
            points = [m for m in measured if m["method"] == method]
            def hover(m):
                values = [m["snr_db"], m["evidence_relative_pct"], m["normal_distance_khz_eq"]]
                snr, relative, distance = [f"{v:.2f}" if np.isfinite(v) else "N/A" for v in values]
                return (f'{m["side"]} · {m["offset_us"]:+d} µs<br>'
                        f"SNR {snr} dB<br>Évidence relative {relative} %<br>"
                        f"Déplacement signé {distance} kHz équiv.")
            grid.add_trace(go.Scatter(
                x=[m["time_ms"] for m in points], y=[m["frequency_khz"] for m in points],
                mode="markers", name=label, legendgroup=method, showlegend=k == 0,
                marker=dict(color=color, symbol=symbol, size=8, line=dict(width=1.5)),
                text=[hover(m) for m in points],
                hovertemplate="%{text}<br>%{x:.3f} ms · %{y:.2f} kHz<extra>%{fullData.name}</extra>"
            ),row=rr+1,col=cc+1)
        frequencies = list(f / 1000) + [m["frequency_khz"] for m in measured
                                      if np.isfinite(m["frequency_khz"])]
        grid.update_yaxes(range=[min(frequencies)-3, max(frequencies)+3],
                          row=rr+1, col=cc+1)
    grid.update_layout(height=1200,title="Trajectoires et mesures sur l’évidence tuned (ms, kHz)",
                       hovermode="closest")
    figs.append(grid)
    html=["<!doctype html><html lang='fr'><meta charset='utf-8'><title>D03</title><h1>D03</h1>",
          f"<p>{len(endpoints)} mesures aux extrémités, {len(df)} sur les profils et {len(errors)} erreurs.</p>",
          "<p>Valeurs manquantes sur les profils</p><ul>"]
    html.extend(f"<li>{metric} · {df[metric].isna().sum()}</li>" for metric in METRICS)
    html.append("</ul>")
    figs.insert(0, figs.pop())
    html.extend(fig.to_html(full_html=False,include_plotlyjs=True if i==0 else False) for i,fig in enumerate(figs))
    (output/"endpoint_report.html").write_text("".join(html)+"</html>",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ["wav_root","annotations","manifest","output"]:
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    run(args.wav_root,args.annotations,args.manifest,args.output)
