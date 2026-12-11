"""Review the reference-only divergence cases and match original R03 events."""
import argparse,csv,html,json
from pathlib import Path
import numpy as np
from benchmark.ridge_divergence import locate_onset


def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def analyze(results, r03):
    lookup={w["wav_id"]:w for w in r03}
    rows=[]
    for w in results:
        original=lookup[w["wav_id"]]
        for base in (d for d in w["divergence"] if d["config"]=="A_baseline" and d["profile"] and d["profile"]["onset"]):
            onset=base["profile"]["onset"]
            auto=onset["onset_auto_time_ms"]
            events=[e for e in original["events"] if e["candidate_index"]==base["candidate_index"]]
            nearest=min(events,key=lambda e:abs(e["origin_time_s"]*1000-auto)) if events and auto is not None else None
            delta=nearest["origin_time_s"]*1000-auto if nearest else None
            row=dict(wav_id=w["wav_id"],wav=original["relative_wav"],group=original["session_group"],
                chirp_id=base["chirp_id"],candidate_index=base["candidate_index"],
                divergence_ms=onset["time_ms"],last_agreement_ms=onset["last_agreement_ms"],
                confirmed_ms=onset["confirmed_ms"],auto_divergence_ms=auto,
                peak_error_khz_eq=onset["peak_error_khz_eq"],nearest_branch_delta_ms=delta,
                nearest_branch_label=nearest["label"] if nearest else None)
            # Evaluate same reference interval regardless of candidate's own flag.
            idx=onset["index"]
            for d in w["divergence"]:
                if d["candidate_index"]!=base["candidate_index"]:continue
                p=d["profile"]
                err=p["signed_normal_khz_eq"][idx:] if p else []
                # Missing normals count separately; no artificial zero error.
                valid=[abs(v) for v in err if v is not None]
                row[d["config"]+"_tail_mae"]=float(np.mean(valid)) if valid else None
                row[d["config"]+"_tail_coverage"]=len(valid)/len(err) if err else 0.
                base_err=base["profile"]["signed_normal_khz_eq"][idx:]
                common=[abs(v)-abs(b) for v,b in zip(err,base_err)
                        if v is not None and b is not None]
                row[d["config"]+"_common_delta"]=float(np.mean(common)) if common else None
                row[d["config"]+"_flag"]=bool(p and p["onset"])
            rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--r05",type=Path,required=True)
    p.add_argument("--r03",type=Path,required=True)
    p.add_argument("--broad",action="store_true")
    a=p.parse_args()
    results=read_jsonl(a.r05/"per_wav.jsonl")
    r03=read_jsonl(a.r03/"events.jsonl")
    if len(results)!=len(r03):raise ValueError("Incomplete replay")
    if a.broad:
        # Sensitivity screen: retain weaker descents and smaller error growth.
        # Reuse the normal profiles, never the labels to change tracking.
        for w in results:
            existing={(d["candidate_index"],d["config"]):d for d in w["divergence"]}
            bases={d["candidate_index"]:d for d in w["divergence"] if d["config"]=="A_baseline"}
            for r in w["rows"]:
                key=(r["candidate_index"],r["config"])
                if key not in existing and not r["changed"]:
                    clone=dict(bases[r["candidate_index"]],config=r["config"])
                    clone["profile"]=dict(clone["profile"]) if clone["profile"] else None
                    w["divergence"].append(clone)
            for d in w["divergence"]:
                q=d["profile"]
                if q is not None:
                    q["onset"]=locate_onset(*(q[k] for k in (
                        "times_ms","signed_normal_khz_eq","matched_times_ms",
                        "manual_slope_khz_ms","auto_slope_khz_ms")),
                        horizontal=3.,descending=1.,near=.5,growth=.5,
                        terminal=1.,relative_horizontal=.6,min_run=3)
    rows=analyze(results,r03)
    if rows:
        with (a.r05/("divergence_cases_broad.csv" if a.broad else "divergence_cases.csv")).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print("baseline cases",len(rows),"WAVs",len({r["wav_id"] for r in rows}),"groups",len({r["group"] for r in rows}))
    if not rows:return
    print("nearest branch",sum(r["nearest_branch_delta_ms"] is not None for r in rows),
          "within 0.5 ms",sum(r["nearest_branch_delta_ms"] is not None and abs(r["nearest_branch_delta_ms"])<=.5 for r in rows))
    print("baseline peak median",np.median([r["peak_error_khz_eq"] for r in rows]))
    print("flags by config", {name:sum(bool(d["profile"] and d["profile"] and d["profile"]["onset"])
         for w in results for d in w["divergence"] if d["config"]==name)
         for name in sorted({d["config"] for w in results for d in w["divergence"]})})
    for key in rows[0]:
        if not key.endswith("_tail_mae"):continue
        name=key[:-9]
        valid=[r for r in rows if r[key] is not None and r["A_baseline_tail_mae"] is not None]
        delta=[r[key]-r["A_baseline_tail_mae"] for r in valid]
        print(name,"tail MAE",round(float(np.mean([r[key] for r in valid])),4),
              "delta",round(float(np.mean(delta)),4),"improved >.1",sum(v<-.1 for v in delta),
              "degraded >.1",sum(v>.1 for v in delta),
              "coverage",round(float(np.mean([r[name+"_tail_coverage"] for r in rows])),4),
              "common delta",round(float(np.mean([r[name+"_common_delta"] for r in rows
                  if r[name+"_common_delta"] is not None])),4))
    # Self-contained visual review, one figure per case.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO
    import base64
    lookup={w["wav_id"]:w for w in results}
    figures=[]
    for row in rows:
        w=lookup[row["wav_id"]]
        items=[d for d in w["divergence"] if d["candidate_index"]==row["candidate_index"]]
        base=next(d for d in items if d["config"]=="A_baseline")
        origin=base["manual_points"][0][0]*1000
        fig,(ax,err)=plt.subplots(2,1,figsize=(10,5.2),sharex=True)
        mt,mf=np.array(base["manual_points"]).T
        ax.plot(mt*1000-origin,mf/1000,"k.-",label="Manual")
        for item in items:
            name=item["config"]
            if name not in ("A_baseline","B_E80_M1","B_E80_M2","B_E80_M4","C_E80_C90_M4"):continue
            if item["curve"] is not None:
                t,f=np.array(item["curve"]).T
                ax.plot(t*1000-origin,f/1000,label=name,alpha=.85)
            if item["profile"]:
                pp=item["profile"]
                err.plot(np.array(pp["times_ms"])-origin,
                         [np.nan if v is None else v for v in pp["signed_normal_khz_eq"]],label=name)
        for axis in (ax,err):
            axis.axvline(row["divergence_ms"]-origin,color="red",ls="--")
            if row["last_agreement_ms"] is not None:
                axis.axvspan(row["last_agreement_ms"]-origin,row["confirmed_ms"]-origin,color="red",alpha=.08)
            axis.grid(alpha=.25)
        err.axhline(0,color="black",lw=.6)
        ax.set_ylabel("Frequency (kHz)")
        err.set_ylabel("Signed normal (kHz eq)")
        err.set_xlabel("Time relative to manual start (ms)")
        ax.legend(fontsize=7,ncol=3)
        fig.tight_layout()
        buf=BytesIO();fig.savefig(buf,format="png",dpi=110);plt.close(fig)
        title=html.escape(f'{row["wav"]} | chirp {row["chirp_id"]} | peak {row["peak_error_khz_eq"]:.2f} kHz eq')
        figures.append(f'<section><h2>{title}</h2><img loading="lazy" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></section>')
    (a.r05/("divergence_review_broad.html" if a.broad else "divergence_review.html")).write_text(
        '<!doctype html><meta charset="utf-8"><title>R05 divergence review</title><style>body{font:16px sans-serif;max-width:1150px;margin:30px auto}img{max-width:100%}section{border-top:1px solid #ddd}h2{font-size:17px}</style><h1>R05 - descending manual vs horizontal auto</h1><p>Red dashed line: first threshold crossing; shaded area: last agreement to confirmed mismatch. Missing normal intersections remain gaps. Local time is relative to manual start.</p>'+"".join(figures),encoding="utf-8")


if __name__=="__main__":
    main()
