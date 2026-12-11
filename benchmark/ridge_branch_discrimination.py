"""R04 descriptive discrimination, grouped development-only cross-validation.

Requires scikit-learn for metrics and fixed exploratory logistic fits.
Never reads audio or held-out annotations; never changes tracking.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler


FEATURES = ("evidence", "contrast", "width", "continuation_contrast",
            "continuation_width", "slope")


def positive_ratio(a, b):
    return a / b if a is not None and b is not None and a > 0 and b > 0 else np.nan


def pair_rows(wavs, margin=.5, max_error=3.):
    """One candidate pair per event, selected using original DP, not labels."""
    rows = []
    for w in wavs:
        for e in w["events"]:
            err = e["manual_errors_khz"]
            origin = e["origin_error_khz"]
            if err is None or origin is None or origin > max_error:
                continue
            c = e["candidates"]
            p = next(i for i,x in enumerate(c) if x["role"]=="continuation")
            d = max((i for i,x in enumerate(c) if x["role"]=="descending"),
                    key=lambda i:c[i]["original_score"])
            best, second = np.argsort(err)[:2]
            if err[best] > max_error or err[second]-err[best] < margin or best not in (d,p):
                continue
            a,b = c[d],c[p]
            pt = a["points"][0]
            dt_ms = (pt["time_s"]-e["origin_time_s"])*1000
            # Descending candidate starts at a positive downward bin velocity.
            bin_khz = (e["origin_freq_hz"]-pt["freq_hz"])/1000/pt["velocity_bins"]
            slope = abs(e["predicted_velocity_bins"]*bin_khz/dt_ms)
            rows.append(dict(group=w["session_group"], wav=w["wav_id"],
                chirp=str(w["wav_id"])+":"+str(e["chirp_id"]), time=e["time_s"],
                y=int(best==d), dp_d=int(a["selected"]), dp_p=int(b["selected"]),
                dp_correct=int(c[best]["selected"]),
                evidence=positive_ratio(a["evidence"],b["evidence"]),
                contrast=positive_ratio(a["contrast"],b["contrast"]),
                width=positive_ratio(b["width_khz_eq"],a["width_khz_eq"]),
                continuation_contrast=b["contrast"] if b["contrast"] is not None else np.nan,
                continuation_width=b["width_khz_eq"] if b["width_khz_eq"] is not None else np.nan,
                slope=slope, manual_slope=abs(e["manual_slope_khz_ms"]),
                contrast_full=int(a["contrast_n"]==b["contrast_n"]==4),
                width_full=int(a["width_khz_eq_n"]==b["width_khz_eq_n"]==4)))
    return rows


def weights(rows):
    """Equal total weight per chirp, then equal total weight per session group."""
    n = Counter((r["group"],r["chirp"]) for r in rows)
    g = Counter(group for group,chirp in n)
    return np.array([1/n[r["group"],r["chirp"]]/g[r["group"]] for r in rows])


def counts(rows):
    return dict(n=len(rows), descending=sum(r["y"] for r in rows),
                continuation=sum(not r["y"] for r in rows),
                chirps=len({r["chirp"] for r in rows}),
                positive_chirps=len({r["chirp"] for r in rows if r["y"]}),
                groups=len({r["group"] for r in rows}),
                positive_groups=len({r["group"] for r in rows if r["y"]}))


def metrics(rows, pred):
    y=np.array([r["y"] for r in rows])
    if len(set(y))<2:
        return None
    w=weights(rows)
    return dict(auc=float(roc_auc_score(y,pred)),
                grouped_auc=float(roc_auc_score(y,pred,sample_weight=w)),
                ap=float(average_precision_score(y,pred)),
                grouped_ap=float(average_precision_score(y,pred,sample_weight=w)),
                prevalence=float(np.average(y,weights=w)))


def descriptives(rows):
    out={}
    for name in FEATURES:
        a=np.array([r[name] for r in rows])
        valid=np.isfinite(a)
        rec=dict(counts=counts([r for r,v in zip(rows,valid) if v]))
        for label in (0,1):
            vals=np.array([r[name] for r in rows if r["y"]==label and np.isfinite(r[name])])
            rec[str(label)]=dict(n=len(vals),quantiles=np.percentile(vals,[25,50,75]).tolist()
                                    if len(vals) else None)
        rec["metrics"]=metrics([r for r,v in zip(rows,valid) if v],a[valid])
        out[name]=rec
    return out


def matrix(rows, names):
    a=np.array([[r[n] for n in names] for r in rows],dtype=float)
    # log ratios; log1p slope, contrast and width levels to limit skew
    for i,n in enumerate(names):
        if n in ("evidence","contrast","width"):
            a[:,i]=np.log(np.maximum(a[:,i],1e-8))
        else:
            a[:,i]=np.log1p(a[:,i])
    return a


def cv(rows, names, impute=False):
    """Fixed L2 logistic, leave one session group out, preprocessing train-only."""
    if not rows:
        return None
    x=matrix(rows,names)
    y=np.array([r["y"] for r in rows])
    groups=np.array([r["group"] for r in rows])
    pred=np.full(len(rows),np.nan)
    folds=[]
    for group in sorted(set(groups)):
        train=groups!=group
        test=~train
        if len(set(y[train]))<2:
            continue
        a,b=x[train].copy(),x[test].copy()
        if impute:
            ma,mb=~np.isfinite(a),~np.isfinite(b)
            med=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any()
                          else 0. for col in a.T])
            a=np.column_stack((np.where(ma,med,a),ma.astype(float)))
            b=np.column_stack((np.where(mb,med,b),mb.astype(float)))
        elif not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Nonfinite complete-case features")
        tr=[r for r,v in zip(rows,train) if v]
        wt=weights(tr)
        # Normalize to mean one; balance classes inside training only.
        wt=wt/wt.mean()
        for k in (0,1):
            mask=y[train]==k
            wt[mask]*=len(wt)/(2*wt[mask].sum())
        scale=StandardScaler().fit(a,sample_weight=wt)
        model=LogisticRegression(C=1.,max_iter=2000).fit(scale.transform(a),y[train],
                                                        sample_weight=wt)
        pred[test]=model.predict_proba(scale.transform(b))[:,1]
        foldrows=[r for r,v in zip(rows,test) if v]
        folds.append(dict(group=str(group),counts=counts(foldrows),
                          metrics=metrics(foldrows,pred[test])))
    ok=np.isfinite(pred)
    validrows=[r for r,v in zip(rows,ok) if v]
    both=[f["metrics"]["auc"] for f in folds if f["metrics"] is not None]
    return dict(counts=counts(validrows),metrics=metrics(validrows,pred[ok]),
                mean_within_group_auc=float(np.mean(both)) if both else None,
                groups_with_both_classes=len(both), folds=folds)


def analyze(rows):
    complete=[r for r in rows if all(np.isfinite(r[n]) for n in ("evidence","contrast","width"))]
    strict=[r for r in complete if r["contrast_full"] and r["width_full"]]
    models={"E":("evidence",),"C":("contrast",),"W":("width",),
            "E+C":("evidence","contrast"),"E+W":("evidence","width"),
            "E+C+W":("evidence","contrast","width"),
            "E+C+W+slope":("evidence","contrast","width","slope"),
            "E+C+W+Pcontrast":("evidence","contrast","width","continuation_contrast")}
    def model_set(rr,impute=False):
        return {k:cv(rr,v,impute) for k,v in models.items()}
    # Restrict descriptive fixed rules to comparable populations.
    return dict(counts=counts(rows), complete=counts(complete), strict=counts(strict),
                dp_correct=sum(r["dp_correct"] for r in rows),
                dp_descending_true=sum(r["dp_d"] and r["y"] for r in rows),
                dp_descending_false=sum(r["dp_d"] and not r["y"] for r in rows),
                descriptive=descriptives(rows),
                complete_descriptive=descriptives(complete),
                complete_models=model_set(complete), missing_models=model_set(rows,True))


def sensitivity_report(wavs):
    out={}
    for margin in (.25,.5,1.):
        rows=pair_rows(wavs,margin=margin)
        hard=[r for r in rows if .8<=r["evidence"]<=1.25]
        out[str(margin)]=dict(counts=counts(rows),hard=counts(hard),
            hard_models={name:cv(hard,features,True) for name,features in
                (("E",("evidence",)),("E+C",("evidence","contrast")),
                 ("E+C+W",("evidence","contrast","width")))})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r03",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    protocol=json.loads((a.r03/"protocol.json").read_text(encoding="utf-8"))
    # Pin the actual R03 development manifest; avoid accidentally consuming a holdout.
    if protocol["manifest_sha256"]!="1c5140c90f2c86eedc2873eb1a1a72d92cd6d5904a1e2f485b315c0f82f3f183":
        raise ValueError("Unexpected R03 development cohort")
    source=a.r03/"events.jsonl"
    with source.open(encoding="utf-8") as f:
        wavs=[json.loads(l) for l in f]
    if len(wavs)!=protocol["positive_wavs"]:
        raise ValueError("Incomplete R03 source")
    rows=pair_rows(wavs)
    hard=[r for r in rows if .8<=r["evidence"]<=1.25]
    high=[r for r in rows if r["evidence"]>=.8]
    dp_p=[r for r in hard if r["dp_p"]]
    bands={"0-5":[r for r in hard if r["slope"]<5],
           "5-15":[r for r in hard if 5<=r["slope"]<15],
           "15+":[r for r in hard if r["slope"]>=15]}
    result=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                protocol=dict(hard_evidence=[.8,1.25], label_margin_khz=.5,
                              max_error_khz=3., grouped="session_group; train-only scaling",
                              model="fixed balanced L2 logistic C=1, exploratory only"),
                all=analyze(rows),hard=analyze(hard),high=analyze(high),
                hard_dp_continuation=analyze(dp_p),
                slope_bands={k:dict(counts=counts(v),descriptive=descriptives(v)) for k,v in bands.items()},
                strict_hard=analyze([r for r in hard if r["contrast_full"] and r["width_full"]]),
                sensitivity=sensitivity_report(wavs))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    with (a.output/"pairs.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for key in ("all","hard","high","hard_dp_continuation"):
        r=result[key]
        print(key,r["counts"],"complete",r["complete"])
        print("descriptive grouped AUC", {k:round(v["metrics"]["grouped_auc"],3) if v["metrics"] else None for k,v in r["descriptive"].items()})
        print("complete CV", {k:round(v["metrics"]["grouped_auc"],3) if v and v["metrics"] else None for k,v in r["complete_models"].items()})
        print("missing CV", {k:round(v["metrics"]["grouped_auc"],3) if v and v["metrics"] else None for k,v in r["missing_models"].items()})
    print("slope", {k:v["counts"] for k,v in result["slope_bands"].items()})
    print("strict hard",result["strict_hard"]["counts"])
    print("strict hard CV",{k:round(v["metrics"]["grouped_auc"],3) if v and v["metrics"] else None
        for k,v in result["strict_hard"]["complete_models"].items()})
    for margin, value in result["sensitivity"].items():
        print("sensitivity",margin,value["hard"],
              {k:round(v["metrics"]["grouped_auc"],3) if v and v["metrics"] else None
               for k,v in value["hard_models"].items()})


if __name__=="__main__":
    main()
