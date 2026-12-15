"""R05 full trajectory screening, frozen development positive WAVs only."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import subprocess
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import soundfile as sf
from benchmark.ridge_branch_corpus import load_development, verified_path, digest
from benchmark.reassignment_detector_seeds import _manual_annotations, match_candidates
from benchmark.snr_metrics import ReferenceSNR, compare_trajectory
from benchmark.ridge_divergence import divergence_profile
from bat_analysis.detection import detect_candidates_snr_blobs
from bat_analysis.reassignment_tracking import track_reassigned_candidate

CONFIGS={"A_baseline":None}
for label, config in (
    ("B_E80",dict(e_min=.8)),
    ("C_E80_C90",dict(e_min=.8,c_min=.9)),
    ("D_E80_C80_W100",dict(e_min=.8,c_min=.8,w_max=1.)),
):
    for n in (1,2,4):
        CONFIGS[f"{label}_M{n}"]=dict(config,commit_frames=n)



def measure(t,f,reference,curve,snr):
    result=compare_trajectory(reference,t[0],t[-1],curve,snr,
        geometry_mode="square_normals_v1",manual_points=np.column_stack((t,f)))
    if curve is None:
        return dict(tracked=False,within=0.,coverage=0.,normal_error=2.,
                    geom_error=None,start_ms=None,end_ms=None,end_signed_ms=None)
    return dict(tracked=True,within=result["within_geometric_tolerance_fraction"],
        coverage=result["geometric_coverage_fraction"],
        normal_error=result["mean_normalized_error"],
        geom_error=result["mean_geometric_error_khz_eq"],
        start_ms=result["start_error_ms"],end_ms=result["end_error_ms"],
        end_signed_ms=float((curve[-1,0]-t[-1])*1000))


def collect(task):
    root,row,configs=task
    root=Path(root)
    wav=verified_path(root,row["snapshot_wav"],row["wav_sha256"])
    annotation=verified_path(root,row["snapshot_json"],row["json_sha256"])
    manual=_manual_annotations(json.loads(annotation.read_text(encoding="utf-8-sig"))["files"][Path(row["relative_wav"]).name])
    if len(manual)!=int(row["validated_manual"]):
        raise ValueError("Manual count mismatch")
    y,sr=sf.read(wav)
    if y.ndim==2:y=y.mean(axis=1)
    candidates=detect_candidates_snr_blobs(y,sr,slope_filter_mode="adaptive_v4")
    matches=match_candidates(candidates,manual,geometry_mode="square_normals_v1")
    snr=ReferenceSNR.from_audio(y,sr)
    out=[]
    divergence=[]
    for ci,mi in matches:
        chirp,t,f,ref=manual[mi]
        base=track_reassigned_candidate(y,sr,candidates[ci],ridge_preference_config=None)
        base_score=measure(t,f,ref,base,snr)
        base_div=divergence_profile(t,f,base)
        baseline_case=base_div is not None and base_div['onset'] is not None
        for name,config in configs.items():
            if config is None:
                curve,score,overrides=base,base_score,0
            else:
                diag={}
                curve=track_reassigned_candidate(y,sr,candidates[ci],
                    ridge_preference_config=config,diagnostics=diag)
                overrides=len(diag.get("ridge_preference_overrides",[]))
                same=np.array_equal(curve,base)
                score=base_score if same else measure(t,f,ref,curve,snr)
            changed=not np.array_equal(curve,base)
            profile=divergence_profile(t,f,curve) if changed else base_div
            onset=profile["onset"] if profile is not None else None
            if config is None or changed or baseline_case or onset is not None:
                divergence.append(dict(chirp_id=chirp,candidate_index=ci,config=name,
                    manual_points=np.column_stack((t,f)).tolist(),
                    curve=curve[:,:2].tolist() if curve is not None else None,profile=profile))
            out.append(dict(wav_id=row["wav_id"],group=row["session_group"],
                chirp_id=chirp,candidate_index=ci,config=name,changed=changed,
                overrides=overrides,baseline_divergence=baseline_case,
                divergence=onset is not None,
                divergence_time_ms=onset['time_ms'] if onset else None,
                divergence_peak_khz_eq=onset['peak_error_khz_eq'] if onset else None,
                **score))
    return dict(wav_id=row["wav_id"],manual=len(manual),matched=len(matches),rows=out,divergence=divergence)


def summarize(results):
    rows=[r for x in results for r in x["rows"]]
    by=defaultdict(list)
    for r in rows:by[r["config"]].append(r)
    baseline={(r["wav_id"],r["candidate_index"]):r for r in by["A_baseline"]}
    out={}
    for name,rr in by.items():
        delta=np.array([r["within"]-baseline[r["wav_id"],r["candidate_index"]]["within"] for r in rr])
        groups=defaultdict(list)
        for r,d in zip(rr,delta):groups[r["group"]].append(float(d))
        def mean(k):
            v=[r[k] for r in rr if r[k] is not None]
            return float(np.mean(v)) if v else None
        group_means={g:float(np.mean(v)) for g,v in groups.items()}
        paired=[(r,baseline[r["wav_id"],r["candidate_index"]]) for r in rr
                if r["tracked"] and baseline[r["wav_id"],r["candidate_index"]]["tracked"]]
        end_delta=np.array([r["end_ms"]-b["end_ms"] for r,b in paired])
        end_groups=defaultdict(list)
        for (r,b),d in zip(paired,end_delta):
            end_groups[r["group"]].append(float(d))
        geom_delta=np.array([r["geom_error"]-b["geom_error"] for r,b in paired
            if r["geom_error"] is not None and b["geom_error"] is not None])
        out[name]=dict(n=len(rr),tracked=sum(r["tracked"] for r in rr),
            changed=sum(r["changed"] for r in rr),overrides=sum(r["overrides"] for r in rr),
            within=mean("within"),coverage=mean("coverage"),normal_error=mean("normal_error"),
            geom_error=mean("geom_error"),start_ms=mean("start_ms"),end_ms=mean("end_ms"),
            delta_within=float(np.mean(delta)),group_delta=float(np.mean(list(group_means.values()))),
            group_deltas=group_means,
            improved=int(np.sum(delta>1e-9)),degraded=int(np.sum(delta< -1e-9)),
            groups_improved=sum(v>1e-9 for v in group_means.values()),
            groups_degraded=sum(v< -1e-9 for v in group_means.values()),
            end_improved_100us=int(np.sum(end_delta < -.1)),
            end_degraded_100us=int(np.sum(end_delta > .1)),
            end_delta_ms=float(np.mean(end_delta)) if len(end_delta) else None,
            end_group_delta_ms=float(np.mean([np.mean(v) for v in end_groups.values()])) if end_groups else None,
            geom_improved_100hz=int(np.sum(geom_delta < -.1)),
            geom_degraded_100hz=int(np.sum(geom_delta > .1)),
            end_signed_ms=mean("end_signed_ms"),
            end_under_100us=sum(r["end_signed_ms"] < -.1 for r,b in paired),
            end_over_100us=sum(r["end_signed_ms"] > .1 for r,b in paired),
            divergence=sum(r["divergence"] for r in rr),
            baseline_divergence=sum(r["baseline_divergence"] for r in rr),
            divergence_resolved=sum(r["baseline_divergence"] and not r["divergence"] and r["tracked"] and r["coverage"]>=baseline[r["wav_id"],r["candidate_index"]]["coverage"]-.02 for r in rr),
            divergence_new=sum(not r["baseline_divergence"] and r["divergence"] for r in rr),
            divergence_lost_coverage=sum(r["baseline_divergence"] and not r["divergence"] and (not r["tracked"] or r["coverage"]<baseline[r["wav_id"],r["candidate_index"]]["coverage"]-.02) for r in rr))
    return rows,out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--configs",type=Path,help="JSON mapping of configuration names to options")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if digest(a.manifest)!="1c5140c90f2c86eedc2873eb1a1a72d92cd6d5904a1e2f485b315c0f82f3f183":
        raise ValueError("Unexpected frozen development manifest")
    configs = json.loads(a.configs.read_text(encoding="utf-8")) if a.configs else CONFIGS
    pos=[r for r in load_development(a.manifest) if int(r["validated_manual"])>0]
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"protocol.json").write_text(json.dumps(dict(configs=configs,
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        manifest_sha256=digest(a.manifest),metric="square_normals_v1; within SNR tolerance; misses zero",
        n_wavs=len(pos)),indent=2),encoding="utf-8")
    results=[]
    with (a.output/"per_wav.jsonl").open("w",encoding="utf-8") as f, ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(collect,[(str(a.snapshot.resolve()),r,configs) for r in pos]):
            results.append(result)
            f.write(json.dumps(result,allow_nan=False)+"\n");f.flush()
            print(f"{len(results)}/{len(pos)} matched={result['matched']}",flush=True)
    rows,summary=summarize(results)
    with (a.output/"chirps.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (a.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    for name,r in summary.items():
        print(name,{k:round(v,5) if isinstance(v,float) else v for k,v in r.items() if k!="group_deltas"},flush=True)

if __name__=="__main__":
    main()
