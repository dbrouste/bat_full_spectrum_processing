"""R03: collect branch comparisons on the frozen development cohort only."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import soundfile as sf
from bat_analysis.detection import detect_candidates_snr_blobs
from bat_analysis.reassignment_tracking import track_reassigned_candidate
from benchmark.reassignment_detector_seeds import _manual_annotations, match_candidates


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_path(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or digest(path) != expected:
        raise ValueError("Snapshot fingerprint mismatch: " + str(path))
    return path


def load_development(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r["cohort"] != "development" or r["partition"] != "development"
                       for r in rows):
        raise ValueError("Only a frozen development-only manifest is accepted")
    if len({r["wav_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate WAV identifiers")
    return rows


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def label_event(event, reference, start, end):
    """Independent labels from common candidate times, never extrapolate."""
    origin = event["origin_time_s"]
    if not start <= origin <= end:
        return "outside_reference", None, None
    origin_error = abs(event["origin_freq_hz"] - float(reference(origin))) / 1000
    if origin_error > 3:
        return "origin_off_reference", None, origin_error
    candidates = event["candidates"]
    times = np.array([p["time_s"] for p in candidates[0]["points"]])
    if len(times) != 4 or times[-1] > end or times[0] < start:
        return "incomplete_reference", None, origin_error
    errors = []
    for candidate in candidates:
        ct = np.array([p["time_s"] for p in candidate["points"]])
        if not np.array_equal(ct, times):
            raise ValueError("Candidate time grids differ")
        f = np.array([p["freq_hz"] for p in candidate["points"]])
        errors.append(float(np.mean(abs(f - reference(times))) / 1000))
    order = np.argsort(errors)
    best, second = order[:2]
    if errors[best] > 3:
        return "all_off_reference", errors, origin_error
    if errors[second] - errors[best] < .5:
        return "ambiguous", errors, origin_error
    return candidates[best]["role"], errors, origin_error


def collect_one(task):
    root, row = task
    root = Path(root)
    wav = verified_path(root, row["snapshot_wav"], row["wav_sha256"])
    annotation = verified_path(root, row["snapshot_json"], row["json_sha256"])
    record = json.loads(annotation.read_text(encoding="utf-8-sig"))["files"][Path(row["relative_wav"]).name]
    manual = _manual_annotations(record)
    if len(manual) != int(row["validated_manual"]):
        raise ValueError("Reference count mismatch: " + row["relative_wav"])
    y, sr = sf.read(wav)
    if y.ndim == 2:
        y = y.mean(axis=1)
    detected = detect_candidates_snr_blobs(y, sr, slope_filter_mode="adaptive_v4")
    matches = match_candidates(detected, manual, geometry_mode="square_normals_v1")
    result = dict(wav_id=row["wav_id"], session=row["session"],
                  session_group=row["session_group"], relative_wav=row["relative_wav"],
                  manual=len(manual), detected=len(detected), matched=len(matches),
                  tracked=0, events=[], tracking_errors=[])
    for ci, mi in matches:
        chirp_id, t, f, reference = manual[mi]
        diag = {}
        try:
            curve = track_reassigned_candidate(y, sr, detected[ci], diagnostics=diag,
                                              ridge_preference_config=None,
                                               ridge_branch_diagnostics=True)
        except Exception as exc:
            result["tracking_errors"].append(dict(candidate_index=ci, error=repr(exc)))
            continue
        result["tracked"] += int(curve is not None)
        for event in diag.get("ridge_branch_diagnostics", {}).get("events", []):
            label, errors, origin_error = label_event(event, reference, t[0], t[-1])
            event.update(chirp_id=chirp_id, candidate_index=ci, label=label,
                         manual_errors_khz=errors, origin_error_khz=origin_error,
                         manual_end_s=float(t[-1]),
                         manual_slope_khz_ms=float((f[-1]-f[0])/(t[-1]-t[0])/1e6))
            result["events"].append(event)
    return result


def summarize(results, output):
    rows = []
    labels = Counter()
    winners = Counter()
    for wav in results:
        for ei, event in enumerate(wav["events"]):
            labels[event["label"]] += 1
            candidates = event["candidates"]
            ref = next(c for c in candidates if c["role"] == "continuation")
            errors = event["manual_errors_khz"]
            if event["label"] in {"continuation", "descending", "other"}:
                best = int(np.argmin(errors))
                winners["labeled"] += 1
                winners["dp_correct"] += int(candidates[best]["selected"])
            for i, c in enumerate(candidates):
                rows.append(dict(
                    wav_id=wav["wav_id"], session=wav["session"], session_group=wav["session_group"],
                    relative_wav=wav["relative_wav"], chirp_id=event["chirp_id"],
                    candidate_index=event["candidate_index"], event_index=ei, time_s=event["time_s"],
                    label=event["label"], role=c["role"], selected=c["selected"],
                    manual_error_khz=None if errors is None else errors[i],
                    origin_error_khz=event["origin_error_khz"],
                    manual_slope_khz_ms=event["manual_slope_khz_ms"],
                    original_score=c["original_score"], evidence=c["evidence"],
                    contrast=c["contrast"], width_khz_eq=c["width_khz_eq"],
                    evidence_n=c["evidence_n"], contrast_n=c["contrast_n"],
                    width_khz_eq_n=c["width_khz_eq_n"],
                    evidence_ratio=ratio(c["evidence"],ref["evidence"]),
                    contrast_ratio=ratio(c["contrast"],ref["contrast"]),
                    inverse_width_ratio=ratio(ref["width_khz_eq"],c["width_khz_eq"]),
                ))
    if rows:
        with (output/"branch_candidates.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {key:sum(r[key] for r in results) for key in ("manual","detected","matched","tracked")}
    summary.update(wavs=len(results), events=sum(labels.values()), labels=dict(labels),
                   winners=dict(winners), candidate_rows=len(rows),
                   tracking_errors=sum(len(r["tracking_errors"]) for r in results))
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = load_development(args.manifest)
    positive = [r for r in rows if int(r["validated_manual"]) > 0]
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(manifest_sha256=digest(args.manifest), snapshot=str(args.snapshot),
                    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    cohort_wavs=len(rows), positive_wavs=len(positive),
                    excluded_negative_wavs=len(rows)-len(positive), workers=args.workers,
                    labels=dict(origin_max_khz=3, best_max_mean_khz=3, winner_margin_khz=.5,
                                horizon=4, metric="vertical frequency error at equal times"))
    (args.output/"protocol.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    results=[]
    with (args.output/"events.jsonl").open("w",encoding="utf-8") as stream:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(collect_one, [(str(args.snapshot.resolve()),r) for r in positive]):
                results.append(result)
                stream.write(json.dumps(result,allow_nan=False)+"\n")
                stream.flush()
                print(f"{len(results)}/{len(positive)} {result['relative_wav']} "
                      f"matches={result['matched']} events={len(result['events'])}",flush=True)
    print(json.dumps(summarize(results,args.output),indent=2),flush=True)


if __name__ == "__main__":
    main()
