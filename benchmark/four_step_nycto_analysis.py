"""Analyze reviewed Nycto divergences and prepare an A02 exchange payload."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from benchmark.ridge_branch_corpus import digest, label_event, ratio
from benchmark.ridge_divergence import divergence_profile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            key for row in rows for key in row
        )))
        writer.writeheader()
        writer.writerows(rows)


def app_curve(points):
    return np.asarray([[p["t_ms"] / 1000, p["f_khz"] * 1000] for p in points])


def exchange_id(name):
    return "baseline" if name == "A_baseline" else name


def profile(manual, curve):
    return divergence_profile(*manual.T, curve, method="peak_backward",
                              backward_options={"relative_horizontal": .4})


def location(data):
    """Prefer V2, then a lower-confidence observed rise from near-agreement."""
    if data is None:
        return None
    if data["onset"]:
        hit = data["onset"]
        return (hit["last_agreement_ms"], hit["time_ms"], hit["onset_auto_time_ms"],
                hit["growth_khz_eq"], "v2_uncertain" if hit["uncertain"] else "v2")
    x, err, hit, slope, auto_slope = [
        np.asarray(data[key], dtype=float) for key in (
            "times_ms", "signed_normal_khz_eq", "matched_times_ms",
            "manual_slope_khz_ms", "auto_slope_khz_ms")
    ]
    options = []
    agreement = None
    crossing = None
    for i, value in enumerate(err):
        if not np.isfinite(value):
            agreement = crossing = None
        elif abs(value) <= .5:
            agreement = i
            crossing = None
        elif value > .5 and agreement is not None:
            if crossing is None:
                crossing = i
            if (value >= 1 and slope[i] <= -1 and abs(auto_slope[i]) < abs(slope[i])
                    and x[i] - x[agreement] <= .5):
                options.append((value - err[agreement], agreement, crossing))
        else:
            agreement = crossing = None
    if not options:
        return None
    gain, left, right = max(options)
    return x[left], x[right], hit[right], gain, "growth_exploratory"


def metric(manual, curve, data, tail_start, base_data):
    if curve is None or data is None:
        return dict(coverage=0., tail_coverage=0.)
    err = np.asarray(data["signed_normal_khz_eq"], dtype=float)
    valid = np.isfinite(err)
    tail = np.asarray(data["times_ms"]) >= tail_start
    baseline = np.asarray(base_data["signed_normal_khz_eq"], dtype=float)
    common = tail & valid & np.isfinite(baseline)
    return dict(
        coverage=float(valid.mean()), tail_coverage=float(valid[tail].mean()),
        normal_mae=float(np.abs(err[valid]).mean()) if valid.any() else None,
        tail_mae=float(np.abs(err[tail & valid]).mean()) if (tail & valid).any() else None,
        paired_tail_gain=float(np.mean(np.abs(baseline[common]) - np.abs(err[common])))
        if common.any() else None,
        paired_tail_count=int(common.sum()),
        start_signed_ms=float((curve[0, 0] - manual[0, 0]) * 1000),
        end_signed_ms=float((curve[-1, 0] - manual[-1, 0]) * 1000),
        start_mae_ms=float(abs(curve[0, 0] - manual[0, 0]) * 1000),
        end_mae_ms=float(abs(curve[-1, 0] - manual[-1, 0]) * 1000),
    )


def event_features(event, ref, start, end):
    candidates = event["candidates"]
    selected = next(c for c in candidates if c["selected"])
    alternatives = [c for c in candidates if c["role"] == "descending"
                    and c["velocity_bins"] > selected["velocity_bins"]]
    if len(selected["points"]) != 4 or not alternatives:
        return None
    descent = max(alternatives, key=lambda c: c["original_score"])
    label, errors, origin_error = label_event(event, ref, start, end)
    choice = label
    if errors is not None and label in {"descending", "continuation", "other"}:
        winner = candidates[int(np.argmin(errors))]
        choice = "selected" if winner is selected else "descent" if winner is descent else "other"
    scale = event["velocity_bin_khz_ms"]
    prior = -event["predicted_velocity_bins"] * scale
    result = dict(time_ms=event["time_s"] * 1000, choice=choice,
                  prior_slope=prior, origin_error=origin_error)
    for key, field in (("p1", "evidence"), ("p2", "contrast"), ("p3", "width_khz_eq")):
        result[key] = ratio(descent[field], selected[field])
        result[key + "_descent_n"] = descent[field + "_n"]
        result[key + "_selected_n"] = selected[field + "_n"]
    for name, candidate in (("descent", descent), ("selected", selected)):
        slopes = -scale * np.array([p["velocity_bins"] for p in candidate["points"]])
        result[f"p4_{name}"] = float(slopes.mean() - prior)
        for key, field in (("p5", "evidence"), ("p6", "contrast"), ("p7", "width_khz_eq")):
            result[f"{key}_{name}"] = ratio(candidate[field], event["seed_profile"][field])
        result[f"p8_{name}"] = float(np.std(slopes))
    return result


def analyse(data, replay, wav, out):
    with (data / "visual_review/decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {int(r["chirp_id"]): r["human_label"] for r in csv.DictReader(stream)}
    with (data / "visual_review/calibrated_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        predictions = {int(r["chirp_id"]): r["outcome"] for r in csv.DictReader(stream)}
    if Counter(labels.values()) != {"positive": 33, "negative": 82}:
        raise ValueError("Unexpected human calibration cohort")
    saved = read_json(data / "v2/comparison_v2.json")
    old_raw = {r["id"]: r for r in saved if r["kind"] == "raw_tracker"}
    baseline = {r["id"]: r for r in saved if r["kind"] == "app_replay"}
    runs = {p.stem: read_json(p) for p in sorted(replay.glob("*.json"))}
    base = runs["A_baseline"]
    base_rows = {r["chirp_id"]: r for r in base["rows"]}
    out.mkdir(parents=True, exist_ok=True)
    wav_id = digest(wav)
    exchange = dict(source=dict(wav_sha256={wav_id: wav_id},
                                reference_sha256=digest(data / "reference_snapshot.json")),
                    configurations=[dict(configuration_id=exchange_id(k), parameters=v["config"])
                                    for k, v in runs.items()], references=[], associations=[])
    locations, features, cases = [], [], []
    # Retain the reviewed baseline detector identity across runs and follow merges.
    for cid, human in labels.items():
        saved_final = baseline[cid]
        auto_id = saved_final["auto_id"]
        final = app_curve(base_rows[auto_id]["points"])
        if not np.allclose(final, saved_final["auto"], rtol=0, atol=1e-7):
            raise ValueError(f"Baseline final track changed for chirp {cid}")
        manual = np.asarray(saved_final["manual"])
        ref = PchipInterpolator(*manual.T)
        original = old_raw.get(cid)
        raw_id = original["candidate_index"] + 1 if original else None
        sources = base_rows[auto_id].get("merged_sources", [auto_id])
        lineage = "same" if raw_id == auto_id else "merged_source" if raw_id in sources else "different"
        if original is None:
            lineage = "missing"
        source = raw_id if raw_id in sources else auto_id
        stage = base["stages"][str(source)]
        dp, dense = (profile(manual, stage.get(key)) for key in ("dp", "dense"))
        premerge = profile(manual, app_curve(stage["premerge"]))
        final_data = profile(manual, final)
        loc_dp, loc_dense, loc_premerge, loc_final = map(location, (dp, dense, premerge, final_data))
        if human == "positive":
            classification = (
                "dp_growth" if loc_dp else "dense_growth" if loc_dense else
                "premerge_growth" if loc_premerge else "final_growth" if loc_final
                else "unlocalized"
            )
            row = dict(chirp_id=cid, prediction=predictions[cid], lineage=lineage,
                       saved_raw_detector=raw_id, detector=source, final_id=auto_id,
                       merged_sources=" ".join(map(str, sources)), first_growth_stage=classification)
            saved_raw_loc = location(profile(manual, original["auto"])) if original else None
            for key, loc in (("saved_raw", saved_raw_loc), ("dp", loc_dp),
                             ("dense", loc_dense), ("premerge", loc_premerge),
                             ("final", loc_final)):
                fields = ("last_agreement_ms", "crossing_ms", "auto_crossing_ms", "growth", "method")
                if loc:
                    row.update({f"{key}_{field}": value for field, value in zip(fields, loc)})
            locations.append(row)
        else:
            row = None
        anchor = loc_dp[2] if loc_dp else None
        available = []
        for event in stage.get("events", []):
            feature = event_features(event, ref, manual[0, 0], manual[-1, 0])
            if feature is not None:
                available.append(feature)
        closest = min(available, key=lambda item: abs(item["time_ms"] - anchor),
                      default=None) if anchor is not None else None
        distance = abs(closest["time_ms"] - anchor) if closest else None
        if row is not None:
            row["nearest_event_distance_ms"] = distance
            row["near_event"] = distance is not None and distance <= .5
        for feature in available:
            features.append(dict(chirp_id=cid, human=human,
                                 near_dp_growth=feature is closest and distance <= .5, **feature))

        tail_start = loc_final[0] if loc_final else manual[-1, 0] * 1000 - .25 * np.ptp(manual[:, 0]) * 1000
        before = metric(manual, final, final_data, tail_start, final_data)
        units = np.array([1000, .001])
        exchange["references"].append(dict(wav_id=wav_id, wav_path=wav.name,
            session_id="Nycto", partition="calibration", manual_id=str(cid),
            manual_points=(manual * units).tolist()))
        for name, run in runs.items():
            rows = {r["chirp_id"]: r for r in run["rows"]}
            resolved = rows[auto_id].get("merged_into") or auto_id
            candidate = rows[resolved]
            curve = app_curve(candidate["points"])
            after = profile(manual, curve)
            metrics = metric(manual, curve, after, tail_start, final_data)
            gain = metrics["paired_tail_gain"]
            changed = not np.array_equal(curve, final)
            new_flag = bool(after["onset"] and not final_data["onset"])
            covered = (metrics["coverage"] >= before["coverage"] - .02
                       and metrics["tail_coverage"] >= before["tail_coverage"] - .02
                       and metrics["end_signed_ms"] >= min(0, before["end_signed_ms"]) - .1)
            if human == "positive":
                status = ("corrected_proxy" if covered and gain is not None and gain >= .5
                          and metrics["tail_mae"] < 1 and not after["onset"]
                          else "coverage_loss" if not covered else "persistent")
            else:
                status = ("new_error_proxy" if new_flag
                          or (gain is not None and gain <= -.5)
                          or (not covered and changed) else "negative_stable")
            cases.append(dict(configuration=name, chirp_id=cid, human=human, status=status,
                              final_id=resolved, tail_start_ms=tail_start,
                              changed=changed, new_v2_flag=new_flag, coverage_preserved=covered,
                              **metrics))
            exchange["associations"].append(dict(wav_id=wav_id, manual_id=str(cid),
                configuration_id=exchange_id(name), auto_id=str(resolved), match_status="matched",
                match_reason="reviewed baseline detector identity; follow merge",
                auto_points=(curve * units).tolist()))
    # A02 requires distinct automatic identities. Resolve merge collisions using the
    # closest reviewed baseline match, leaving the other association explicit.
    for name in runs:
        seen = set()
        for item in sorted((a for a in exchange["associations"]
                            if a["configuration_id"] == exchange_id(name)),
                           key=lambda a: baseline[int(a["manual_id"])]["match_cost"]):
            identity = item["auto_id"]
            if identity in seen:
                item.update(auto_id=None, auto_points=None, match_status="unmatched",
                            match_reason="shared merged trajectory assigned to closest baseline match")
            seen.add(identity)
    summary = []
    for name, run in runs.items():
        rows = [r for r in cases if r["configuration"] == name]
        counts = Counter(r["status"] for r in rows)
        row = dict(configuration=name, changed=sum(r["changed"] for r in rows),
                   corrected=counts["corrected_proxy"], persistent=counts["persistent"],
                   coverage_loss=counts["coverage_loss"], new_error=counts["new_error_proxy"],
                   model_seconds=run["model_seconds"], detection_seconds=run["detection_seconds"])
        for key in ("normal_mae", "tail_mae", "start_mae_ms", "end_mae_ms", "coverage", "tail_coverage"):
            values = [r[key] for r in rows if r[key] is not None]
            row[key] = float(np.mean(values)) if values else None
        for label in ("positive", "negative"):
            for key in ("tail_mae", "tail_coverage", "paired_tail_gain"):
                values = [r[key] for r in rows if r["human"] == label and r[key] is not None]
                row[f"{label}_{key}"] = float(np.mean(values)) if values else None
        summary.append(row)
    for name, rows in (("locations", locations), ("features", features),
                       ("cases", cases), ("summary", summary)):
        write_csv(out / f"{name}.csv", rows)
    (out / "a02_input.json").write_text(json.dumps(exchange, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "replay", "wav", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    analyse(args.data, args.replay, args.wav, args.output)


if __name__ == "__main__":
    main()
