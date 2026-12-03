"""Propose harmonics for validated manual annotations using Evidence tuned."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmark.endpoint_statistics import evidence_map
from benchmark.harmonic_annotations import _valid_chirps
from benchmark.manual_annotations import validated_manual_chirps


@dataclass(frozen=True)
class Config:
    tolerance_hz: float = 2500.
    min_duration_s: float = .00025
    min_frames: int = 4
    min_snr_db: float = 10.
    min_evidence: float = .25


def supported_segment(grid, parent, order, config, target=None):
    """Find the longest uninterrupted run of supported same-time ridge bins."""
    times, freqs, evidence, snr = grid
    if len(times) < config.min_frames or not len(freqs):
        return None
    pt, pf = parent
    expected = order * np.interp(times, pt, pf)
    active = (times >= pt[0]) & (times <= pt[-1])
    active &= (expected >= freqs[0]) & (expected <= freqs[-1])
    allowed = np.abs(freqs[:, None] - expected) <= config.tolerance_hz
    if target is not None:
        tt, tf = target
        observed = np.interp(times, tt, tf)
        active &= (times >= tt[0]) & (times <= tt[-1])
        active &= np.abs(observed - expected) <= config.tolerance_hz
        allowed &= np.abs(freqs[:, None] - observed) <= config.tolerance_hz
    allowed &= snr >= config.min_snr_db
    allowed &= evidence >= config.min_evidence
    scores = np.where(allowed, evidence, -np.inf)
    frames = np.flatnonzero(active & np.any(allowed, axis=0))
    runs = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    best = max(runs, key=len)
    if len(best) < config.min_frames:
        return None
    duration = times[best[-1]] - times[best[0]]
    if duration < config.min_duration_s:
        return None
    peaks = freqs[np.argmax(scores[:, best], axis=0)]
    return {
        "start_s": float(times[best[0]]),
        "end_s": float(times[best[-1]]),
        "duration_s": float(duration),
        "frames": len(best),
        "median_error_hz": float(np.median(np.abs(peaks - expected[best]))),
    }


def classify(chirps, grids, wav, config=Config()):
    """Build a per-WAV sidecar from seconds/Hz curves and per-parent grids."""
    curves = {cid: (t, f) for cid, t, f in chirps}
    if len(curves) != len(chirps) or any(cid is None for cid in curves):
        raise ValueError(f"missing or duplicate chirp identity in {wav}")
    proposals = {cid: [] for cid in curves}
    incoming = {cid: [] for cid in curves}
    for cid, parent in curves.items():
        grid = grids[cid]
        for order in (2, 3):
            segment = supported_segment(grid, parent, order, config)
            if segment is None:
                continue
            matches = []
            for hid, target in curves.items():
                if hid == cid:
                    continue
                support = supported_segment(grid, parent, order, config, target)
                if support:
                    matches.append(hid)
                    incoming[hid].append((cid, order, support))
            proposals[cid].append(dict(order=order, annotation_ids=matches, **segment))

    # A 3:2 relation alone leaves both absolute orders unresolved.
    relative_pairs = {cid: [] for cid in curves}
    for cid, (times, freqs) in curves.items():
        if incoming[cid] or proposals[cid]:
            continue
        for hid, target in curves.items():
            if hid == cid or incoming[hid] or proposals[hid]:
                continue
            support = supported_segment(
                grids[cid], (times, freqs), 1.5, config, target)
            if support and supported_segment(grids[cid], (times, freqs), 1, config):
                relative_pairs[cid].append(hid)
                relative_pairs[hid].append(cid)

    rows = []
    for cid in curves:
        parents = incoming[cid]
        unique = len(parents) == 1
        if unique:
            parent, order, support = parents[0]
            unique = (not incoming[parent] and not proposals[cid]
                      and any(p["order"] == order and p["annotation_ids"] == [cid]
                              for p in proposals[parent]))
        group, rank, visible, confidence = None, None, "unknown", "unknown"
        if unique:
            group, rank, visible, confidence = parent, order, "yes", "candidate"
            reason = "same_time_annotated_ridge"
        elif parents or relative_pairs[cid]:
            reason = "ambiguous_association_or_order"
        elif proposals[cid]:
            group, rank, visible, confidence = cid, 1, "yes", "candidate"
            reason = "supported_integer_multiple"
        else:
            reason = "no_supported_harmonic"
        group_id = None
        if group is not None:
            key = json.dumps([wav, group], ensure_ascii=False).encode()
            group_id = hashlib.sha256(key).hexdigest()
        rows.append({
            "wav": wav, "chirp_id": cid, "harmonic_group_id": group_id,
            "harmonic_order": rank, "fundamental_visible": visible,
            "nature": "fundamental" if rank == 1 else "harmonic" if rank else "unknown",
            "harmonic_confidence": confidence, "reason": reason,
            "has_harmonic_proposals": bool(proposals[cid]),
            "proposals": proposals[cid], "relative_3_to_2_peers": relative_pairs[cid],
            "candidate_parents": [
                dict(chirp_id=pid, order=n, **fit) for pid, n, fit in parents
            ],
        })
    return rows


def evaluate(annotation_path, wav_dir, config=Config()):
    source = annotation_path.read_bytes()
    rows, issues = [], []
    for name, record in sorted(json.loads(source)["files"].items()):
        references = validated_manual_chirps(record)
        if not references:
            continue
        wav = (wav_dir / name).resolve()
        if not wav.is_relative_to(wav_dir.resolve()) or not wav.is_file():
            issues.append({"wav": name, "reason": "missing_or_outside_root"})
            continue
        chirps = _valid_chirps(record)
        if len(chirps) != len(references):
            raise ValueError(f"invalid trajectory in {name}")
        y, sr = sf.read(wav, always_2d=True)
        mono = y.mean(axis=1)
        grids = {cid: evidence_map(mono, sr, t) if sr > 40000 and len(mono) >= 512
                 else (np.empty(0), np.empty(0), np.empty((0, 0)), np.empty((0, 0)))
                 for cid, t, _ in chirps}
        rows.extend(classify(chirps, grids, name, config))
    return {
        "schema_version": 1,
        "provenance": {"method": "evidence_tuned", "config": asdict(config),
                       "annotations_sha256": hashlib.sha256(source).hexdigest()},
        "results": rows, "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("output must be a new JSON file")
    result = evaluate(args.annotations, args.wav_dir)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
