"""Preview A03 enrichment, or write an enriched copy of annotation JSON."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from benchmark.manual_annotations import validated_manual_chirps


def enrich(source, report):
    if report.get("schema_version") != 1:
        raise ValueError("unsupported A03 report version")
    digest = hashlib.sha256(source).hexdigest()
    if report["provenance"]["annotations_sha256"] != digest:
        raise ValueError("A03 report belongs to another annotation revision")

    document = json.loads(source)
    annotations = {}
    for wav, record in document["files"].items():
        for chirp in validated_manual_chirps(record):
            key = (wav, chirp["chirp_id"])
            if key in annotations:
                raise ValueError(f"duplicate annotation: {key}")
            annotations[key] = chirp

    counts = dict(added=0, updated=0, unchanged=0, preserved=0)
    seen = set()
    for result in report["results"]:
        key = (result["wav"], result["chirp_id"])
        if key in seen or key not in annotations:
            raise ValueError(f"duplicate or unmatched A03 result: {key}")
        seen.add(key)
        chirp = annotations[key]
        current = chirp.get("harmonic")
        if "harmonic" in chirp and (
                not isinstance(current, dict) or current.get("status") != "proposed"
                or current.get("source") != "a03"):
            counts["preserved"] += 1
            continue
        proposed = deepcopy({field: value for field, value in result.items()
                             if field not in {"wav", "chirp_id"}})
        proposed.update(status="proposed", source="a03")
        if current == proposed:
            counts["unchanged"] += 1
            continue
        counts["added" if current is None else "updated"] += 1
        chirp["harmonic"] = proposed
    return document, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document, counts = enrich(
        args.annotations.read_bytes(),
        json.loads(args.report.read_bytes()),
    )
    if args.output is not None:
        payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
