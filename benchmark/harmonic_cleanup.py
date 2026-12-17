"""Run H2 diagnostics on dense automatic tracks keyed by ID, for one WAV."""
import argparse
import json
from pathlib import Path

from bat_analysis.harmonic_cleanup import diagnose_h2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, help="JSON {id: [[ms, kHz, evidence, SNR_dB], ...]}")
    parser.add_argument("--h2", required=True, help="candidate track ID")
    parser.add_argument("--output", type=Path, required=True, help="new diagnostic JSON")
    args = parser.parse_args(argv)
    tracks = json.loads(args.tracks.read_bytes())
    if args.h2 not in tracks:
        parser.error("unknown H2 candidate")
    child = tracks.pop(args.h2)
    report = diagnose_h2(child, tracks)
    report.update(h2_id=args.h2, proposed_points=child[:report["proposed_index"]+1])
    payload = json.dumps(report, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(payload + "\n")
    print(report["action"], report["reason"], report["proposed_end_ms"], "ms")


if __name__ == "__main__":
    main()
