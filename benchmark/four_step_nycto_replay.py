"""Replay the Nycto app chain, retaining each detector identity and stage."""
import argparse
import json
import sys
from functools import wraps
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from bat_analysis.fast_modelling import process_reassigned_fast


def replay(wav, app, configs, out):
    sys.path.insert(0, str(app.resolve()))
    from bat_analyser.full_spectrum_bridge import detect_from_repository
    from bat_analyser import ridge_worker

    audio, sr = sf.read(wav, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    root = Path(__file__).resolve().parents[1]
    start = perf_counter()
    detections = detect_from_repository(audio, sr, str(root))
    detect_seconds = perf_counter() - start
    load_model = ridge_worker._load_modelling
    model_one = ridge_worker._model_one
    out.mkdir(parents=True, exist_ok=True)

    for name, config in configs.items():
        stages = {}
        index = None

        @wraps(process_reassigned_fast)
        def instrumented(*args, **kwargs):
            # Charge the same diagnostics to all configurations in this pass.
            curve = process_reassigned_fast(
                *args, **kwargs, ridge_preference_config=config,
                ridge_branch_diagnostics=True,
            )
            diag = kwargs["diagnostics"]
            stage = diag.get("ridge_branch_diagnostics", {})
            dense = None
            if curve is not None:
                chunk_start = max(0, int((args[2] - .0075) * sr)) / sr
                dense = (curve[:, :2] + [chunk_start, 0]).tolist()
            stages[index] = dict(
                dp=stage.get("dp_points_s_hz"), dense=dense,
                events=stage.get("events", []),
                overrides=diag.get("ridge_preference_overrides", []),
            )
            return curve

        def record(audio, sr, i, *args, **kwargs):
            nonlocal index
            index = i + 1
            row = model_one(audio, sr, i, *args, **kwargs)
            stages.setdefault(index, {})["premerge"] = row["points"]
            return row

        ridge_worker._load_modelling = lambda *args, **kwargs: (instrumented, True)
        ridge_worker._model_one = record
        try:
            rows = ridge_worker.model_detected_ridges(
                audio, sr, str(root), detections, 4.0, max_points=12,
                peak_error_khz=.3, parallel=False,
            )
        finally:
            ridge_worker._model_one = model_one

        @wraps(process_reassigned_fast)
        def timed_model(*args, **kwargs):
            return process_reassigned_fast(*args, **kwargs, ridge_preference_config=config)

        ridge_worker._load_modelling = lambda *args, **kwargs: (timed_model, True)
        try:
            start = perf_counter()
            timed_rows = ridge_worker.model_detected_ridges(
                audio, sr, str(root), detections, 4.0, max_points=12,
                peak_error_khz=.3, parallel=False,
            )
            seconds = perf_counter() - start
        finally:
            ridge_worker._load_modelling = load_model
        if rows != timed_rows:
            raise RuntimeError(f"Instrumentation changed the final result for {name}")
        (out / f"{name}.json").write_text(json.dumps(
            dict(rows=rows, stages=stages, model_seconds=seconds,
                 detection_seconds=detect_seconds, config=config),
            allow_nan=False,
        ), encoding="utf-8")
        print(name, len(rows), round(seconds, 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("wav", "app", "configs", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    replay(args.wav, args.app, json.loads(args.configs.read_text()), args.output)


if __name__ == "__main__":
    main()
