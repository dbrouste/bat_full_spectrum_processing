import numpy as np
import pytest

from benchmark.annotation_harmonics import Config, classify, supported_segment


def synthetic_grid(tracks):
    times = np.arange(21) * .0001
    freqs = np.arange(20000., 150001., 1000.)
    evidence = np.zeros((len(freqs), len(times)))
    for curve, frames in tracks:
        bins = np.abs(freqs[:, None] - curve[None, :]).argmin(axis=0)
        evidence[bins[frames], np.arange(len(times))[frames]] = 1.
    return times, freqs, evidence, evidence * 20


def test_assignments_with_partial_harmonic_and_unannotated_h3():
    h1 = np.linspace(48000., 42000., 21)
    grid = synthetic_grid([(h1, slice(None)), (2*h1, slice(3, 13)),
                           (3*h1, slice(10, 20))])
    times = grid[0]
    rows = classify([("a", times, h1), ("b", times[3:13], 2*h1[3:13])],
                    {"a": grid, "b": grid}, "test.wav")
    assert [row["harmonic_order"] for row in rows] == [1, 2]
    assert rows[0]["harmonic_group_id"] == rows[1]["harmonic_group_id"]
    assert rows[0]["proposals"][1]["annotation_ids"] == []


def test_three_to_two_keeps_absolute_rank_unknown():
    h1 = np.linspace(48000., 42000., 21)
    grid = synthetic_grid([(2*h1, slice(None)), (3*h1, slice(None))])
    times = grid[0]
    rows = classify([("b", times, 2*h1), ("c", times, 3*h1)],
                    {"b": grid, "c": grid}, "test.wav")
    assert all(row["harmonic_order"] is None for row in rows)
    assert rows[0]["relative_3_to_2_peers"] == ["c"]


@pytest.mark.parametrize("kind", ["crossing", "delayed", "out_of_band", "gaps"])
def test_reject_unsupported_tracks(kind):
    h1 = np.linspace(49000., 29000., 21)
    ridge, frames, order = {
        "crossing": (np.linspace(60000., 100000., 21), slice(None), 2),
        "delayed": (2*h1 + 6000., slice(3, None), 2),
        "out_of_band": (np.full(21, 150000.), slice(None), 6),
        "gaps": (2*h1, slice(None, None, 2), 2),
    }[kind]
    grid = synthetic_grid([(ridge, frames)])
    assert supported_segment(grid, (grid[0], h1), order, Config()) is None


def test_multiple_annotated_matches_for_one_order_are_ambiguous():
    h1 = np.linspace(48000., 42000., 21)
    grid = synthetic_grid([(2*h1, slice(None))])
    times = grid[0]
    rows = classify([("a", times, h1), ("b", times, 2*h1),
                     ("c", times, 2*h1 + 500.)],
                    dict.fromkeys("abc", grid), "test.wav")
    assert [row["harmonic_order"] for row in rows] == [1, None, None]
    assert rows[0]["proposals"][0]["annotation_ids"] == ["b", "c"]


def test_wav_export_preserves_existing_annotations(tmp_path, monkeypatch):
    import json

    import soundfile as sf

    from benchmark.annotation_harmonics import main

    sr = 384000
    times = np.arange(sr // 40) / sr
    active = (times >= .008) & (times <= .012)
    audio = np.random.default_rng(12).normal(0, .0001, len(times))
    audio[active] += (.3 * np.sin(2*np.pi*40000*times[active])
                      + .08 * np.sin(2*np.pi*80000*times[active]))
    sf.write(tmp_path / "test.wav", audio, sr, subtype="FLOAT")
    annotations = tmp_path / "annotations.json"
    source = json.dumps({"files": {"test.wav": {"chirps": [
        {"source": "manual", "status": "validated", "chirp_id": name,
         "points": [{"t_ms": t, "f_khz": f} for t in (8, 12)]}
        for name, f in (("h1", 40), ("h2", 80))
    ]}}})
    annotations.write_text(source)
    output = tmp_path / "sidecar.json"
    monkeypatch.setattr("sys.argv", ["annotation_harmonics", str(annotations),
                                    str(tmp_path), str(output)])
    main()
    data = json.loads(output.read_text())
    assert [row["harmonic_order"] for row in data["results"]] == [1, 2]
    assert annotations.read_text() == source
    with pytest.raises(FileExistsError):
        main()
