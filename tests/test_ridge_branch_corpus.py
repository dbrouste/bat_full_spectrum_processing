from pathlib import Path
import numpy as np
import pytest
from benchmark.ridge_branch_corpus import label_event, load_development


def event():
    def candidate(role, frequency):
        return dict(role=role, points=[dict(time_s=t, freq_hz=f)
            for t, f in zip([.001,.002,.003,.004], frequency)])
    return dict(origin_time_s=0., origin_freq_hz=60000.,
                candidates=[candidate("continuation", [60000]*4),
                            candidate("descending", [59000,58000,57000,56000])])


def test_branch_label_reference_only():
    reference = lambda t: 60000-1e6*np.asarray(t)
    label, errors, origin = label_event(event(),reference,0.,.005)
    assert label == "descending"
    assert errors == [2.5,0.]
    assert origin == 0.
    assert label_event(event(),reference,0.,.003)[0] == "incomplete_reference"
    assert label_event(event(),reference,.0001,.005)[0] == "outside_reference"


def test_holdout_rejected(tmp_path):
    path=tmp_path/"manifest.csv"
    path.write_text("wav_id,cohort,partition\na,development,development\nb,validation,validation\n")
    with pytest.raises(ValueError,match="development-only"):
        load_development(path)
