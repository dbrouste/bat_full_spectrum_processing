import json

import numpy as np
import pytest

from bat_analysis.harmonic_cleanup import diagnose_h2
from benchmark.harmonic_cleanup import main


def tracks():
    t = np.arange(41) * .05
    h1 = np.column_stack((t, 65-5*t, np.ones(len(t)), np.full(len(t), 25.)))
    h2 = h1[5:].copy()
    h2[:, 1] *= 2
    return h1[:26], h2


def test_long_overrun_after_weak_gap_then_loud_ridge():
    parent, child = tracks()
    child[20:24, 2] = .1
    child[24:, 1] -= 40
    original = child.copy()
    report = diagnose_h2(child, {"a": parent})
    assert report["reason"] == "weak_gap_and_overrun"
    assert report["proposed_index"] == 19
    assert report["removed_ms"] == pytest.approx(.8)
    assert report["error_khz"][21] is None
    np.testing.assert_array_equal(child, original)


def test_divergence_inside_parent():
    parent, child = tracks()
    child[12:, 1] -= 12
    report = diagnose_h2(child[:20], {1: parent})
    assert report["reason"] == "frequency_divergence"
    assert report["proposed_index"] == 11


@pytest.mark.parametrize("case", ["early", "short_overrun", "strong", "recovery",
                                  "brief", "ambiguous", "unrelated", "late_gap"])
def test_no_cut(case):
    parent, child = tracks()
    parents = {1: parent}
    if case == "early":
        child = child[:17]
    elif case == "short_overrun":
        child = child[:24]
        child[-4:, 2] = .1
    elif case == "recovery":
        child[10:15, 3] = 3
    elif case == "brief":
        child[20:22, 2] = .1
    elif case == "ambiguous":
        child[20:24, 2] = .1
        parents[2] = parent.copy()
    elif case == "unrelated":
        child[:, 1] -= 20
    elif case == "late_gap":
        child[-5:, 2] = .1
    report = diagnose_h2(child, parents)
    assert report["removed_ms"] == 0
    assert report["proposed_index"] == len(child)-1
    if case == "strong":
        assert report["action"] == "review"
    if case in ("ambiguous", "unrelated"):
        assert report["reason"] == ("ambiguous" if case == "ambiguous" else "unmatched")


def test_cli_read_only(tmp_path):
    parent, child = tracks()
    child[20:24, 2] = .1
    src = tmp_path/"tracks.json"
    dst = tmp_path/"report.json"
    data = json.dumps({"1": parent.tolist(), "2": child.tolist()})
    src.write_text(data)
    args = [src.as_posix(), "--h2", "2", "--output", dst.as_posix()]
    main(args)
    assert json.loads(dst.read_text())["proposed_points"] == child[:20].tolist()
    with pytest.raises(FileExistsError):
        main(args)
    assert src.read_text() == data


def test_refuse_sparse_or_unordered_input():
    parent, child = tracks()
    with pytest.raises(ValueError):
        diagnose_h2(child[:, :2], {1: parent})
    with pytest.raises(ValueError):
        diagnose_h2(child[::-1], {1: parent})
