import json

import numpy as np
import pytest

from bat_analysis.harmonic_cleanup import CleanupConfig, clean_h2_tracks, diagnose_h2
from bat_analysis import reassignment_tracking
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
                                  "brief", "ambiguous", "unrelated"])
def test_no_cut(case):
    parent, child = tracks()
    parents = {1: parent}
    if case in ("strong", "recovery", "brief"):
        child = child[:28]  # 0.35 ms beyond the parent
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
    report = diagnose_h2(child, parents)
    assert report["removed_ms"] == 0
    assert report["proposed_index"] == len(child)-1
    if case == "strong":
        assert report["action"] == "review"
    if case in ("ambiguous", "unrelated"):
        assert report["reason"] == ("ambiguous" if case == "ambiguous" else "unmatched")


def test_hard_limit_includes_boundary_and_rejects_next_point():
    parent, child = tracks()
    for points in (parent, child):
        points[:, 0] += 7624.
    assert diagnose_h2(child[:29], {1: parent})["action"] == "review"
    report = diagnose_h2(child[:30], {1: parent})
    assert report["reason"] == "max_overrun"
    assert report["proposed_end_ms"] == child[28, 0]
    assert report["proposed_end_ms"] == pytest.approx(parent[-1, 0] + .4, abs=1e-9)


@pytest.mark.parametrize("gap", ["none", "brief", "late"])
def test_hard_limit_keeps_last_observation_before_deadline(gap):
    parent, child = tracks()
    child[:, 0] += .01  # No sample at 1.65 ms.
    if gap == "brief":
        child[22, 2] = .1
    elif gap == "late":
        child[-5:, 2] = .1
    cuts = {}
    cleaned = clean_h2_tracks({1: parent, 2: child}, diagnostics=cuts)
    assert cuts[2]["reason"] == "max_overrun"
    np.testing.assert_array_equal(cleaned[2], child[:28])
    np.testing.assert_array_equal(cleaned[1], parent)
    assert diagnose_h2(cleaned[2], {1: parent})["removed_ms"] == 0
    assert diagnose_h2(child, {1: parent}, CleanupConfig(max_overrun_ms=.8))["action"] == "review"


@pytest.fixture
def delayed_tracks():
    t = np.arange(57) * .05
    child = np.column_stack((t, 140-12*t, np.ones(len(t)), np.full(len(t), 25.)))
    parent = child[:37].copy()
    parent[:, 1] /= 2
    child[:9, 1] -= 12  # H2/2 is off by 6 kHz for the first 0.45 ms.
    return parent, child


def test_delayed_match_applies_hard_limit_to_original_points(delayed_tracks):
    parent, child = delayed_tracks
    cuts = {}
    cleaned = clean_h2_tracks({212: parent, 213: child}, diagnostics=cuts)
    assert cuts[213]["match_method"] == "delayed"
    assert cuts[213]["parent_id"] == 212
    assert cuts[213]["reason"] == "max_overrun"
    np.testing.assert_array_equal(cleaned[212], parent)
    np.testing.assert_array_equal(cleaned[213], child[:45])
    assert cleaned[213][-1, 0] == pytest.approx(parent[-1, 0] + .4)


@pytest.mark.parametrize("case", ["late", "short", "weak", "gap", "early_loss", "boundary"])
def test_delayed_match_requires_continuous_support_and_overrun(delayed_tracks, case):
    parent, child = delayed_tracks
    if case == "late":
        child[:18, 1] -= 12
    elif case == "short":
        parent = parent[:22]
    elif case == "weak":
        parent[25, 3] = 3
    elif case == "gap":
        child = np.delete(child, [24, 25], axis=0)
    elif case == "early_loss":
        child[32:, 2] = .1
    elif case == "boundary":
        child = child[:45]
    report = diagnose_h2(child, {1: parent})
    assert report["reason"] == "unmatched"
    assert report["removed_ms"] == 0


@pytest.mark.parametrize("other_method", ["initial", "delayed"])
def test_delayed_match_does_not_override_ambiguity(delayed_tracks, other_method):
    parent, child = delayed_tracks
    other = parent.copy()
    if other_method == "initial":
        other[:9, 1] -= 6
    assert diagnose_h2(child, {2: other})["match_method"] == other_method
    report = diagnose_h2(child, {1: parent, 2: other})
    assert report["reason"] == "ambiguous"
    assert report["removed_ms"] == 0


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


def test_batch_uses_original_tracks_and_requires_unique_parent():
    parent, child = tracks()
    child[20:24, 2] = .1
    before = child.copy()
    later = parent.copy()
    later[:, 0] += 5
    candidates = {2: child, 3: later, 1: parent}
    out = clean_h2_tracks(candidates)
    np.testing.assert_array_equal(child, before)
    np.testing.assert_array_equal(out[2], before[:20])
    np.testing.assert_array_equal(out[1], parent)
    np.testing.assert_array_equal(out[3], later)
    candidates[4] = parent.copy()
    np.testing.assert_array_equal(clean_h2_tracks(candidates)[2], before)


@pytest.mark.parametrize("enabled", [True, False])
def test_grouped_tracking_cleans_by_default_and_preserves_amplitude(monkeypatch, enabled):
    parent, child = tracks()
    child[20:24, 3] = 3

    def track(y, sr, candidate, *, diagnostics, **kwargs):
        if candidate is None:
            return None
        t, f, ev, snr = candidate.T
        diagnostics.update(ridge_evidence=ev.tolist(), ridge_snr_db=snr.tolist())
        return np.column_stack((t/1000, f*1000, np.full(len(t), .41)))

    monkeypatch.setattr(reassignment_tracking, "track_reassigned_candidate", track)
    options = {} if enabled else {"cleanup_h2": False}
    result = reassignment_tracking.track_and_group_candidates(
        None, 384000, [parent, None, child], **options)
    assert result["untracked_candidate_indices"] == [1]
    group, = result["groups"]
    ridge = group.ridges[group.stitched_sources.index((2,))]
    n = 20 if enabled else len(child)
    np.testing.assert_array_equal(ridge[:, 0], child[:n, 0]/1000)
    np.testing.assert_allclose(ridge[:, 2], .41)
    detail = result["tracking_diagnostics"][2]
    assert len(detail["ridge_snr_db"]) == len(detail["ridge_evidence"]) == n
    assert ("h2_cleanup" in detail) == enabled
