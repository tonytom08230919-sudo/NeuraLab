"""Analytic cases with sign reversals, different clean predictions and right censoring."""

import csv

import numpy as np
import pytest

from examples.replot import verify_crossings
from neuralab.crossings import PAIR_GROUPS, pair_mask, paired_counts, selected_rates, with_crossings
from neuralab.engine.export import export_values
from neuralab.engine.inspection import inspect
from neuralab.engine.portable import restore_arrays
from neuralab.ui.response import event_at


@pytest.fixture
def legacy():
    clean = np.array([[0, 1, 0], [0, 0, 0]], dtype=np.int16)
    # Each of the six disjoint pairs appears exactly once in row-major order.
    times = np.array([[1, 3, 2, 1, -1, -1], [2, 1, 2, -1, 2, -1]]).reshape(2, 3, 2)
    flip = (times >= 0) & (np.arange(4)[:, None, None, None] >= times)
    flip[2, 0, 0, 0] = False  # 0 -> 1 -> 0 -> 1
    flip[3, 1, 2, 0] = False
    noisy = clean[None, :, :, None] ^ flip.astype(np.int16)
    noisy[3, 0, 1, 1] = 2  # changed again, but still differs from the clean class
    return {
        "kind": "response",
        "rows": np.array([7, 19, 61]),
        "radii": [0.0, 0.05, 0.2, 0.6],
        "ranks": [2, 8],
        "base_index": 1,
        "clean_pred": clean,
        "noisy_pred": noisy,
        "probe": {"directions": 2},
        "clean_acc": np.array([1.0, 2 / 3]),
        "actual_radii": np.broadcast_to(np.array([0, 0.03, 0.14, 0.46])[:, None, None], (4, 3, 2)),
        "summary": {"flip": flip.mean((2, 3))},
    }


def test_first_changes_and_recoveries_are_discrete(legacy):
    r = with_crossings(legacy)
    assert "first_flip_index" not in legacy and list(legacy["summary"]) == ["flip"]
    assert with_crossings(r) is r
    np.testing.assert_array_equal(
        r["first_flip_index"].reshape(2, -1), [[1, 3, 2, 1, -1, -1], [2, 1, 2, -1, 2, -1]]
    )
    s = r["summary"]
    np.testing.assert_array_equal(s["first_flip"][:, 0] * 6, [0, 2, 1, 1])
    np.testing.assert_array_equal(s["returned"].T * 6, [[0, 0, 1, 0], [0, 0, 0, 1]])
    np.testing.assert_array_equal(s["ever_flip"].T * 6, [[0, 2, 3, 4], [0, 1, 4, 4]])
    np.testing.assert_allclose(s["ever_flip"], s["flip"] + s["returned"])
    np.testing.assert_allclose(s["ever_flip"], s["first_flip"].cumsum(0))
    np.testing.assert_array_equal(s["delta_ever_flip"][:, 1], 0)
    assert r["crossing_spec"]["unobserved"] == -1
    for radii in ([0, 0.3, 0.2, 0.5], [0, 1, 1, 2], [0, 0.2, float("nan"), 0.7]):
        with pytest.raises(ValueError, match="半径"):
            with_crossings({**legacy, "radii": radii})


def test_censoring_does_not_bias_pair_ordering(legacy):
    r = with_crossings(legacy)
    for i, key in enumerate(PAIR_GROUPS):
        np.testing.assert_array_equal(np.flatnonzero(pair_mask(r, 0, key)), [i])
    np.testing.assert_array_equal(np.flatnonzero(pair_mask(r, 0, "returned")), [0])
    np.testing.assert_array_equal(np.flatnonzero(pair_mask(r, 0, "all", True)), [0, 1, 4, 5])
    counts = list(paired_counts(r))
    assert [e["pairs"] for e in counts] == [6, 4, 6, 6]
    for row in counts:
        assert sum(row[group] for group in PAIR_GROUPS) == row["pairs"]
    assert counts[2]["same"] == 4 and counts[2]["neither"] == 2


def test_measured_events_and_filtered_denominators(legacy):
    r = with_crossings({**legacy, "labels": np.zeros(3, dtype=int)})
    assert event_at(r, 2, 0, "returned") == (0, 0)
    assert event_at(r, 3, 0, "first_flip") == (0, 1)
    assert event_at(r, 2, 0, "delta_ever_flip") == (0, 1)
    assert event_at(r, 0, 0, "ever_flip") == (0, None)
    now, ever = selected_rates(r, 0, pair_mask(r, 0, "returned"))
    np.testing.assert_array_equal(now, [0, 1, 0, 1])
    np.testing.assert_array_equal(ever, [0, 1, 1, 1])
    with pytest.raises(ValueError, match="筛选"):
        selected_rates(r, 0, np.zeros((3, 2), dtype=bool))


def test_following_changed_event_is_explicit(session):
    operations = [{"kind": "rank", "layer": "L3", "rank": 2}]
    probe = {**session.cfg["probe"], "directions": 3, "epsilon": 0.2}
    expected = {"operations": operations, "clean": 1, "perturbed": 0, "edit": 5, "radius": 0.2}
    row = int(session.data.splits[probe["split"]][0])
    sample = {"row": row, "draw": {"index": 1, "params": probe, "expected": expected}}
    req = {"layer": "L3", "operations": operations, "sample": sample, "probe": probe}
    check = inspect(session, req)["trace"]["event_check"]
    assert not check["matched"] and not check["checks"]["edit"] and check["checks"]["radius"]
    # Subsequent edits are new conditions, so don't report a replay failure.
    assert "event_check" not in inspect(session, {**req, "operations": []})["trace"]


def test_old_arrays_gain_reproducible_tables_without_retraining(legacy, tmp_path):
    export_values(tmp_path, legacy)
    with np.load(tmp_path / "analysis.npz", allow_pickle=False) as arrays:
        verify_crossings(arrays)
        altered = dict(arrays)
    altered["analysis.first_flip_index"][0, 0, 1] = 0
    with pytest.raises(AssertionError):
        verify_crossings(altered)
    new = restore_arrays(tmp_path)
    assert new["first_flip_index"][0, 0, 1] == 3
    assert new["actual_radii"][3, 0, 1] == 0.46
    with (tmp_path / "analysis.crossings.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and rows[0]["returned"] == "1"
    assert rows[0]["pairs"] == "6" and rows[1]["pairs"] == "4"
    with (tmp_path / "analysis.response.csv").open(encoding="utf-8-sig") as stream:
        cells = list(csv.DictReader(stream))
    assert len(cells) == 8 and float(cells[4]["returned"]) == 1 / 6
