"""A failed attempt must never be counted as another independent model."""

import csv
from pathlib import Path

import numpy as np
import pytest

from neuralab.config import mlp
from neuralab.engine.export import export_study, verify_export
from neuralab.engine.replication import load_artifact
from neuralab.engine.studies import design, run_study, summarize
from neuralab.engine.training import Session
from neuralab.store import Store


def req(kind, **options):
    return dict(
        title="test",
        seeds=[3, 7],
        kind=kind,
        layer="L3",
        levels=[1, 3],
        basis_seeds=[20, 77],
        train_steps=5,
        extra_steps=3,
        **options,
    )


def test_planned_interruption_and_export(store, cfg, tmp_path):
    cfg["model"] = mlp((16, 16))
    demo = Session.create(store, cfg)
    request = req("ranks")
    request.update(seeds=list(range(1, 6)), levels=[2, 4, 8, 16], extra_steps=4)
    plan = design(demo, request)

    def fail_once(i, total):
        if i == 7.5:
            raise RuntimeError("induced failure")

    first = run_study(store, plan, fail_once, data=demo.data)
    s = first["summary"]
    assert [s["success"], s["total"], s["attempts"], s["matched"], s["levels"][2]["paired"]] == [
        44,
        45,
        45,
        19,
        4,
    ]
    task = first["tasks"][7]
    assert task["mode"] == "C" and task["level"] == 8 and task["status"] == "failed"
    assert task["attempts"][-1]["last_step"] == 2
    db = Store(store.root)
    try:
        loaded = db.study(plan["id"])
        final = run_study(db, loaded)
    finally:
        db.close()
    s = final["summary"]
    assert [s["success"], s["attempts"], s["matched"], s["levels"][2]["paired"]] == [45, 46, 20, 5]
    assert s["failures"] == 1
    fixed = final["tasks"][7]
    assert fixed["id"] == task["id"] and fixed["run"] == task["run"]
    assert fixed["attempts"][-1]["from_step"] == 2
    assert len(fixed["trajectory"]) == 5
    assert max(t["pair_error"] for t in final["tasks"] if t["mode"] == "C") < 2e-5
    assert all(t["end"]["rank"] <= t["level"] for t in final["tasks"] if t["mode"] == "C")
    out = Path(export_study(store, final, tmp_path))
    assert not verify_export(out)["bad"]
    with (out / "paired.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    expected = [float(t["C_flip"]) for t in rows if t["level"] == "8"]
    assert np.mean(expected) == pytest.approx(s["levels"][2]["stats"]["C_flip"]["mean"])
    assert (out / "runs" / fixed["run"] / "end.npz").is_file()
    m = load_artifact(store, fixed, "end")
    assert m["clean"]["correct"].mean() == fixed["end"]["acc"]
    final["tasks"][1]["status"] = "failed"
    assert summarize(final)["matched"] == 16


def test_pause_preserves_subspace_plan(store, session):
    plan = design(session, req("subspace"))
    ticks = []
    paused = run_study(
        store, plan, lambda done, total: ticks.append(done), lambda: bool(ticks and ticks[-1] > 1.3)
    )
    assert paused["status"] == "paused"
    assert paused["tasks"][1]["status"] == "paused"
    end = run_study(store, store.study(plan["id"]))
    assert end["status"] == "done"
    assert end["summary"]["total"] == 10 and end["summary"]["attempts"] == 11
    assert end["summary"]["levels"][1]["seeds"] == 2
    assert end["summary"]["levels"][1]["trials"] == 4
    assert len(list((store.root / "bases").glob("*.pt"))) == 2
    assert end["tasks"][1]["attempts"][1]["from_step"] == 2


def test_repeated_manual_edits(store, session):
    plan = design(session, req("edits", operations=[{"kind": "mask", "layer": "L2", "indices": [0, 2]}]))
    end = run_study(store, plan)
    assert end["summary"]["total"] == 4
    assert end["summary"]["contrast"]["end_loss"]["n"] == 2
    assert len(end["summary"]["levels"]) == 2
    assert end["status"] == "done"
    for item in end["tasks"]:
        if item["mode"] == "E":
            assert store.run(item["run"])["config"]["branch"]["operations"] == plan["operations"]


def test_heldout_pair_selection_and_raw(store, session, tmp_path):
    plan = design(session, {**req("interactions", units=[0, 1, 2, 3, 4, 5], top=3), "layer": "L2"})
    end = run_study(store, plan)
    assert end["status"] == "done" and end["summary"]["contrast"]["n"] == 2
    for t in end["tasks"]:
        validation = load_artifact(store, t, "scan_val")
        holdout = load_artifact(store, t, "scan_test")
        assert not np.intersect1d(validation["rows"], holdout["rows"]).size
        chosen = t["interaction"]["selected"]
        controls = t["interaction"]["random"]
        assert len({(p["a"], p["b"]) for p in chosen + controls}) == 6
        assert min(p["val"] for p in chosen) >= max(p["val"] for p in controls)
        vals = [holdout["absolute"][p["a"], p["b"]] for p in chosen]
        assert np.mean(vals) == pytest.approx(t["interaction"]["held_selected"], abs=1.0e-7)
    export = Path(export_study(store, end, tmp_path))
    assert (export / "held_out_pairs.csv").exists()
    assert not verify_export(export)["bad"]
    with pytest.raises(ValueError):
        design(session, req("interactions", units=[1, 2, 3], top=2))


def test_regenerated_trials_are_paired_and_resume(session, tmp_path):
    plan = {
        "title": "new draws",
        "kind": "ranks",
        "seeds": [1, 2],
        "data_seeds": [71, 73],
        "levels": [2],
        "layer": "L3",
        "train_steps": 3,
        "extra_steps": 2,
        "probe": {"split": "test"},
    }
    for bad in ([3], [3, 3], [3, -1], [3, 4, 5]):
        with pytest.raises(ValueError):
            design(session, {**plan, "data_seeds": bad})
    with pytest.raises(ValueError, match="种子"):
        design(session, {**plan, "seeds": [1, 1, 2]})
    with pytest.raises(ValueError, match="2000"):
        design(session, {**plan, "seeds": list(range(501)), "data_seeds": []})
    tasks = design(session, plan)
    result = run_study(
        session.store, tasks, cancel=lambda: tasks["tasks"][0]["status"] == "done", data=session.data
    )
    assert result["status"] == "paused" and len(result["datasets"]) == 1
    first = result["datasets"]["1"]
    result = run_study(session.store, session.store.study(result["id"]), data=session.data)
    assert result["status"] == "done" and result["summary"]["matched"] == 2
    assert first == result["datasets"]["1"] != result["datasets"]["2"]
    for t in result["tasks"]:
        child = Session.open(session.store, t["run"])
        assert t["dataset"] == result["datasets"][str(t["seed"])] == child.data.fingerprint()
        assert t["data_seed"] == child.cfg["data"]["seed"] == child.data.meta["seed"]
        assert t["dataset"] != session.data.fingerprint()
        for endpoint in ("start", "end"):
            assert load_artifact(session.store, t, endpoint)["dataset"] == t["dataset"]
    out = Path(export_study(session.store, result, tmp_path))
    with (out / "paired.csv").open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    assert [int(p["data_seed"]) for p in pairs] == [71, 73]
    assert [p["dataset"] for p in pairs] == [first, result["datasets"]["2"]]
    with (out / "intervals.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16
    row = next(r for r in rows if r["stage"] == "end" and r["metric"] == "acc" and r["contrast"] == "C-A")
    assert row["unit"] == "pp" and int(row["n"]) == 2
    assert float(row["mean"]) == pytest.approx(100 * np.mean([float(t["C_acc"]) for t in pairs]))


def test_paired_interval_repeats_independent_implementation():
    from neuralab.stats import paired_interval

    assert paired_interval(()) is None and paired_interval((0.2,)) is None
    values = np.linspace(-3, 4, 32) ** 2
    draws = np.random.Generator(np.random.PCG64(61123)).integers(32, size=(20000, 32))
    expected = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    assert paired_interval(tuple(values)) == pytest.approx(expected)
    with pytest.raises(ValueError):
        paired_interval((float("nan"), 1))


@pytest.mark.parametrize("kind", ["ranks", "interactions", "edits", "subspace"])
def test_reproduction_preserves_design_and_lineage(session, tmp_path, kind):
    from neuralab.engine.reproduction import compare_task, repeat_plan

    args = req(
        kind,
        operations=[{"kind": "mask", "layer": "L2", "indices": [0]}],
        units=[0, 1, 2, 3],
        top=2,
        data_seeds=[128, 129],
    )
    plan = design(session, args)
    with pytest.raises(ValueError, match="完成"):
        repeat_plan(plan)
    store = session.store
    original = run_study(store, plan)
    copy = repeat_plan(original)
    assert "summary" not in copy and all("end" not in t and not t["attempts"] for t in copy["tasks"])
    assert copy["datasets"] == original["datasets"] and copy["id"] != original["id"]
    runs = {t["run"] for t in copy["tasks"]}
    assert not runs.intersection(t["run"] for t in original["tasks"])
    assert all(t["parent"] is None or t["parent"] in runs for t in copy["tasks"])
    trial = run_study(store, copy, cancel=lambda: copy["tasks"][0]["status"] == "done")
    assert trial["status"] == "paused"
    trial = run_study(store, store.study(trial["id"]))
    assert trial["comparison"]["match"] == len(trial["tasks"]), [
        (t["mode"], t.get("comparison")) for t in trial["tasks"]
    ]
    assert store.study(original["id"]) == original
    assert trial["comparison"]["checked_states"] == sum(t["steps"] + 1 for t in trial["tasks"])
    out = Path(export_study(store, trial, tmp_path))
    with (out / "reproduction.csv").open(encoding="utf-8-sig") as file:
        assert all(r["status"] == "match" for r in csv.DictReader(file))
    bad = trial["tasks"][0]
    bad["seed"] += 1
    assert compare_task(store, original["tasks"][0], bad)["status"] == "different"
    bad["artifacts"]["start"]["digest"] = "inconsistent"
    assert compare_task(store, original["tasks"][0], bad)["status"] == "unavailable"
