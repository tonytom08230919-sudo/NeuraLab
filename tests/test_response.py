"""Recompute research outputs on independent axes and check the external reader."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.replot import checked_folder, measurement, paired, svg
from neuralab.engine.export import export_run, export_study
from neuralab.engine.inspection import inspect
from neuralab.engine.portable import restore_arrays
from neuralab.engine.response import response_map
from neuralab.engine.studies import design, run_study
from neuralab.engine.training import Session


def test_map_matches_individual_intervention_and_roundtrip(session, tmp_path):
    req = {
        "layer": "L3",
        "ranks": [3, 2, 3],
        "radii": [0.4, 0.12, 0.12],
        "probe": {"directions": 7, "max_samples": 9},
    }
    result = response_map(session, req)
    assert result["ranks"] == [2, 3, 8] and result["radii"] == [0, 0.12, 0.4]
    assert result["noisy_pred"].shape == (3, 3, 9, 7)
    s = result["summary"]
    assert (s["flip"][0] == 0).all() and (s["delta_flip"][:, -1] == 0).all()
    np.testing.assert_allclose(s["delta_flip"], s["gained"] - s["lost"], atol=1e-12)
    for i, eps in enumerate(result["radii"]):
        for j, rank in enumerate(result["ranks"]):
            r = inspect(
                session,
                {
                    "layer": "L3",
                    "probe": {**req["probe"], "epsilon": eps},
                    "operations": [{"layer": "L3", "kind": "rank", "rank": rank}],
                },
            )
            np.testing.assert_array_equal(
                result["noisy_pred"][i, j], r["metrics"]["modified"]["noisy_pred"]
            )
            np.testing.assert_array_equal(result["actual_radii"][i], r["metrics"]["clean"]["actual_radii"])
    folder = Path(export_run(session, result=result, root=tmp_path))
    assert (folder / "analysis.response.csv").exists()
    recovered = restore_arrays(folder)
    np.testing.assert_array_equal(recovered["noisy_pred"], result["noisy_pred"])
    title, rows = measurement(checked_folder(folder), 0.12)
    assert rows[0][2] == 100 * s["flip"][1, 0]
    assert ET.fromstring(svg(title, rows)).tag.endswith("svg")
    with pytest.raises(ValueError):
        measurement(folder, 5)
    with (folder / "analysis.response.csv").open("a", encoding="utf8") as f:
        f.write("incorrect")
    with pytest.raises(ValueError, match="校验"):
        checked_folder(folder)


def test_map_refuses_invalid_radius_and_cancel(session):
    req = {"layer": "L3", "ranks": [2], "radii": [0.1]}
    for kw in ({"radii": [-1]}, {"radii": [float("nan")]}, {"ranks": [20]}, {"ranks": []}, {"layer": "L1"}):
        with pytest.raises(ValueError):
            response_map(session, {**req, **kw})
    with pytest.raises(InterruptedError):
        response_map(session, req, cancel=lambda: True)


def test_exported_paired_reader(session, tmp_path):
    plan = design(
        session,
        {
            "kind": "ranks",
            "title": "independent",
            "seeds": [1, 2],
            "levels": [1, 3],
            "train_steps": 3,
            "extra_steps": 1,
            "layer": "L3",
        },
    )
    study = run_study(session.store, plan, data=session.data)
    root = checked_folder(export_study(session.store, study, tmp_path))
    for tag in ("B", "C"):
        for stage in ("start", "end"):
            title, rows = paired(root, tag, stage)
            assert ET.fromstring(svg(title, rows, True)).tag.endswith("svg")
            for (k, acc, flip, n), point in zip(rows, study["summary"]["levels"], strict=True):
                assert k == point["level"] and n == 2
                prefix = tag + ("_before_" if stage == "start" else "_")
                np.testing.assert_allclose(
                    [acc, flip],
                    [100 * point["stats"][prefix + m]["mean"] for m in ("acc", "flip")],
                    atol=2e-5,
                )


def test_precision_follows_loaded_session(store, cfg):
    cfg["train"]["cudnn_tf32"] = True
    s = Session.create(store, cfg)
    s.train_steps(3)
    assert torch.backends.cudnn.allow_tf32
    cfg["train"]["cudnn_tf32"] = False
    other = Session.create(store, cfg)
    assert not torch.backends.cudnn.allow_tf32
    reopened = Session.open(store, s.rid, 1)
    assert torch.backends.cudnn.allow_tf32 and reopened.verification["kind"] == "replayed"
    other.train_steps(1)
    assert not torch.backends.cudnn.allow_tf32
    # Pre-switch libraries must retain the original cuDNN policy.
    legacy = store.run(s.rid)["config"]
    legacy["train"].pop("cudnn_tf32")
    with store.db:
        store.db.execute("UPDATE runs SET config=? WHERE id=?", (json.dumps(legacy), s.rid))
    assert Session.open(store, s.rid).train["cudnn_tf32"]
