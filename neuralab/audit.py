"""Recalculate the local worked examples. No training history is modified."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .config import json_text, lab_root
from .engine import runtime as rt
from .engine.geometry import effective_dimension
from .engine.inspection import inspect
from .engine.interventions import prepare
from .engine.metrics import perturb
from .engine.models import weight_module
from .engine.replication import load_artifact
from .engine.scans import ablations, rank_scan
from .engine.studies import summarize
from .engine.training import Session, evaluate
from .neighbors import local_spectrum, neighborhood
from .pathways import decompose
from .stats import rank_statistics
from .store import Store, save_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def diff(a, b):
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    check(a.shape == b.shape, "Shape mismatch")
    return {
        "max_abs": float(abs(a - b).max()),
        "relative_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0e-20)),
    }


def plane_proof(s):
    q = s.data.plane.astype("float64")
    x = s.data.x.double().numpy()
    base = s.net
    names = ("L2", "L3", "L4")
    first = weight_module(base, "L2")
    original = first.weight.detach().cpu().double().numpy()
    u, values, v = np.linalg.svd(original, full_matrices=False)
    alternatives = {
        "original": ([], original),
        "svd2": ([{"kind": "rank", "layer": "L2", "rank": 2}], (u[:, :2] * values[:2]) @ v[:2]),
        "project": ([{"kind": "project", "layer": "L2"}], (original @ q) @ q.T),
    }

    def numpy_forward(weight):
        h = x
        for name in names:
            op = weight_module(base, name)
            matrix = weight if name == "L2" else op.weight.detach().cpu().double().numpy()
            h = h @ matrix.T + op.bias.detach().cpu().double().numpy()
            if name == "L2":
                pre = h
            if name != "L4":
                h = np.tanh(h)
        return pre, h

    report = {"q_orthogonality": diff(q.T @ q, np.eye(2)), "rows": len(x), "rtol": 1.0e-4, "atol": 2.0e-5}
    baseline = s.state_hash()
    with torch.no_grad():
        z = s.data.x.to(s.device)
        ref = base(z).cpu().numpy()
        for name, (ops, weight) in alternatives.items():
            net = prepare(base, ops, s.data).net
            before, out = numpy_forward(weight)
            front = weight_module(net, "L2")
            pred = net(z).cpu().numpy()
            first_output = front(z).cpu().numpy()
            check(np.allclose(out, pred, atol=2.0e-5, rtol=1.0e-4), name + " forward")
            check(np.allclose(before, first_output, atol=2.0e-5, rtol=1.0e-4), name + " linear")
            report[name] = {
                "numpy_vs_torch": diff(out, pred),
                "linear_numpy_vs_torch": diff(before, first_output),
                "logits_vs_baseline": diff(pred, ref),
            }
            if name == "svd2":
                measured = float(np.linalg.norm(original - front.weight.cpu().double().numpy()) ** 2)
                expected = float(np.square(values[2:]).sum())
                check(np.isclose(measured, expected, rtol=2.0e-6, atol=1.0e-8), "SVD tail energy")
                report[name].update(error_sq=measured, tail_sq=expected)
            if name == "project":
                rows = s.data.splits["val"]
                points = z[rows]
                noisy, radii = perturb(points, s.data, s.cfg["probe"], rows)
                y = net(noisy.flatten(0, 1)).reshape(len(rows), -1, s.data.classes)
                error = float((y - net(points)[:, None]).abs().max())
                check(error < 2.0e-5 and np.allclose(pred, ref, atol=2.0e-5), "projected plane invariance")
                report[name].update(max_orthogonal_error=error, perturbations=radii.numel())
    check(s.state_hash() == baseline, "Reference mutated")
    return report


def repeat_view(session, saved):
    result = inspect(session, saved["request"])
    errs = {}
    for source in ("clean", "modified"):
        actual = result["metrics"][source]
        expected = saved["metrics"][source]
        for k in expected:
            error = diff(actual[k], expected[k])
            check(np.allclose(actual[k], expected[k], atol=2.0e-5, rtol=1.0e-4), source + " " + k)
            errs[source + "." + k] = error["max_abs"]
    check(saved["state"] == result["state"] and saved["data_hash"] == result["data_hash"], "Source differs")
    return {
        "max_abs": max(errs.values()),
        "n": len(saved["metrics"]["rows"]),
        "sample": result["trace"]["id"],
        "predictions": [result["trace"][k]["pred"] for k in ("base", "perturbed", "edit")],
    }


def audit_pathway(session, saved, unit, pos):
    request = dict(saved["request"])
    if not pos:
        m = saved["metrics"]
        changed = m["rows"][m["clean"]["pred"] != m["modified"]["pred"]]
        if not len(changed):
            return None
        request["sample"] = {"row": int(changed[0])}
    view = inspect(session, request)
    p = decompose(view, "full", unit, pos)
    highest = float(max(abs(p["a"]["residual"]), abs(p["b"]["residual"]), abs(p["residual"])))
    check(highest < 0.01 and p["max_product_error"] < 1e-10, "Pathway reconstruction")
    return {
        "sample": p["sample_id"],
        "unit": unit,
        "position": list(pos),
        "inputs": len(p["delta"]),
        "measured_change": p["delta_z"],
        "sum_by_weight": float(p["by_weight"].sum()),
        "sum_by_input": float(p["by_input"].sum()),
        "delta_bias": p["delta_bias"],
        "max_abs": highest,
        "max_product_error": p["max_product_error"],
    }


def audit_pairs(store, study):
    roots = {t["run"]: t for t in study["tasks"] if t["mode"] == "T"}
    orders = {}
    checked = 0
    for t in study["tasks"]:
        seed = t["seed"]
        dataset = study.get("datasets", {}).get(str(seed), study["dataset"])
        cfg = store.run(t["run"])
        check(cfg["dataset"] == dataset, "Dataset changed")
        if "data_seed" in t:
            check(cfg["config"]["data"]["seed"] == t["data_seed"], "Data seed mismatch")
        if t["mode"] == "T":
            continue
        parent = roots[t["parent"]]
        check(parent["seed"] == seed and cfg["parent"] == t["parent"], "Branch parent")
        check(cfg["parent_step"] == parent["steps"], "Branch origin step")
        records = store.history(t["run"], 1)
        batches = [(r["batch_hash"], r["lr"]) for r in records]
        check(len(records) == t["steps"] and all(h for h, _ in batches), "Branch history")
        if seed in orders:
            check(batches == orders[seed], "Unpaired updates")
            checked += len(batches)
        else:
            orders[seed] = batches
    return {
        "seeds": len(orders),
        "datasets": len(set(study.get("datasets", {"all": study["dataset"]}).values())),
        "matched_update_checks": checked,
        "intervals": list(rank_statistics(study)),
    }


def timing(session):
    req = {
        "layer": "L3",
        "sample": {},
        "probe": session.cfg["probe"],
        "operations": [{"kind": "rank", "layer": "L3", "rank": 4}],
    }
    result = {}
    for preview in (True, False):
        values = []
        for i, k in enumerate([3, 8, 4, 2, 6, 16, 8, 12, 4, 1, 3, 8, 4]):
            req["operations"][0]["rank"] = k
            start = time.perf_counter()
            out = inspect(session, {**req, "preview": preview})
            if session.device.type == "cuda":
                torch.cuda.synchronize(session.device)
            if i > 1:
                values.append((time.perf_counter() - start) * 1000)
        result["preview" if preview else "complete"] = {
            "n": len(out["metrics"]["rows"]),
            "samples_ms": values,
            "median_ms": float(np.median(values)),
            "p90_ms": float(np.quantile(values, 0.9)),
        }
    return result


def audit(folder):
    rt.setup()
    store = Store(folder)
    log = json.loads((store.root / "examples.json").read_text(encoding="utf8"))
    results = {"as_of": datetime.now(UTC).isoformat(), "runs": {}, "studies": {}}
    try:
        for key, info in log["runs"].items():
            session = Session.open(store, info["id"], info["step"])
            check(
                session.state_hash() == info["state"] and session.verification["kind"] == "snapshot",
                key + " state",
            )
            held = Session.open(store, session.rid, session.step - 7, data=session.data)
            check(held.verification["kind"] == "replayed", key + " history")
            ev = evaluate(session.net, session.data, session.data.splits["val"], session.device)
            check(abs(ev["acc"] - info["accuracy"]) < 1.0e-9, key + " validation")
            item = {
                "id": session.rid,
                "step": session.step,
                "hash": info["state"],
                "validation": ev,
                "replay": held.verification,
                "observations": {},
                "train_peak_bytes": info.get("train_peak_bytes"),
                "wall_s": info.get("wall_s"),
            }
            for name, oid in info["analyses"].items():
                saved = store.observation(oid)
                check(
                    saved["state"] == session.state_hash() and saved["run"] == session.rid,
                    name + " identity",
                )
                record = {"id": oid}
                if "metrics" in saved:
                    record["recomputed"] = repeat_view(session, saved)
                    record["base"] = saved["metrics"]["base"]
                    record["edit"] = saved["metrics"]["edit"]
                if name == "rank":
                    record["results"] = saved["rows"]
                    for i, row in enumerate(saved["rows"]):
                        check(
                            np.isclose(row["acc"], saved["samples"]["correct"][i].mean()), "Rank accuracy"
                        )
                        check(np.isclose(row["flip"], saved["samples"]["flips"][i].mean()), "Rank flips")
                if name == "rank2":
                    record["unit_trace"] = audit_pathway(session, saved, 17, ())
                if key == "cnn" and name == "pixel_change":
                    record["unit_trace"] = audit_pathway(session, saved, 7, (7, 7))
                    trial = rank_scan(
                        session,
                        {"layer": "L3", "ranks": [4, 8], "probe": {"max_samples": 48, "directions": 2}},
                    )
                    record["deployment_checks"] = [
                        {k: row[k] for k in ("rank", "layout", "fallback", "measured_weights")}
                        | {"max_logit_difference": cost["max_logit_difference"]}
                        for row, cost in zip(trial["rows"], trial["costs"])
                    ]
                if saved.get("kind") == "pca":
                    xyz = (saved["features"] - saved["center"]) @ saved["basis"]
                    deviation = diff(xyz, saved["xyz"][:, : xyz.shape[1]])
                    check(deviation["max_abs"] < 1e-5, "Projection")
                    target_row = log.get("digit", {}).get("row") if key == "cnn" else None
                    ix = np.flatnonzero(saved["rows"] == target_row) if target_row is not None else []
                    c = neighborhood(saved, int(ix[0]) if len(ix) else 0)
                    local = local_spectrum(saved, c, 15)
                    record["local"] = {
                        "id": str(c["ids"][c["index"]]),
                        "k": 15,
                        "radius": local["radius"],
                        "pr": local["participation_ratio"],
                        "retained": {
                            tag: round(c[tag]["overlap"][14] * 15)
                            for tag in ("pc2", "pc3", "other")
                            if tag in c
                        },
                    }
                    record.update(
                        raw_dimension=saved["raw_dim"],
                        fit=saved["fit"],
                        participation_ratio=saved["pr"],
                        coordinates=deviation,
                        retained=saved["retained"],
                    )
                if name == "ggn":
                    projected = effective_dimension(
                        session, {**saved["request"], "sketch": 192, "repeats": 3}
                    )
                    ix = int(np.argmin(abs(saved["lambda"] - 0.001)))
                    record.update(
                        scale=float(saved["lambda"][ix]),
                        exact=float(saved["effective"][ix]),
                        approx=float(projected["effective"][ix]),
                        sd=float(projected["spread"][ix]),
                        countsketch=192,
                        repeats=3,
                    )
                if name == "interactions":
                    sub = ablations(session, {**saved["request"], "units": list(range(8))})
                    error = diff(sub["signed"], saved["signed"][:8, :8])
                    check(
                        error["max_abs"] < 1e-5 and saved["pairs"] == 2016 and sub["pairs"] == 28, "Pairs"
                    )
                    record.update(full=saved["pairs"], subset=sub["pairs"], difference=error)
                item["observations"][name] = record
            if key == "plane":
                item["independent_fp64"] = plane_proof(session)
            if key == "moons":
                item["engine_timing"] = timing(session)
                if "response" in info["analyses"]:
                    grid = store.observation(info["analyses"]["response"])
                    raw = grid["noisy_pred"] != grid["clean_pred"][None, :, :, None]
                    s = grid["summary"]
                    check(np.allclose(raw.mean((2, 3)), s["flip"]), "Response map raw counts")
                    check(np.allclose(s["gained"] - s["lost"], s["delta_flip"]), "Response map identity")
                    i, j = grid["radii"].index(0.12), grid["ranks"].index(3)
                    item["paired_events"] = {
                        "id": info["analyses"]["response"],
                        "radius": 0.12,
                        "rank": 3,
                        "total": int(raw[i, j].size),
                        "reference": int(raw[i, -1].sum()),
                        "modified": int(raw[i, j].sum()),
                        "added": int((raw[i, j] & ~raw[i, -1]).sum()),
                        "removed": int((~raw[i, j] & raw[i, -1]).sum()),
                    }
            results["runs"][key] = item
            print(key, "verified", flush=True)
        results["environment"] = rt.environment(session.device)
        for name, sid in log["studies"].items():
            study = store.study(sid)
            summary = summarize(study)
            check(study["status"] == "done" and study["summary"] == summary, name + " task summary")
            count = 0
            for task in study["tasks"]:
                for label in task["artifacts"]:
                    obj = load_artifact(store, task, label)
                    if label in ("start", "end"):
                        count += 1
                        check(
                            abs(float(obj["clean"]["correct"].mean()) - task[label]["acc"]) < 1e-9,
                            "Accuracy",
                        )
                        check(np.isclose(obj["clean"]["flips"].mean(), task[label]["flip"]), "Flips")
            if name == "ranks":
                check(summary["matched"] == 20 and summary["success"] == 45, "Missing triple")
            if name == "conv_ranks":
                check(summary["matched"] == 6 and summary["success"] == 15, "Missing convolution triple")
            if study["kind"] == "ranks":
                check(
                    all(t["end"]["rank"] <= t["level"] for t in study["tasks"] if t["mode"] == "C"),
                    "Factor rank",
                )
            results["studies"][name] = {"id": sid, "raw_measures_checked": count, "summary": summary}
            if study["kind"] == "ranks":
                results["studies"][name]["paired_audit"] = audit_pairs(store, study)
                results["studies"][name]["pairs"] = [
                    {k: t[k] for k in ("seed", "level", "pair_error", "pair_loss_error", "pair_samples")}
                    | {"final_rank": t["end"]["rank"]}
                    for t in study["tasks"]
                    if t["mode"] == "C"
                ]
            print(name, count, "raw measures verified", flush=True)
        if "tf32_pairing" in log.get("diagnostics", {}):
            old = store.study(log["diagnostics"]["tf32_pairing"])
            results["precision_diagnostic"] = {
                "id": old["id"],
                "reason": old["diagnostic"],
                "attempts": [
                    {
                        "seed": t["seed"],
                        "level": t["level"],
                        "pair_error": t.get("pair_error"),
                        "first_error": t["attempts"][0].get("error"),
                    }
                    for t in old["tasks"]
                    if t["mode"] == "C"
                ],
            }
        results["disk_bytes"] = {
            k: sum(p.stat().st_size for p in (store.root / k).rglob("*") if p.is_file())
            for k in ("bases", "datasets", "samples", "results", "snapshots")
        }
        results["status"] = "ok"
        return results
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--output", type=Path, default=Path("reports/verification.json"))
    args = parser.parse_args()
    report = audit(args.home)
    save_json(args.output, report)
    print(json_text(report["runs"]["moons"]["engine_timing"], True))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
