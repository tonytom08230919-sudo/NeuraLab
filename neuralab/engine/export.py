"""Plain files with a checksum manifest, readable without NeuraLab."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from neuralab.crossings import paired_counts, with_crossings
from neuralab.store import atomic_file, digest_file, new_id, save_json

from .models import Graph
from .runtime import source_identity


def _table(path, names, rows):
    with atomic_file(path, False) as f:
        f.write("\ufeff")
        w = csv.writer(f)
        w.writerow(names)
        w.writerows(rows)


def _records(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        _table(path, keys, ([row.get(k) for k in keys] for row in rows))


def _dir(store, root, prefix):
    parent = Path(root) if root else store.root / "exports"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = parent / f"{prefix}_{stamp}_{new_id()[:5]}"
    out.mkdir(parents=True)
    return out


def _seal(out):
    save_json(
        out / "checksums.json",
        {p.relative_to(out).as_posix(): digest_file(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    return str(out)


def verify_export(out):
    root = Path(out).resolve()
    files = json.loads((root / "checksums.json").read_text("utf-8"))
    mismatched = []
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest_file(path) != digest:
            mismatched.append(name)
    return {"files": len(files), "bad": mismatched}


def _flatten(value, target, prefix):
    if isinstance(value, np.ndarray):
        key = prefix.replace("/", "_").replace("\\", "_")
        if key in target:
            key += f".{len(target)}"
        target[key] = value
        return {"npz": key, "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): _flatten(v, target, prefix + "." + str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_flatten(v, target, prefix + "." + str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def export_values(out, result, prefix="analysis"):
    out = Path(out)
    if result.get("kind") == "response":
        result = with_crossings(result)
    values = {}
    schema = _flatten(result, values, prefix)
    save_json(out / f"{prefix}.json", schema)
    with atomic_file(out / f"{prefix}.npz") as f:
        np.savez(f, **values)
    if "metrics" in result and "clean" in result["metrics"]:
        m = result["metrics"]
        cols = ["pred", "correct", "loss", "flip", "noisy_correct", "radius", "prob_change"]
        if "jacobian" in m["clean"]:
            cols.append("jacobian")
        _table(
            out / f"{prefix}.samples.csv",
            ["row", "sample_id", "label"]
            + [tag + "_" + key for tag in ("clean", "modified") for key in cols],
            (
                [r, m["ids"][i], m["clean"]["label"][i]]
                + [m[tag][key][i] for tag in ("clean", "modified") for key in cols]
                for i, r in enumerate(m["rows"])
            ),
        )
        a, b = result["base"]["stats"], result["edit"]["stats"]
        if a and b:
            _table(
                out / f"{prefix}.singular.csv",
                ["component", "base", "modified"],
                (
                    [i + 1, *[(s["singular"][i] if i < len(s["singular"]) else "") for s in (a, b)]]
                    for i in range(max(len(a["singular"]), len(b["singular"])))
                ),
            )
    if "signed" in result:
        names = result["units"]
        _table(
            out / f"{prefix}.pairs.csv",
            ["unit_a", "unit_b", "signed", "absolute", "array_index"],
            (
                [
                    names[i],
                    names[j],
                    result["signed"][i, j],
                    result["absolute"][i, j],
                    result["lookup"][i, j],
                ]
                for i in range(len(names))
                for j in range(i, len(names))
                if result["lookup"][i, j] >= 0
            ),
        )
    if result.get("kind") in ("trajectory", "interpolate"):
        _records(out / f"{prefix}.points.csv", result["points"])
    if result.get("kind") == "rank":
        _records(out / f"{prefix}.rank.csv", result["rows"])
    if result.get("kind") == "response":
        _records(out / f"{prefix}.crossings.csv", list(paired_counts(result)))
        _records(
            out / f"{prefix}.response.csv",
            [
                {
                    "epsilon": e,
                    "rank": k,
                    "baseline": j == result["base_index"],
                    "n": len(result["rows"]),
                    "directions": result["probe"]["directions"],
                    "clean_acc": result["clean_acc"][j],
                    "actual_radius": result["actual_radii"][i].mean(),
                    **{metric: grid[i, j] for metric, grid in result["summary"].items()},
                }
                for i, e in enumerate(result["radii"])
                for j, k in enumerate(result["ranks"])
            ],
        )
    if result.get("kind") == "effective":
        _table(
            out / f"{prefix}.dimension.csv",
            ["lambda", "effective", "spread"],
            zip(result["lambda"], result["effective"], result["spread"]),
        )


def save_weights(out, model):
    from safetensors.torch import save_file

    out = Path(out)
    weights = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(weights, str(out / "weights.safetensors"))
    if isinstance(model, Graph):
        save_json(out / "graph.json", model.spec)


def export_run(session, *, root=None, result=None, include_data=True):
    store = session.store
    info = store.run(session.rid)
    if result is not None and (
        result.get("run", session.rid) != session.rid or result.get("step", session.step) != session.step
    ):
        raise ValueError("分析结果与当前实验或步骤不同，请先切回来源步骤。")
    out = _dir(store, root, f"run_{session.rid}_{session.step}")
    save_json(
        out / "experiment.json",
        {
            **info,
            "exported_step": session.step,
            "exported_with": source_identity(),
            "verification": session.verification,
            "data": session.data.summary(),
        },
    )
    save_weights(out, session.net)
    _records(out / "history.csv", store.history(session.rid, end=session.step))
    if session.verification["kind"] != "failed":
        session.snapshot("export")
        snap = next(s for s in store.checkpoints(session.rid) if s["step"] == session.step)
        shutil.copyfile(store.path(snap["file"]), out / "state.pt")
        if include_data and session.step:
            initial = next(s for s in store.checkpoints(session.rid) if s["step"] == 0)
            path = store.path(initial["file"])
            if digest_file(path) != initial["digest"]:
                raise ValueError("初始快照已损坏，无法制作完整导出。")
            shutil.copyfile(path, out / "initial.pt")
        if session.sub:
            key = session.cfg["subspace"]["basis_key"]
            shutil.copyfile(store.path(f"bases/{key}.pt"), out / "basis.pt")
    _records(
        out / "snapshots.csv", [s for s in store.checkpoints(session.rid) if s["step"] <= session.step]
    )
    if include_data:
        shutil.copyfile(store.data_path(info["dataset"]), out / "samples.npz")
    if result is not None:
        export_values(out, result)
    return _seal(out)


def export_study(store, study, root=None):
    from .replication import load_artifact

    out = _dir(store, root, "study_" + study["id"])
    save_json(out / "study.json", study)
    records = []
    for task in study["tasks"]:
        record = {
            k: v
            for k, v in task.items()
            if k not in ("start", "end", "attempts", "artifacts", "trajectory", "interaction", "comparison")
        }
        for prefix in ("start", "end"):
            record.update({f"{prefix}_{k}": v for k, v in task.get(prefix, {}).items()})
        record["attempts"] = len(task["attempts"])
        records.append(record)
        if task.get("artifacts"):
            entry = out / "runs" / task["run"]
            entry.mkdir(parents=True)
            save_json(entry / "experiment.json", store.run(task["run"]))
            _records(entry / "history.csv", store.history(task["run"]))
            _records(entry / "snapshots.csv", store.checkpoints(task["run"]))
            for key in task["artifacts"]:
                export_values(entry, load_artifact(store, task, key), prefix=key)
    _records(out / "tasks.csv", records)
    if study.get("reproduction_of"):
        _records(
            out / "reproduction.csv",
            [
                {
                    "task": t["id"],
                    "run": t["run"],
                    "source_plan": study["reproduction_of"],
                    **t["comparison"],
                }
                for t in study["tasks"]
                if t.get("comparison")
            ],
        )
    _records(
        out / "attempts.csv",
        [{"id": t["id"], "run": t["run"], **a} for t in study["tasks"] for a in t["attempts"]],
    )
    paired = [
        {"level": s["level"], **r}
        for s in study.get("summary", {}).get("levels", [])
        for r in s.get("differences", [])
    ]
    if study.get("data_seeds"):
        pairing = dict(zip(study["seeds"], study["data_seeds"], strict=True))
        for r in paired:
            r["data_seed"] = pairing[r["seed"]]
            r["dataset"] = study["datasets"][str(r["seed"])]
    _records(out / "paired.csv", paired)
    if study["kind"] == "ranks":
        from neuralab.stats import rank_statistics

        _records(out / "intervals.csv", list(rank_statistics(study)))
    _records(
        out / "trajectory.csv",
        [
            {
                "task": t["id"],
                "run": t["run"],
                "seed": t["seed"],
                "mode": t["mode"],
                "level": t["level"],
                **row,
            }
            for t in study["tasks"]
            for row in t.get("trajectory", [])
        ],
    )
    if study["kind"] in ("edits", "interactions"):
        _records(out / "contrasts.csv", study["summary"]["levels"])
    if study["kind"] == "interactions":
        _records(
            out / "held_out_pairs.csv",
            [
                {"task": t["id"], "seed": t["seed"], "group": group, **row}
                for t in study["tasks"]
                if "interaction" in t
                for group in ("selected", "random")
                for row in t["interaction"][group]
            ],
        )
    return _seal(out)
