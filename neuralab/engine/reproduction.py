"""Repeat a frozen study with new identities and audit it separately from statistical replication."""

from __future__ import annotations

import copy
import time

import numpy as np

from neuralab.store import new_id

from .replication import load_artifact


def repeat_plan(original):
    """Inherit immutable design and frozen sample identities only, never outcomes."""
    if original["status"] != "done" or any(t["status"] != "done" for t in original["tasks"]):
        raise ValueError("仅可整组复验已完成的实验。未完计划请先继续或重试。")
    plan = {
        k: copy.deepcopy(v)
        for k, v in original.items()
        if k
        not in {
            "id",
            "tasks",
            "status",
            "created",
            "summary",
            "comparison",
            "diagnostic",
            "reproduction_of",
        }
    }
    plan.update(
        id=new_id(), tasks=[], status="pending", created=time.time(), reproduction_of=original["id"]
    )
    plan["title"] = "原条件复验 · " + plan["title"].removeprefix("原条件复验 · ")
    runs = {t["run"]: new_id() for t in original["tasks"]}
    for source in original["tasks"]:
        task = {
            k: source[k]
            for k in ("mode", "level", "seed", "basis", "steps", "data_seed", "dataset")
            if k in source
        }
        task.update(
            id=new_id(),
            status="pending",
            attempts=[],
            run=runs[source["run"]],
            parent=runs[source["parent"]] if source["parent"] else None,
            original_task=source["id"],
        )
        plan["tasks"].append(task)
    return plan


def _arrays(data, path=""):
    if isinstance(data, np.ndarray):
        yield path, data
    elif isinstance(data, dict):
        for k, v in data.items():
            yield from _arrays(v, f"{path}.{k}")
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            yield from _arrays(v, f"{path}.{i}")


def compare_task(store, source, task):
    """A failed comparison is a diagnostic. It must not rerun a completed training task."""
    report = {
        "source_run": source["run"],
        "source_task": source["id"],
        "status": "match",
        "first": None,
        "checked_states": 0,
        "checked_arrays": 0,
        "different_arrays": 0,
        "max_logit_error": 0.0,
        "prediction_disagreements": 0,
    }

    def different(location):
        if report["first"] is None:
            report.update(status="different", first=location)

    try:
        first, second = (store.run(t["run"]) for t in (source, task))
        if first["dataset"] != second["dataset"]:
            different("数据摘要")
        if any(
            source.get(k) != task.get(k)
            for k in ("mode", "seed", "basis", "level", "steps", "data_seed", "dataset")
        ):
            different("任务条件")
        a, b = (store.history(t["run"]) for t in (source, task))
        if len(a) != len(b) or len(a) != task["steps"] + 1:
            different("历史长度")
        for original, actual in zip(a, b):
            report["checked_states"] += 1
            for name in ("step", "batch_hash", "lr", "loss", "acc", "v_loss", "v_acc", "state_hash"):
                if original[name] != actual[name]:
                    different(f"第 {original['step']} 步 · {name}")
        if set(source["artifacts"]) != set(task["artifacts"]):
            different("测量文件目录")
        for label in source["artifacts"]:
            left, right = (load_artifact(store, t, label) for t in (source, task))
            if any(left[k] != right[k] for k in ("step", "state", "dataset")):
                different(f"{label} · 来源状态")
            aa, bb = dict(_arrays(left)), dict(_arrays(right))
            if aa.keys() != bb.keys():
                different(f"{label} · 数组字段")
            for key, x in aa.items():
                if key not in bb:
                    continue
                y = bb[key]
                report["checked_arrays"] += 1
                if (
                    x.dtype != y.dtype
                    or x.shape != y.shape
                    or not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc")
                ):
                    report["different_arrays"] += 1
                    different(label + key)
                    if x.shape == y.shape:
                        if key == ".clean.logits":
                            report["max_logit_error"] = max(
                                report["max_logit_error"], float(abs(x - y).max())
                            )
                        if key in (".clean.pred", ".clean.noisy_pred"):
                            report["prediction_disagreements"] += int(np.sum(x != y))
        for key in ("start", "end", "trajectory", "interaction"):
            if source.get(key) != task.get(key):
                different(f"汇总 · {key}")
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        report.update(status="unavailable", first="无法核对 · " + str(exc)[:180])
    return report


def audit_totals(study):
    reports = [t["comparison"] for t in study["tasks"] if "comparison" in t]
    return {
        "tasks": len(study["tasks"]),
        "reported": len(reports),
        **{
            name: sum(r["status"] == name for r in reports)
            for name in ("match", "different", "unavailable")
        },
        **{
            name: sum(r[name] for r in reports)
            for name in ("checked_states", "checked_arrays", "different_arrays", "prediction_disagreements")
        },
    }
