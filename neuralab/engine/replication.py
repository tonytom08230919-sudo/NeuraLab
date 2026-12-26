"""Pre-specified cross-seed experiments and immutable per-task measurements."""

from __future__ import annotations

import math

import numpy as np

from neuralab.store import digest_file, read_result, store_result

from .metrics import paired_metrics, spectrum
from .models import matrix, observe, weight_module
from .scans import ablations


def pair_protocol(session, request):
    """Freeze a candidate pool and all choices *before* testing any model."""
    layer = request["layer"]
    with observe(session.net, select={layer}) as activations:
        session.net(session.data.x[:1].to(session.device))
    if layer not in activations:
        raise ValueError("所选位置在模型中没有执行。")
    width = activations[layer].shape[1]
    units = sorted(set(map(int, request.get("units", [])))) or list(range(width))
    if min(units) < 0 or max(units) >= width:
        raise ValueError("候选单元编号超出当前层范围。")
    count = math.comb(len(units), 2)
    top = int(request.get("top", 5))
    target, ref = int(request.get("target", 1)), int(request.get("ref", 0))
    if target == ref or min(target, ref) < 0 or max(target, ref) >= session.data.classes:
        raise ValueError("请选择两个不同且有效的类别。")
    if top < 1 or 2 * top > count:
        raise ValueError("配对数量须足以容纳候选组和同样大的随机对照组。")
    if count > 79000:
        raise ValueError("请缩小候选单元范围。")
    return {
        "units": units,
        "pairs": count,
        "top": top,
        "target": target,
        "ref": ref,
        "selection": "validation mean(|I|), descending, lexicographic ties",
        "control": "uniform without replacement from remaining pairs",
        "control_seed": int(request.get("control_seed", 349)),
    }


def select_pairs(validation, test, protocol, seed):
    """Only validation results enter selection. One held-out contrast per seed."""
    if validation["units"] != test["units"] or np.intersect1d(validation["rows"], test["rows"]).size:
        raise ValueError("筛选样本与独立复核样本必须分离并使用相同候选范围。")
    ii, jj = np.triu_indices(len(protocol["units"]), 1)
    order = np.argsort(-validation["absolute"][ii, jj], kind="stable")
    k = protocol["top"]
    chosen = order[:k]
    generator = np.random.default_rng([protocol["control_seed"], seed])
    control = generator.choice(order[k:], k, replace=False)

    def measure(which):
        return [
            {
                "a": int(protocol["units"][ii[i]]),
                "b": int(protocol["units"][jj[i]]),
                "val": float(validation["absolute"][ii[i], jj[i]]),
                "test": float(test["absolute"][ii[i], jj[i]]),
            }
            for i in which
        ]

    high, random = measure(chosen), measure(control)
    candidate = float(np.mean([d["test"] for d in high]))
    comparison = float(np.mean([d["test"] for d in random]))
    return {
        "selected": high,
        "random": random,
        "held_selected": candidate,
        "held_random": comparison,
        "difference": candidate - comparison,
        "n_validation": len(validation["rows"]),
        "n_test": len(test["rows"]),
    }


def save_artifact(session, study, task, label, result):
    relative = f"results/batch/{study['id']}/{task['id']}_{label}.npz"
    path = session.store.path(relative)
    store_result(
        path,
        {
            "run": session.rid,
            "step": session.step,
            "state": session.state_hash(),
            "dataset": session.data.fingerprint(),
            "label": label,
            **result,
        },
    )
    task.setdefault("artifacts", {})[label] = {
        "file": relative,
        "digest": digest_file(path),
        "size": path.stat().st_size,
    }


def load_artifact(store, task, label):
    meta = task["artifacts"][label]
    path = store.path(meta["file"])
    if digest_file(path) != meta["digest"]:
        raise ValueError("批量任务的明细校验不符。")
    result = read_result(path)
    if (
        result["run"] != task["run"]
        or result["label"] != label
        or ("dataset" in task and result["dataset"] != task["dataset"])
    ):
        raise ValueError("明细不属于目标任务。")
    return result


def interaction_replication(session, study, task, progress, cancel):
    protocol = study["interaction"]
    results = []
    for i, split in enumerate(("val", "test")):
        label = "scan_" + split
        if label in task.get("artifacts", {}):
            result = load_artifact(session.store, task, label)
        else:
            options = {**study["probe"], "split": split}
            params = {
                **{k: protocol[k] for k in ("target", "ref", "units")},
                "probe": options,
                "layer": study["layer"],
                "pairs": True,
            }
            result = ablations(session, params, lambda j, n, i=i: progress((i + j / n) / 2), cancel)
            save_artifact(session, study, task, label, result)
            session.store.save_study(study)
        results.append(result)
    task["interaction"] = select_pairs(*results, protocol, task["seed"])


def measure(session, study, task, label=None, cancel=None):
    spec = study["probe"]
    result = paired_metrics(session, options=spec, detail=bool(label), cancel=cancel)
    m = result["base"]
    if study["kind"] == "ranks":
        stats = spectrum(matrix(weight_module(session.net, study["layer"])))
        m["rank"] = stats["rank"]
        result["spectrum"] = stats
    if label:
        # The unedited model has one set of samples. Avoid storing duplicates.
        result.pop("modified", None)
        save_artifact(session, study, task, label, result)
    return m
