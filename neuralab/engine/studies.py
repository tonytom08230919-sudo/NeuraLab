"""Persistent matched experiments. One task identity can have many attempts."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from neuralab.store import new_id

from .interventions import fork_session, prepare
from .models import Graph, matrix, weight_module
from .replication import interaction_replication, measure, pair_protocol
from .reproduction import audit_totals, compare_task
from .training import Session


def _ints(seq):
    return list(dict.fromkeys(int(v) for v in seq))


def design(session, request):
    mode = request["kind"]
    if mode not in ("ranks", "subspace", "interactions", "edits"):
        raise ValueError("未知批量实验类型。")
    seeds = _ints(request["seeds"])
    if len(seeds) != len(request["seeds"]):
        raise ValueError("训练种子须互不重复。")
    levels = sorted(set(_ints(request["levels"]))) if mode in ("ranks", "subspace") else [1]
    if not levels or not seeds or min(levels) <= 0 or min(seeds) < 0:
        raise ValueError("请给出正的秩或子空间维度，以及非负的训练种子。")
    layer = request.get("layer")
    if mode == "ranks":
        if not isinstance(session.net, Graph) or not isinstance(
            weight_module(session.net, layer), (torch.nn.Linear, torch.nn.Conv2d)
        ):
            raise ValueError("A/B/C 扫描需要图模型内尚未分解的全连接或普通卷积层。")
        if max(levels) > min(matrix(weight_module(session.net, layer)).shape):
            raise ValueError("至少一个目标秩超出范围。")
    elif mode == "subspace":
        n = sum(p.numel() for p in session.net.parameters() if p.requires_grad)
        if max(levels) > n:
            raise ValueError(f"子空间维数不能超过可训练参数数 {n}。")
        if max(levels) * n > 50_000_000:
            raise ValueError("显式投影方向基超过 200 MB，请减少方向数。")
    elif mode == "edits":
        if not request.get("operations"):
            raise ValueError("请先在工作台设置要复验的参数或屏蔽干预。")
        if prepare(session.net, request["operations"], session.data).dynamic:
            raise ValueError("此实验需要可续训的干预。临时激活干预请保存单次观察。")
    cfg = copy.deepcopy(session.cfg)
    for name in (
        "weights",
        "weights_sha256",
        "reference",
        "reference_check",
        "subspace",
        "branch",
        "study",
    ):
        cfg.pop(name, None)
    cfg["train"].update(request.get("train", {}))
    data_seeds = _ints(request.get("data_seeds", []))
    if data_seeds:
        if session.data.meta["kind"] not in ("moons", "rings", "spirals", "plane"):
            raise ValueError("逐次生成新样本只适用于内置的合成数据。")
        if (
            len(data_seeds) != len(seeds)
            or len(request["data_seeds"]) != len(data_seeds)
            or min(data_seeds) < 0
        ):
            raise ValueError("数据种子应互不重复、非负，并与训练种子一一对应。")
        if cfg["data"]["kind"] != session.data.meta["kind"]:
            raise ValueError("数据生成配置与当前样本不匹配。")
    pairing = dict(zip(seeds, data_seeds, strict=True)) if data_seeds else {}
    pre = int(request.get("train_steps", session.step or session.budget))
    extra = int(request.get("extra_steps", 100))
    if pre < 1 or extra < 1:
        raise ValueError("步数须为正数。")
    basis_seeds = _ints(request.get("basis_seeds", [23]))
    if mode == "subspace" and (not basis_seeds or min(basis_seeds) < 0):
        raise ValueError("请指定至少一个方向种子。")
    study = {
        "id": new_id(),
        "title": request["title"].strip() or "批量实验",
        "hypothesis": request.get("hypothesis", ""),
        "created": time.time(),
        "status": "pending",
        "kind": mode,
        "parent": session.rid,
        "parent_step": session.step,
        "dataset": session.data.fingerprint(),
        "config": cfg,
        "probe": {**cfg["probe"], **request.get("probe", {})},
        "layer": layer,
        "levels": levels,
        "seeds": seeds,
        "basis_seeds": basis_seeds,
        "threshold": float(request.get("threshold", 0.95)),
        "tasks": [],
        "interval": max(1, int(request.get("measure_every", max(1, extra // 4)))),
    }
    if mode == "edits":
        study["operations"] = copy.deepcopy(request["operations"])
    if pairing:
        study["data_seeds"] = data_seeds
        study["datasets"] = {}
    if mode == "interactions":
        study["interaction"] = pair_protocol(session, request)
        study["probe"]["split"] = "val"
        sample_count = max(len(session.data.splits[s]) for s in ("val", "test"))
        n = min(sample_count, study["probe"].get("max_samples") or sample_count)
        protocol = study["interaction"]
        if (protocol["pairs"] + 1 + len(protocol["units"])) * n > 30_000_000:
            raise ValueError("配对结果过大，请缩小候选范围或评估样本上限。")

    def add(tag, steps, k=None, parent=None, basis=None):
        task = {
            "id": new_id(),
            "run": new_id(),
            "mode": tag,
            "level": k,
            "seed": seed,
            "basis": basis,
            "parent": parent,
            "status": "pending",
            "attempts": [],
            "steps": steps,
        }
        if pairing:
            task["data_seed"] = pairing[seed]
        study["tasks"].append(task)
        return task["run"]

    per_seed = {
        "ranks": 2 + 2 * len(levels),
        "subspace": 1 + len(levels) * len(basis_seeds),
        "edits": 3,
        "interactions": 1,
    }
    if len(seeds) * per_seed[mode] > 2000:
        raise ValueError("单个计划最多可包含 2000 个任务，请拆分。")
    for seed in seeds:
        if mode == "interactions":
            add("I", pre)
        elif mode == "edits":
            root = add("T", pre)
            add("A", extra, parent=root)
            add("E", extra, parent=root)
        elif mode == "ranks":
            root = add("T", pre)
            add("A", extra, parent=root)
            for k in levels:
                add("B", extra, k, root)
                add("C", extra, k, root)
        else:
            add("F", pre)
            for basis in basis_seeds:
                for dim in levels:
                    add("S", pre, dim, basis=basis)
    params = sum(p.numel() for p in session.net.parameters())
    params_bytes = sum(p.numel() * p.element_size() for p in session.net.parameters())
    interval = int(cfg["train"].get("interval", 0)) or 25
    checkpoints = sum(2 + (t["steps"] - 1) // interval for t in study["tasks"])
    study["estimate"] = {
        "tasks": len(study["tasks"]),
        "total_steps": sum(t["steps"] for t in study["tasks"]),
        "weights_fp32_bytes": params * 4,
        "checkpoint_bytes": checkpoints * (params_bytes * 3 + 30_000),
        "scan_bytes": (
            sum(
                min(len(session.data.splits[s]), study["probe"].get("max_samples") or 10**12)
                for s in ("val", "test")
            )
            * len(seeds)
            * (1 + len(protocol["units"]) + protocol["pairs"])
            * 16
            if mode == "interactions"
            else 0
        ),
        "basis_bytes": (params * max(levels) * 4 * len(basis_seeds) if mode == "subspace" else 0),
    }
    return study


def _summary(records):
    data = np.asarray(records, dtype="float64")
    return {
        "n": len(records),
        "mean": float(data.mean()) if len(records) else None,
        "sd": float(data.std(ddof=1)) if len(records) > 1 else None,
    }


def summarize(study):
    tasks = [t for t in study["tasks"] if t["mode"] != "T"]
    done = [t for t in tasks if t["status"] == "done"]
    result = {
        "total": len(tasks),
        "success": len(done),
        "attempts": sum(len(t["attempts"]) for t in tasks),
        "failures": sum(a["status"] == "failed" for t in tasks for a in t["attempts"]),
        "seeds": len(study["seeds"]),
    }
    levels = []
    if study["kind"] == "interactions":
        for t in done:
            info = t["interaction"]
            levels.append(
                {"level": t["seed"], **{k: info[k] for k in ("held_selected", "held_random", "difference")}}
            )
        result["contrast"] = _summary([d["difference"] for d in levels])
    elif study["kind"] == "edits":
        for seed in study["seeds"]:
            pair = {t["mode"]: t for t in done if t["seed"] == seed}
            if "A" in pair and "E" in pair:
                levels.append(
                    {
                        "level": seed,
                        **{
                            stage + "_" + metric: pair["E"][stage][metric] - pair["A"][stage][metric]
                            for stage in ("start", "end")
                            for metric in ("acc", "flip", "loss", "noisy_acc")
                        },
                    }
                )
        result["contrast"] = {
            stage + "_" + key: _summary([d[stage + "_" + key] for d in levels])
            for stage in ("start", "end")
            for key in ("acc", "flip", "loss", "noisy_acc")
        }
    elif study["kind"] == "ranks":
        indexed = {(t["seed"], t["mode"], t["level"]): t for t in done}
        complete = set(study["seeds"])
        for k in study["levels"]:
            matched = []
            for seed in study["seeds"]:
                triple = [indexed.get((seed, m, None if m == "A" else k)) for m in "ABC"]
                if not all(triple):
                    complete.discard(seed)
                    continue
                a, b, c = [task["end"] for task in triple]
                matched.append(
                    {
                        "seed": seed,
                        **{
                            tag + "_before_" + metric: task["start"][metric] - triple[0]["start"][metric]
                            for tag, task in zip("BC", triple[1:])
                            for metric in ("acc", "flip", "loss", "noisy_acc")
                        },
                        **{
                            tag + "_" + metric: row[metric] - a[metric]
                            for tag, row in zip("BC", (b, c))
                            for metric in ("acc", "flip", "loss", "noisy_acc")
                        },
                    }
                )
            metrics = {
                tag + "_" + metric: _summary([d[tag + "_" + metric] for d in matched])
                for tag in ("B", "C", "B_before", "C_before")
                for metric in ("acc", "flip", "loss", "noisy_acc")
            }
            levels.append({"level": k, "paired": len(matched), "differences": matched, "stats": metrics})
        result.update(
            matched=sum(x["paired"] for x in levels),
            expected=len(study["levels"]) * len(study["seeds"]),
            complete_seeds=sorted(complete),
        )
    else:
        for dim in study["levels"]:
            dx = [t for t in done if t["level"] == dim]
            means, rates = [], []
            for seed in study["seeds"]:
                values = [t["end"]["acc"] for t in dx if t["seed"] == seed]
                if len(values) == len(study["basis_seeds"]):
                    means.append(float(np.mean(values)))
                    rates.append(float(np.mean(np.asarray(values) >= study["threshold"])))
            levels.append(
                {
                    "level": dim,
                    "accuracy": _summary(means),
                    "success_rate": _summary(rates),
                    "trials": len(dx),
                    "seeds": len(means),
                }
            )
        result["full"] = _summary([t["end"]["acc"] for t in done if t["mode"] == "F"])
    result["levels"] = levels
    return result


def _prepare(store, study, task, data):
    try:
        info = store.run(task["run"])
    except KeyError:
        info = None
    if info:
        if info["status"] != "initializing":
            return Session.open(store, task["run"], data=data)
        # Initial files from an interrupted creation stay available for diagnostics.
        task.setdefault("incomplete", []).append(task["run"])
        task["run"] = new_id()
        for other in study["tasks"]:
            if other["parent"] == info["id"]:
                other["parent"] = task["run"]
        store.save_study(study)
    cfg = copy.deepcopy(study["config"])
    cfg["study"] = study["id"]
    if "data_seed" in task:
        cfg["data"]["seed"] = task["data_seed"]
    mode, seed, k = task["mode"], task["seed"], task["level"]
    cfg["name"] = f"{study['title']} · {seed} / {mode}{k or ''}"
    cfg["train"].update(seed=seed, steps=task["steps"])
    if mode in ("T", "F", "S", "I"):
        if mode == "S":
            cfg["name"] += f" · Q{task['basis']}"
            cfg["subspace"] = {"dim": k, "basis_dim": max(study["levels"]), "seed": task["basis"]}
        return Session.create(store, cfg, data=data, key=task["run"])
    base = Session.open(store, task["parent"], data=data)
    if mode == "E":
        return fork_session(
            base,
            mode="edit",
            operations=study["operations"],
            name=cfg["name"],
            training=cfg["train"],
            study=study["id"],
            key=task["run"],
        )
    return fork_session(
        base,
        mode=mode,
        layer=study["layer"],
        rank=k,
        name=cfg["name"],
        training=cfg["train"],
        study=study["id"],
        key=task["run"],
    )


def _trial_data(store, study, task, current):
    """Freeze a draw on first use. Retries and branches reload the same content."""
    from .data import Samples, make_samples

    if "data_seed" not in task:
        return current
    key = str(task["seed"])
    digest = study["datasets"].get(key)
    if digest is not None:
        if current is not None and current.fingerprint() == digest:
            return current
        return Samples.load(store.data_path(digest), digest)
    config = {**study["config"]["data"], "seed": task["data_seed"]}
    result = make_samples(config, store.root / "datasets")
    digest = store.save_samples(result)
    study["datasets"][key] = digest
    for t in study["tasks"]:
        if t["seed"] == task["seed"]:
            t["dataset"] = digest
    store.save_study(study)
    return result


def run_study(store, study, progress=None, cancel=None, *, data=None):
    """Resume only unfinished tasks. Persist each attempt, including failures."""
    from .data import Samples
    from .models import NeedsTrust

    if data is None or data.fingerprint() != study["dataset"]:
        data = Samples.load(store.data_path(study["dataset"]), study["dataset"])
    sources = {}
    if study.get("reproduction_of"):
        source = store.study(study["reproduction_of"])
        sources = {t["id"]: t for t in source["tasks"]}
        if any(t.get("original_task") not in sources for t in study["tasks"]):
            raise ValueError("原计划与复验任务不匹配。")
    study["status"] = "running"
    store.save_study(study)
    tasks = study["tasks"]
    for i, t in enumerate(tasks):
        if t["status"] == "done":
            continue
        if cancel and cancel():
            break
        if t["parent"] and not any(p["run"] == t["parent"] and p["status"] == "done" for p in tasks):
            t["status"] = "blocked"
            continue
        if t["attempts"] and t["attempts"][-1]["status"] == "running":
            t["attempts"][-1].update(status="interrupted", error="进程中断")
        attempt = {"start": time.time(), "status": "running"}
        work = None
        t["attempts"].append(attempt)
        t["status"] = "running"
        store.save_study(study)
        try:
            if progress:
                progress(i, len(tasks))
            data = _trial_data(store, study, t, data)
            work = _prepare(store, study, t, data)
            if work.data.fingerprint() != t.get("dataset", study["dataset"]):
                raise ValueError("任务实际使用的数据与冻结的设计不一致。")
            if work.verification["kind"] == "failed":
                raise ValueError("批量任务恢复时重放校验失败。")
            attempt["from_step"] = work.step
            if "start" not in t:
                initial = work if work.step == 0 else Session.open(store, work.rid, 0, data=data)
                t["start"] = measure(initial, study, t, "start", cancel)
                t["trajectory"] = [{"step": 0, **t["start"]}]
                store.save_study(study)
            if t["mode"] in ("B", "C"):
                partner = "B" if t["mode"] == "C" else "C"
                b = next(
                    u
                    for u in tasks
                    if u["mode"] == partner and u["seed"] == t["seed"] and u["level"] == t["level"]
                )
                if b["status"] == "done":
                    sb = Session.open(store, b["run"], 0, data=data)
                    sc = work if work.step == 0 else Session.open(store, work.rid, 0, data=data)
                    rows = data.section(
                        study["probe"]["split"], study["probe"]["max_samples"], study["probe"]["seed"]
                    )
                    x, y = data.take(rows[: min(512, len(rows))], work.device)
                    with torch.no_grad():
                        logits_b, logits_c = sb.net(x), sc.net(x)
                    t["pair_error"] = b["pair_error"] = float((logits_b - logits_c).abs().max())
                    t["pair_samples"] = b["pair_samples"] = len(x)
                    loss = torch.nn.functional.cross_entropy
                    t["pair_loss_error"] = b["pair_loss_error"] = abs(
                        float(loss(logits_b, y) - loss(logits_c, y))
                    )
                    if not torch.allclose(logits_b, logits_c, atol=2.0e-5, rtol=1.0e-4):
                        advice = (
                            "建议在新计划中关闭卷积 TF32。"
                            if study["config"]["train"].get("cudnn_tf32", True)
                            else "请检查模型和数值精度。"
                        )
                        raise ValueError(
                            f"B 与 C 的起点输出不一致（最大绝对差 {t['pair_error']:.5g}）。" + advice
                        )

            def tick(row, t=t, work=work, i=i):
                if (
                    t["mode"] in ("A", "B", "C", "E")
                    and row["step"] < t["steps"]
                    and row["step"] % study.get("interval", 100) == 0
                ):
                    t.setdefault("trajectory", []).append(
                        {"step": work.step, **measure(work, study, t, cancel=cancel)}
                    )
                    store.save_study(study)
                if progress:
                    progress(
                        i + (0.5 if t["mode"] == "I" else 1) * row["step"] / max(t["steps"], 1), len(tasks)
                    )

            completed = work.train_steps(t["steps"] - work.step, tick, cancel)
            if completed:
                t["end"] = measure(work, study, t, "end", cancel)
                if t["mode"] == "I":
                    interaction_replication(
                        work,
                        study,
                        t,
                        lambda p, i=i: progress(i + 0.5 + p * 0.5, len(tasks)) if progress else None,
                        cancel,
                    )
                t.setdefault("trajectory", []).append({"step": work.step, **t["end"]})
                t["status"] = "done"
                if sources:
                    t["comparison"] = compare_task(store, sources[t["original_task"]], t)
            else:
                t["status"] = "paused"
        except InterruptedError:
            t["status"] = "paused"
            if work and work.verification["kind"] != "failed":
                work.finish()
        except NeedsTrust:
            t["status"] = "paused"
            study["status"] = "paused"
            raise
        except Exception as ex:  # noqa: BLE001 - isolate failures in each user-defined model
            t["status"] = "failed"
            attempt["error"] = f"{type(ex).__name__}: {ex}"
            if work:
                attempt["last_step"] = work.step
                store.status(work.rid, "failed")
        finally:
            attempt.update(status=t["status"], finish=time.time())
            if sources:
                study["comparison"] = audit_totals(study)
            study["summary"] = summarize(study)
            store.save_study(study)
        if t["status"] == "paused":
            break
    study["status"] = (
        "done"
        if all(t["status"] == "done" for t in tasks)
        else "paused"
        if cancel and cancel()
        else "partial"
    )
    study["summary"] = summarize(study)
    store.save_study(study)
    return study
