"""Vectorized single-unit and pair ablations. Effects are measured at fixed logits."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from .cost import deploy_cost, model_cost
from .interventions import prepare
from .metrics import cpu, paired_metrics, perturb, spectrum, subset
from .models import Factors, matrix, observe, weight_module
from .training import evaluate


def _tick(progress, cancel, i, total):
    if cancel and cancel():
        raise InterruptedError("已取消扫描。")
    if progress:
        progress(i, total)


def coverage(session, result):
    """Union completed scans only when sample membership, logits and probes match."""
    known = set(result["units"])
    pairs = set(combinations(result["units"], 2)) if result["pairs"] else set()
    sources = []
    target = result["probe"]
    fields = ("split", "seed", "space", "epsilon", "directions")
    for item in session.store.observations(session.rid):
        if item["kind"] != "ablate" or item["step"] != session.step:
            continue
        req = item["params"]
        if (
            req["layer"] != result["layer"]
            or req.get("target", 1) != result["target"]
            or req.get("ref", 0) != result["ref"]
        ):
            continue
        opt, rows = subset(session, req.get("probe"))
        if any(target[field] != opt[field] for field in fields):
            continue
        if req.get("row") is not None:
            rows = [req["row"]]
        if not np.array_equal(rows, result["rows"]):
            continue
        selected = sorted(set(req.get("units") or range(result["width"])))
        known.update(selected)
        if req.get("pairs", True):
            pairs.update(combinations(selected, 2))
        sources.append(item["id"])
    return {"units": len(known), "pairs": len(pairs), "previous": sources}


@torch.no_grad()
def ablations(session, request, progress=None, cancel=None):
    layer = request["layer"]
    target, ref = int(request.get("target", 1)), int(request.get("ref", 0))
    if not 0 <= target < session.data.classes or not 0 <= ref < session.data.classes or target == ref:
        raise ValueError("选择两个不同的有效类别。")
    params, rows = subset(session, request.get("probe"))
    if request.get("row") is not None:
        rows = np.array([int(request["row"])])
        if not set(rows) <= set(session.data.splits[params["split"]]):
            raise ValueError("该样本不在所选数据划分内。")
    net = session.net
    device = session.device
    with observe(net, select={layer}) as feat:
        net(session.data.x[rows[:1]].to(device))
    if layer not in feat:
        raise ValueError("该模型路径未执行指定层。")
    size = feat[layer].shape[1]
    selected = sorted({int(x) for x in request.get("units", [])}) or list(range(size))
    if not selected or selected[0] < 0 or selected[-1] >= size:
        raise ValueError(f"编号范围为 0 至 {size - 1}。")
    pairs = bool(request.get("pairs", True))
    n, w = len(rows), len(selected)
    count = 1 + w + (math.comb(w, 2) if pairs else 0)
    if count > 80_000 or count * n > 30_000_000:
        raise ValueError(f"需要保存 {count * n:,} 个样本干预结果。请缩小选区或样本范围。")
    tests = [()] + [(i,) for i in selected] + (list(combinations(selected, 2)) if pairs else [])
    arrays = {
        f: np.empty((count, n), dtype=dt)
        for f, dt in [("margin", "f"), ("loss", "f"), ("pred", np.int32), ("flip", "f")]
    }
    d = int(params["directions"])
    if d <= 0:
        raise ValueError("扰动方向数须大于零。")
    per = max(session.data.x[0].numel(), feat[layer][0].numel())
    if len(session.data.shape) == 3:
        per = max(per, session.data.x[0].numel() * 32)
    max_batch = max(1, min(16384, 8_000_000 // per))
    chunk = max(1, min(n, max_batch // (d + 1), 256))
    groups = max(1, min(128, max_batch // (chunk * (d + 1))))
    total = math.ceil(n / chunk) * math.ceil(count / groups)
    current = 0
    _tick(progress, cancel, current, total)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        x, y = session.data.take(rows[sl], device)
        perturbed, _ = perturb(x, session.data, params, rows[sl])
        all_x = torch.cat((x[:, None], perturbed), dim=1).flatten(0, 1)
        for index in range(0, count, groups):
            todo = tests[index : index + groups]
            batch = len(todo)
            mask = torch.ones(batch, size, dtype=x.dtype)
            for j, ix in enumerate(todo):
                if ix:
                    mask[j, list(ix)] = 0
            mask = mask.to(device)

            def ablate(key, value, batch=batch, all_x=all_x, mask=mask):
                if value.shape[0] != batch * len(all_x) or value.shape[1] != size:
                    raise ValueError("该调用的特征形状不稳定，无法按批次干预。")
                a = value.view(batch, len(all_x), *value.shape[1:])
                return (a * mask.view(batch, 1, size, *([1] * (value.ndim - 2)))).flatten(0, 1)

            with observe(net, ablate, {layer}) as executed:
                logits = net(all_x.repeat(batch, *([1] * (all_x.ndim - 1))))
                if layer not in executed:
                    raise ValueError("所选层在部分输入上没有被执行。")
            logits = logits.view(batch, len(x), d + 1, -1)
            clean = logits[:, :, 0]
            ix = slice(index, index + batch)
            arrays["margin"][ix, sl] = cpu(clean[..., target] - clean[..., ref])
            arrays["loss"][ix, sl] = cpu(
                F.cross_entropy(clean.flatten(0, 1), y.repeat(batch), reduction="none").reshape(
                    batch, len(x)
                )
            )
            pred = clean.argmax(2)
            arrays["pred"][ix, sl] = cpu(pred)
            arrays["flip"][ix, sl] = cpu((logits[:, :, 1:].argmax(-1) != pred[..., None]).float().mean(2))
            current += 1
            _tick(progress, cancel, current, total)
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("扫描产生了无效分数。请检查模型。")
    singles = arrays["margin"][0] - arrays["margin"][1 : w + 1]
    signed, absolute = [np.full((w, w), np.nan, dtype="f") for _ in range(2)]
    lookup = np.full((w, w), -1, dtype=np.int32)
    np.fill_diagonal(lookup, np.arange(w) + 1)
    np.fill_diagonal(signed, singles.mean(1))
    np.fill_diagonal(absolute, np.abs(singles).mean(1))
    if pairs:
        ii, jj = np.triu_indices(w, 1)
        for i in range(0, len(ii), 1024):
            a, b = ii[i : i + 1024], jj[i : i + 1024]
            k = np.arange(i, i + len(a)) + w + 1
            e = arrays["margin"][0] - arrays["margin"][k] - singles[a] - singles[b]
            signed[a, b] = signed[b, a] = e.mean(1)
            absolute[a, b] = absolute[b, a] = np.abs(e).mean(1)
            lookup[a, b] = lookup[b, a] = k
    return {
        "run": session.rid,
        "step": session.step,
        "layer": layer,
        "request": request,
        "target": target,
        "ref": ref,
        "labels": session.data.y[rows].numpy(),
        "width": size,
        "units": selected,
        "pairs": count - 1 - w,
        "total_pairs": math.comb(size, 2),
        "rows": rows,
        "ids": session.data.ids[rows],
        "probe": params,
        "lookup": lookup,
        "signed": signed,
        "absolute": absolute,
        **arrays,
    }


def rank_scan(session, request, progress=None, cancel=None):
    layer = request["layer"]
    op = weight_module(session.net, layer)
    w = matrix(op)
    if w is None:
        raise ValueError("请选择带有权重矩阵的层。")
    ranks = sorted({int(i) for i in request["ranks"]} | {min(w.shape)})
    if ranks[0] < 0 or ranks[-1] > min(w.shape):
        raise ValueError("目标秩超出矩阵范围。")
    orig = spectrum(w)
    opts, data_rows = subset(session, request.get("probe"))
    budget = len(data_rows) * len(ranks) * (2 * session.data.classes + opts["directions"] * 4 + 8)
    if budget > 50_000_000:
        raise ValueError("逐样本记录超过当前预算，请减少样本、方向或秩数量。")
    x, _ = session.data.take(data_rows[: min(128, len(data_rows))], session.device)
    benchmark = request.get("benchmark", True)
    baseline_cost = model_cost(session.net, x) if benchmark else None
    training_rows = session.data.section("train", int(opts.get("max_samples", 0)), int(opts["seed"]))
    examples = {}
    cost = []
    n = sum(p.numel() for p in session.net.parameters())
    base_cost = n - (
        op.up.weight.numel() + op.down.weight.numel() if isinstance(op, Factors) else w.numel()
    )
    rows = []
    for i, k in enumerate(ranks):
        _tick(progress, cancel, i, len(ranks))
        baseline = k == min(w.shape)
        edits = [] if baseline else [{"kind": "rank", "layer": layer, "rank": k}]
        v = prepare(session.net, edits, session.data)
        m = paired_metrics(session, v, opts, detail=True, cancel=cancel)
        for field in (
            "logits",
            "pred",
            "correct",
            "flip",
            "flips",
            "loss",
            "noisy_correct",
            "prob_change",
            "jacobian",
        ):
            if field in m["modified"]:
                examples.setdefault(field, []).append(m["modified"][field])
        train = evaluate(v.net, session.data, training_rows, session.device)
        measures = {}
        if benchmark:
            if baseline:
                # The unchanged endpoint must keep its actual layout and timing.
                actual = {
                    **baseline_cost,
                    "mode": "factors" if isinstance(op, Factors) else "dense",
                    "max_logit_difference": 0.0,
                }
            else:
                actual = deploy_cost(session.net, v.net, layer, k, x)
            cost.append(actual)
            measures = {
                "latency_ms": actual["latency_ms"],
                "measured_weights": actual["weights"],
                "weight_bytes": actual["bytes"],
                "file_bytes": actual["file_bytes"],
                "layout": actual["mode"],
                "fallback": actual.get("fallback"),
            }
        energy = float(orig["energy"][k - 1]) if k else 0.0
        rows.append(
            dict(
                rank=k,
                baseline=baseline,
                energy=energy,
                tail_sq=0.0 if baseline else v.log[0]["tail_sq"],
                factor_count=k * sum(w.shape),
                storage=n if baseline else base_cost + min(k * sum(w.shape), w.numel()),
                train_acc=train["acc"],
                gap=train["acc"] - m["edit"]["acc"],
                changed=m["changed_fraction"],
                **m["edit"],
                **measures,
            )
        )
    _tick(progress, cancel, len(ranks), len(ranks))
    return {
        "kind": "rank",
        "run": session.rid,
        "step": session.step,
        "layer": layer,
        "params": m["params"],
        "labels": m["clean"]["label"],
        "samples": {k: np.stack(v) for k, v in examples.items()},
        "training_rows": training_rows,
        "baseline_cost": baseline_cost,
        "costs": cost,
        "data_rows": m["rows"],
        "ids": m["ids"],
        "rows": rows,
        "base": m["base"],
        "count": n,
    }
