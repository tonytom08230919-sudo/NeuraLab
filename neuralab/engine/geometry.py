"""Parameter trajectories, representation geometry, loss sections and local GGN spectra."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from torch import nn

from . import runtime as rt
from .interventions import Prepared, prepare
from .metrics import cpu, subset
from .models import Factors, Graph, graph_copy, observe, replace_factors, weight_module
from .scans import _tick
from .training import Session, evaluate


def pca(x, components=3, *, fit=None):
    """Fit once on the requested rows. Sign is fixed by a largest-magnitude loading."""
    x = np.asarray(x)
    sample = x if fit is None else x[fit]
    sample = np.asarray(sample, dtype="float64")
    if sample.ndim != 2 or len(sample) < 2:
        raise ValueError("主成分分析至少需要两个样本点。")
    center = sample.mean(0)
    a = sample - center
    if a.shape[1] > a.shape[0] * 2:
        vals, u = np.linalg.eigh(a @ a.T)
        vals, u = np.clip(vals[::-1], 0, None), u[:, ::-1]
        k = min(components, len(vals))
        basis = a.T @ u[:, :k] / np.sqrt(vals[:k].clip(min=1.0e-24))
        basis[:, vals[:k] <= max(1.0e-24, float(vals[0]) * 1.0e-13)] = 0.0
    else:
        _, s, vh = np.linalg.svd(a, full_matrices=False)
        vals = s * s
        basis = vh[:components].T.copy()
    for col in basis.T:
        if col[np.argmax(abs(col))] < 0:
            col *= -1
    coord = (x - center) @ basis
    total = float(vals.sum())
    evr = vals / max(1e-26, total)
    pr = 1 / float(evr @ evr) if total > 1.0e-26 else 0.0
    pad = components - coord.shape[1]
    return {
        "xyz": np.pad(coord, ((0, 0), (0, pad))),
        "center": center,
        "basis": basis,
        "var": np.pad(evr, (0, max(0, components - len(evr)))),
        "pr": pr,
        "spectrum": vals / (len(sample) - 1),
        "fit": len(sample),
    }


@torch.no_grad()
def representations(session, request, progress=None, cancel=None):
    layer = request["layer"]
    opts, rows = subset(session, {"max_samples": 512, **request.get("probe", {})})
    if len(rows) > 4000:
        raise ValueError("请选择至多 4,000 个样本，以控制投影和邻域分析的开销。")
    views = [Prepared(session.net, [], [])]
    target = None
    if request.get("other"):
        if request.get("operations"):
            raise ValueError("跨步比较请使用两个已保存的模型，或取消第二端点以预览当前干预。")
        other = Session.open(
            session.store,
            request["other"],
            request.get("other_step"),
            data=session.data,
            device=session.device,
        )
        if other.verification["kind"] == "failed" or other.data.fingerprint() != session.data.fingerprint():
            raise ValueError("比较端点必须经过校验且共享同一数据快照。")
        rt.configure(session.train)
        target = {"run": other.rid, "step": other.step, "hash": other.state_hash()}
        views.append(Prepared(other.net, [], []))
    elif request.get("operations"):
        views.append(prepare(session.net, request["operations"], session.data))
    data = session.data
    arrays, predictions = [], []
    for i, v in enumerate(views):
        _tick(progress, cancel, i, len(views))
        blocks, labels = [], []
        for group in np.array_split(rows, max(1, math.ceil(len(rows) / 128))):
            x, _ = data.take(group, session.device)
            original = {}
            if v.patches:
                with observe(session.net) as original:
                    session.net(x)
            with v.applied(original, capture={layer}) as f:
                scores = v.net(x)
            act = x if layer == "input" else f.get(layer)
            if act is None:
                raise ValueError("未观察到所选层。")
            if layer != "input" and request.get("pool", True) and act.ndim > 2:
                act = act.flatten(2).mean(-1)
            if len(rows) * act[0].numel() > 24_000_000:
                raise ValueError("表示矩阵过大，请减少样本数或启用空间均值。")
            blocks.append(cpu(act.flatten(1)))
            labels.append(cpu(scores.argmax(1)))
        arrays.append(np.concatenate(blocks))
        predictions.append(np.concatenate(labels))
    if len(arrays) == 2 and arrays[0].shape != arrays[1].shape:
        raise ValueError("结构删除改变了特征维度。请改用等价屏蔽或分别拟合投影。")
    stacked = np.concatenate(arrays)
    result = pca(stacked, fit=slice(0, len(rows)))
    if request.get("basis_id"):
        previous = session.store.observation(request["basis_id"])
        if (
            previous.get("kind") != "pca"
            or previous.get("data_hash") != data.fingerprint()
            or previous.get("layer") != layer
            or previous["raw_dim"] != stacked.shape[1]
            or not np.array_equal(previous["rows"], rows)
            or previous["request"].get("pool", True) != request.get("pool", True)
        ):
            raise ValueError("固定主轴需要相同的数据、样本次序、层和特征维数。")
        for field in ("center", "basis", "var", "pr", "spectrum", "fit"):
            result[field] = previous[field]
        projected = (stacked - result["center"]) @ result["basis"]
        result["xyz"] = np.pad(projected, ((0, 0), (0, 3 - projected.shape[1])))
        result["basis_id"] = request["basis_id"]
    result["target"] = target
    result["retained"] = []
    for j, a in enumerate(arrays):
        total = np.var(a.astype("float64"), axis=0).sum()
        current = result["xyz"][j * len(rows) : (j + 1) * len(rows)]
        result["retained"].append(float(np.var(current, axis=0).sum() / total) if total > 1e-25 else 0.0)
    result.update(
        {
            "kind": "pca",
            "rows": rows,
            "ids": data.ids[rows],
            "labels": data.y[rows].numpy(),
            "pred": np.stack(predictions),
            "features": stacked,
            "views": len(views),
            "layer": layer,
            "probe": opts,
            "raw_dim": stacked.shape[1],
        }
    )
    if len(arrays) > 1:
        result["edited_pr"] = pca(arrays[1])["pr"]
    _tick(progress, cancel, len(views), len(views))
    return result


def materialized(net):
    net = graph_copy(net)
    if isinstance(net, Graph):
        for key in list(net.layers):
            if isinstance(net.layers[key].op, Factors):
                replace_factors(net, key)
    return net.eval()


def flat_weights(model):
    return torch.nn.utils.parameters_to_vector(p.detach() for p in model.parameters())


def _set_vector(model, vector):
    start = 0
    for p in model.parameters():
        p.copy_(vector[start : start + p.numel()].view_as(p))
        start += p.numel()
    if start != vector.numel():
        raise ValueError("参数布局不一致。")


@torch.no_grad()
def trajectory(session, request, progress=None, cancel=None):
    runs = list(dict.fromkeys([session.rid] + list(request.get("runs", []))))
    max_points = max(2, int(request.get("points", 25)))
    refs = []
    for run in runs:
        record = session.store.run(run)
        if session.data.fingerprint() != record["dataset"]:
            raise ValueError("轨迹比较要求使用同一数据集与划分。")
        head = record["head"] if run != session.rid else session.step
        checkpoints = [s["step"] for s in session.store.checkpoints(run) if s["step"] <= head]
        steps = np.unique([*checkpoints, head])
        if len(steps) < 3 and head > 1:
            steps = np.unique(np.linspace(0, head, min(max_points, head + 1), dtype=int))
        index = np.unique(np.linspace(0, len(steps) - 1, min(max_points, len(steps)), dtype=int))
        refs.extend((run, int(steps[j])) for j in index)
    if len(refs) < 2:
        raise ValueError("请先进行训练，建立至少两个不同时间点。")
    vectors, keys, metadata = [], None, []
    graph = None
    for j, (rid, step) in enumerate(refs):
        _tick(progress, cancel, j, len(refs))
        s = Session.open(session.store, rid, step, data=session.data)
        if s.verification["kind"] == "failed":
            raise ValueError("轨迹中的目标步重放校验失败。")
        net = materialized(s.net)
        names = [(n, tuple(p.shape)) for n, p in net.named_parameters()]
        signature = _signature(net)
        if keys is None:
            keys = names
            graph = signature
        if names != keys or signature != graph:
            raise ValueError("参数布局不一致，无法使用同一轨迹坐标系。")
        vec = cpu(flat_weights(net))
        if len(refs) * len(vec) > 32_000_000:
            raise ValueError("轨迹矩阵过大，请减少采样点或分支。")
        vectors.append(vec)
        summary = session.store.history(rid, step, step)[0]
        metadata.append(
            {
                "run": rid,
                "step": step,
                "loss": summary["loss"],
                "val": summary["v_loss"],
                "name": session.store.run(rid)["name"],
            }
        )
    values = np.stack(vectors)
    output = pca(values)
    _tick(progress, cancel, len(refs), len(refs))
    return {
        **output,
        "kind": "trajectory",
        "points": metadata,
        "layout": keys,
        "distance": np.linalg.norm(values - values[0], axis=1),
        "weights": values,
    }


@torch.no_grad()
def _align(a, b, x):
    """Cosine assignment on train activations. Permutations preserve model B's function."""
    from scipy.optimize import linear_sum_assignment

    if (
        not isinstance(a, Graph)
        or not isinstance(b, Graph)
        or any(
            r["type"] not in ("flatten", "dropout", "dense", "activation", "identity")
            or r.get("mask")
            or r.get("share")
            for r in b.spec["layers"]
        )
    ):
        raise ValueError("自动排列对齐仅适用于无屏蔽的顺序全连接模型。")
    keys = [k for k, v in b.layers.items() if isinstance(v.op, nn.Linear)]
    assignment = {}
    ref = b(x)
    for key, nxt in itertools.pairwise(keys):
        with observe(a, select={key}) as av, observe(b, select={key}) as bv:
            a(x)
            b(x)
        h = torch.nn.functional.normalize(av[key], dim=0)
        g = torch.nn.functional.normalize(bv[key], dim=0)
        _, cols = linear_sum_assignment(-cpu(h.T @ g))
        op = b.layers[key].op
        op.weight.copy_(op.weight[cols])
        if op.bias is not None:
            op.bias.copy_(op.bias[cols])
        w = b.layers[nxt].op.weight
        w.copy_(w[:, cols])
        assignment[key] = cols
    err = float((b(x) - ref).abs().max())
    if not torch.allclose(b(x), ref, atol=2.0e-5, rtol=1.0e-4):
        raise ValueError("对齐后端点复核失败，已拒绝该排列。")
    return assignment, err


def _signature(net):
    # Graph defaults and an explicitly selected identity activation are equivalent.
    if not isinstance(net, Graph):
        return (type(net).__module__, type(net).__qualname__, repr(net))
    return tuple(
        (
            type(node.op).__name__,
            repr(node.op),
            type(node.act).__name__,
            node.row["type"],
            node.row.get("source") if node.row["type"] in ("add", "concat") else None,
            tuple(node.row.get("mask", [])),
            node.row.get("share", 0),
        )
        for node in net.layers.values()
    )


def _other(session, request):
    rid = request.get("other") or session.rid
    s = Session.open(
        session.store,
        rid,
        request.get("other_step", 0 if rid == session.rid else None),
        data=session.data,
        device=session.device,
    )
    if s.data.fingerprint() != session.data.fingerprint():
        raise ValueError("插值端点必须使用相同样本、类别映射和预处理。")
    if s.verification["kind"] == "failed":
        raise ValueError("第二个端点重放失败。")
    rt.configure(session.train)
    a, b = materialized(session.net), materialized(s.net)
    if isinstance(a, Graph) and isinstance(b, Graph):
        if _signature(a) != _signature(b):
            raise ValueError("两端点的激活或图结构不一致。")
    elif s.cfg["model"] != session.cfg["model"]:
        raise ValueError("模型适配器不同。")
    if [(n, p.shape) for n, p in a.named_parameters()] != [(n, p.shape) for n, p in b.named_parameters()]:
        raise ValueError("模型参数次序或尺寸不一致。")
    return a, b, s


@torch.no_grad()
def interpolation(session, request, progress=None, cancel=None):
    a, b, s = _other(session, request)
    opts, rows = subset(session, {"max_samples": 512, **request.get("probe", {})})
    raw = graph_copy(b)
    alignments, err = {}, 0.0
    if request.get("align", False):
        x, _ = session.data.take(session.data.splits["train"][:512], session.device)
        alignments, err = _align(a, b, x)
    aa, bb = a.state_dict(), b.state_dict()
    if aa.keys() != bb.keys() or any(aa[k].shape != bb[k].shape for k in aa):
        raise ValueError("两端点缓冲区布局不一致。")
    interp = graph_copy(a)
    count = int(request.get("n", 41))
    if not 2 <= count <= 1001:
        raise ValueError("插值点数须为 2 到 1001。")
    ts = np.linspace(0.0, 1.0, count)
    result = []
    sample = int(request.get("sample_row", rows[0]))
    sample_x = session.data.x[sample : sample + 1].to(session.device)
    predictions = []

    def at(t, end):
        state = {
            k: (
                torch.lerp(aa[k], end[k], t)
                if aa[k].is_floating_point()
                else (aa[k] if t < 0.5 else end[k])
            )
            for k in aa
        }
        interp.load_state_dict(state)
        return evaluate(interp, session.data, rows, session.device)

    for j, t in enumerate(ts.tolist()):
        _tick(progress, cancel, j, len(ts))
        m = at(t, bb)
        predictions.append(cpu(interp(sample_x)[0]))
        unaligned = at(t, raw.state_dict()) if alignments else m
        result.append(dict(t=t, **m, raw_loss=unaligned["loss"], raw_acc=unaligned["acc"]))
    _tick(progress, cancel, len(ts), len(ts))
    return {
        "kind": "interpolate",
        "points": result,
        "rows": rows,
        "probe": opts,
        "other": s.rid,
        "other_step": s.step,
        "alignments": alignments,
        "alignment_error": err,
        "buffers": "float: linear, discrete: nearest",
        "materialized": True,
        "sample": sample,
        "logits": np.stack(predictions),
    }


@torch.no_grad()
def landscape(session, request, progress=None, cancel=None):
    model = materialized(session.net)
    origin = flat_weights(model)
    if len(origin) < 2:
        raise ValueError("损失平面需要至少两个独立的参数坐标。")
    generator = torch.Generator().manual_seed(int(request.get("seed", 17)))
    directions = torch.linalg.qr(
        torch.randn(len(origin), 2, generator=generator).double(), mode="reduced"
    ).Q
    directions = directions.to(origin)
    extent = float(request.get("extent", 0.35))
    scale = float(origin.norm()) or 1.0
    points = int(request.get("n", 17))
    if points % 2 == 0:
        points += 1
    if not 3 <= points <= 101 or not math.isfinite(extent) or extent <= 0:
        raise ValueError("平面网格须在 3 到 101 之间。")
    coords = np.linspace(-extent, extent, points)
    coords[points // 2] = 0.0
    opts, rows = subset(session, {"max_samples": 256, **request.get("probe", {})})
    sample = int(request.get("sample_row", rows[0]))
    sample_x = session.data.x[sample : sample + 1].to(session.device)
    predictions = []
    values, accuracy = np.empty((2, points, points))
    for j, b in enumerate(coords):
        _tick(progress, cancel, j, points)
        for i, a in enumerate(coords):
            _set_vector(model, origin + scale * (float(a) * directions[:, 0] + float(b) * directions[:, 1]))
            ev = evaluate(model, session.data, rows, session.device)
            predictions.append(cpu(model(sample_x)[0]))
            values[j, i], accuracy[j, i] = ev["loss"], ev["acc"]
    _tick(progress, cancel, points, points)
    return {
        "kind": "surface",
        "axis": coords,
        "loss": values,
        "acc": accuracy,
        "basis": cpu(directions),
        "scale": scale,
        "origin": cpu(origin),
        "rows": rows,
        "probe": opts,
        "buffers": "fixed",
        "sample": sample,
        "logits": np.stack(predictions),
    }


def effective_dimension(session, request, progress=None, cancel=None):
    """Exact GGN via weighted-logit Gram, or an explicitly labelled column sketch.

    B_i = diag(sqrt(p_i)) (I - 1 p_i^T) J_i / sqrt(n), so B.T B is
    the mean generalized Gauss-Newton matrix of softmax cross entropy.
    """
    view = prepare(session.net, request.get("operations", []), session.data)
    if view.dynamic:
        raise ValueError("局部维度分析需要固定模型，请先清除临时激活干预。")
    model = materialized(view.net) if request.get("merged", True) else view.net
    key = request.get("layer")
    module = weight_module(model, key) if key else model
    params = {n: p for n, p in module.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("所选层没有可微参数。")
    opts, rows = subset(session, {"max_samples": 64, **request.get("probe", {})})
    n, c = len(rows), session.data.classes
    width = sum(p.numel() for p in params.values())
    if n * c > 3000:
        raise ValueError(f"Gram 矩阵有 {n * c} 行。请先把此分析的样本数调至 {3000 // c} 以内。")
    sketch = int(request.get("sketch", 0))
    if sketch and sketch >= width:
        sketch = 0
    if not sketch and n * c * width > 25_000_000:
        raise ValueError(
            f"精确雅可比约需 {n * c * width * 8 / 1e6:.1f} MB。请减少样本、选层或指定近似维度。"
        )
    if sketch and not 1 <= sketch <= 4096:
        raise ValueError("近似维度应在 1 至 4096 之间。")
    repeats = int(request.get("repeats", 3)) if sketch else 1
    if (
        not 1 <= repeats <= 8
        or repeats * (sketch or width) * n * c > 65_000_000
        or (sketch and repeats * width > 25_000_000)
    ):
        raise ValueError("近似计算预算过大，请缩小样本、近似维度或重复数。")
    seed = int(request.get("seed", 13))
    rng = np.random.default_rng(seed)
    maps = (
        [
            (rng.integers(sketch, size=width, dtype=np.int64), rng.choice([-1.0, 1.0], size=width))
            for _ in range(repeats)
        ]
        if sketch
        else []
    )
    matrices = np.zeros((repeats, n * c, sketch or width), dtype="float64")
    for i, row in enumerate(rows):
        _tick(progress, cancel, i, n + repeats)
        scores = model(session.data.x[int(row) : int(row) + 1].to(session.device))[0]
        prob = cpu(scores.detach().double().softmax(0))
        # Only hold one sample's Jacobian. Project before forming the Gram matrix.
        block = matrices[:, i * c : (i + 1) * c]
        for j in range(c):
            grads = torch.autograd.grad(
                scores[j], list(params.values()), allow_unused=True, retain_graph=j != c - 1
            )
            grad = cpu(
                torch.cat(
                    [
                        (g if g is not None else torch.zeros_like(p)).detach().reshape(-1)
                        for g, p in zip(grads, params.values())
                    ]
                )
            ).astype("float64")
            if sketch:
                for r, (index, sign) in enumerate(maps):
                    block[r, j] = np.bincount(index, weights=sign * grad, minlength=sketch)
            else:
                block[0, j] = grad
        block -= (block * prob[None, :, None]).sum(1, keepdims=True)
        block *= np.sqrt(prob[None, :, None] / n)
    lambdas = np.logspace(-8, 3, 89)
    eigs, curves = [], []
    for i, weighted in enumerate(matrices):
        _tick(progress, cancel, n + i, n + repeats)
        gram = weighted @ weighted.T if weighted.shape[0] <= weighted.shape[1] else weighted.T @ weighted
        vals = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
        # Exact algebraic rank bound of the softmax covariance factors.
        vals[min(width, n * (c - 1), sketch or width) :] = 0.0
        eigs.append(vals)
        curves.append((vals[:, None] / (vals[:, None] + lambdas[None, :])).sum(0))
    curves = np.stack(curves)
    _tick(progress, cancel, n + repeats, n + repeats)
    return {
        "kind": "effective",
        "layer": key,
        "parameters": width,
        "bound": min(width, n * (c - 1)),
        "rows": rows,
        "probe": opts,
        "classes": c,
        "eigenvalues": np.stack(eigs),
        "lambda": lambdas,
        "effective": curves.mean(0),
        "curves": curves,
        "spread": curves.std(0),
        "sketch": sketch,
        "repeats": repeats,
        "seed": seed,
        "merged": bool(request.get("merged", True)),
        "layout": {name: list(p.shape) for name, p in params.items()},
    }
