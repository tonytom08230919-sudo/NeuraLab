"""A paired rank × radius design with replayable discordant perturbation events."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

from neuralab.crossings import with_crossings

from .interventions import prepare, reconstruct_svd
from .metrics import apply_radius, paired_metrics, probe_batch_size, subset, unit_directions
from .models import Factors, Graph, graph_copy, matrix, replace_factors, stable_svd, weight_module
from .scans import _tick


class _Grid(NamedTuple):
    layer: str
    ranks: list[int]
    radii: list[float]
    probe: dict
    rows: np.ndarray


class _Events(NamedTuple):
    clean: np.ndarray
    noisy: np.ndarray
    lengths: np.ndarray
    shift: np.ndarray


# Independent limits for optional input and weight caches per request.
_CACHE_BYTES = 8 * 1024 * 1024


def _graph_grid(session, grid, out, progress, cancel):
    """Reuse only within a grid on the built-in, deterministic evaluation graph."""
    layer, ranks, radii, opts, rows = grid
    nr, nk, _, d = out.noisy.shape
    data, device = session.data, session.device
    batch = probe_batch_size(data, d)
    total = nr * nk * math.ceil(len(rows) / batch)
    _tick(progress, cancel, 0, total)
    scratch = graph_copy(session.net).eval()
    if isinstance(weight_module(scratch, layer), Factors):
        replace_factors(scratch, layer)
    weight = weight_module(scratch, layer).weight
    decomposition = stable_svd(weight.flatten(1))
    # Preserve the original two-factor forward for the reference, even when its
    # materialized product would differ by only a few floating-point ulps.
    label_type = torch.int16 if out.noisy.dtype == np.int16 else torch.int32
    cache_weights = len(rows) > batch and weight.nbytes * (nk - 1) <= _CACHE_BYTES
    weights = {}
    done = 0
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        x, _ = data.take(rows[sl], device)
        unit = unit_directions(x, data, opts, rows[sl])
        cache_inputs = nr * unit.nbytes <= _CACHE_BYTES
        inputs = {}
        b = len(x)
        clean = torch.empty((nk, b), dtype=label_type, device=device)
        noisy = torch.empty((nr, nk, b, d), dtype=label_type, device=device)
        lengths = x.new_empty((nr, b, d))
        shift = x.new_empty((nr, nk, b))
        finite = torch.ones((), dtype=torch.bool, device=device)
        for j in reversed(range(nk)):
            net = session.net
            if j != nk - 1:
                if j in weights:
                    weight.copy_(weights[j])
                else:
                    updated = reconstruct_svd(decomposition, ranks[j]).to(weight).reshape_as(weight)
                    finite &= torch.isfinite(updated).all()
                    weight.copy_(updated)
                    if cache_weights:
                        weights[j] = updated
                net = scratch
            logits = net(x)
            probs = logits.softmax(1)
            finite &= torch.isfinite(probs).all()
            clean[j] = logits.argmax(-1)
            for i, radius in enumerate(radii):
                if done:
                    report = progress if done % max(1, total // 100) == 0 else None
                    _tick(report, cancel, done, total)
                if i in inputs:
                    xp = inputs[i]
                else:
                    xp, actual = apply_radius(x, data, unit, radius)
                    if j == nk - 1:
                        lengths[i] = actual
                    if cache_inputs:
                        inputs[i] = xp
                perturbed = net(xp.flatten(0, 1)).view(b, d, -1)
                del xp  # release the large uncached input before scaling the next radius
                finite &= torch.isfinite(perturbed).all()
                noisy[i, j] = perturbed.argmax(-1)
                shift[i, j] = (perturbed.softmax(-1) - probs[:, None]).norm(dim=-1).mean(1)
                done += 1
        del inputs, unit
        # Synchronize at batch boundaries, without retaining per-class logits.
        if not finite:
            raise ValueError("模型权重、分类分数或概率出现非有限值。")
        out.clean[:, sl] = clean.cpu().numpy()
        out.noisy[:, :, sl] = noisy.cpu().numpy()
        out.lengths[:, sl] = lengths.cpu().numpy()
        out.shift[:, :, sl] = shift.cpu().numpy()
    _tick(progress, cancel, done, total)


def _reference_grid(session, grid, events, progress, cancel):
    """Repeat clean checks for arbitrary Python models with potentially stateful forwards."""
    layer, ranks, radii, opts, rows = grid
    clean, noisy, lengths, shift = events
    nr, nk = len(radii), len(ranks)
    count = 0
    # The true (possibly already factorized) baseline is always evaluated as is.
    for j in reversed(range(nk)):
        v = (
            None
            if j == nk - 1
            else prepare(session.net, [{"kind": "rank", "layer": layer, "rank": ranks[j]}], session.data)
        )
        for i, e in enumerate(radii):
            _tick(progress, cancel, count, nr * nk)
            m = paired_metrics(session, v, {**opts, "epsilon": e}, cancel=cancel)
            out = m["modified"]
            if not np.array_equal(rows, m["rows"]):
                raise ValueError("评估样本发生变化，已中止对照。")
            if i == 0:
                clean[j] = out["pred"]
            elif not np.array_equal(clean[j], out["pred"]):
                raise ValueError("相同模型的干净预测未能复现。请检查评估模式下的随机操作。")
            if j == nk - 1:
                lengths[i] = out["actual_radii"]
            elif not np.array_equal(lengths[i], out["actual_radii"]) or not np.array_equal(
                clean[-1], m["clean"]["pred"]
            ):
                raise ValueError("扰动或基准无法配对，请检查模型前向与样本。")
            noisy[i, j] = out["noisy_pred"]
            shift[i, j] = out["prob_change"]
            count += 1
    _tick(progress, cancel, count, count)


@torch.no_grad()
def response_map(session, request, progress=None, cancel=None):
    """Keep sample IDs, directions and the unedited reference fixed across all cells.

    Arrays use [radius, rank, row, direction]; the last rank is the unedited
    network. Each classifier is compared against its own clean prediction.
    """
    layer = request["layer"]
    w = matrix(weight_module(session.net, layer))
    if w is None:
        raise ValueError("请选择带权重矩阵的全连接或卷积层。")
    bound = min(w.shape)
    ranks = sorted({int(k) for k in request["ranks"]} | {bound})
    radii = sorted({float(e) for e in request["radii"]} | {0.0})
    if not 2 <= len(ranks) <= 32 or ranks[0] < 0 or ranks[-1] > bound:
        raise ValueError(f"请给出范围 0–{bound} 的秩，含一个低于上限的秩。最多 32 列含基准。")
    if not 2 <= len(radii) <= 32 or not all(math.isfinite(e) and 0 <= e <= 10000 for e in radii):
        raise ValueError("请给出至少一个正的 L₂ 半径。含零点至多 32 项。")
    opts, rows = subset(session, {**request.get("probe", {}), "jacobian": False})
    n, d, nr, nk = len(rows), int(opts["directions"]), len(radii), len(ranks)
    if not n:
        raise ValueError("所选集合没有可评估的样本。")
    probe_batch_size(session.data, d)
    if n * d * nr * nk > 12_000_000:
        raise ValueError("逐方向配对超过 1,200 万项。请缩小网格、方向数或样本上限。")
    y = session.data.y[rows].numpy()
    data_rows = session.data.ids[rows]
    label_type = np.int16 if session.data.classes <= 32768 else np.int32
    clean = np.empty((nk, n), dtype=label_type)
    noisy = np.empty((nr, nk, n, d), dtype=label_type)
    lengths = np.empty((nr, n, d), dtype=np.float32)
    shift = np.empty((nr, nk, n), dtype=np.float32)
    grid = _Grid(layer, ranks, radii, opts, rows)
    events = _Events(clean, noisy, lengths, shift)
    if (
        type(session.net) is Graph
        and session.cfg["model"]["kind"] == "graph"
        and not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in session.net.modules())
    ):
        _graph_grid(session, grid, events, progress, cancel)
    else:
        _reference_grid(session, grid, events, progress, cancel)
    flips = noisy != clean[None, :, :, None]
    ref = flips[:, -1:]
    rates = flips.mean(axis=(2, 3))
    accuracy = (noisy == y[None, None, :, None]).mean(axis=(2, 3))
    result = {
        "kind": "response",
        "run": session.rid,
        "step": session.step,
        "layer": layer,
        "radii": radii,
        "ranks": ranks,
        "probe": opts,
        "rows": rows,
        "ids": data_rows,
        "labels": y,
        "clean_pred": clean,
        "noisy_pred": noisy,
        "actual_radii": lengths,
        "prob_change": shift,
        "base_index": nk - 1,
        "axes": ["radius", "rank", "sample", "direction"],
        "clean_acc": (clean == y[None, :]).mean(1),
        "summary": {
            "delta_flip": rates - rates[:, -1:],
            "flip": rates,
            "gained": (flips & ~ref).mean(axis=(2, 3)),
            "lost": (ref & ~flips).mean(axis=(2, 3)),
            "noisy_acc": accuracy,
            "delta_acc": accuracy - accuracy[:, -1:],
            "prob_change": shift.mean(axis=2, dtype=np.float64),
        },
    }
    return with_crossings(result, flips)
