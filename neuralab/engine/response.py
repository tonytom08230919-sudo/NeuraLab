"""A paired rank × radius design with replayable discordant perturbation events."""

from __future__ import annotations

import math

import numpy as np
import torch

from .interventions import prepare
from .metrics import paired_metrics, subset
from .models import matrix, weight_module
from .scans import _tick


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
    if n * d * nr * nk > 12_000_000:
        raise ValueError("逐方向配对超过 1,200 万项。请缩小网格、方向数或样本上限。")
    y = session.data.y[rows].numpy()
    data_rows = session.data.ids[rows]
    clean = np.empty((nk, n), dtype=np.int16)
    noisy = np.empty((nr, nk, n, d), dtype=np.int16)
    lengths = np.empty((nr, n, d), dtype=np.float32)
    shift = np.empty((nr, nk, n), dtype=np.float32)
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
    flips = noisy != clean[None, :, :, None]
    ref = flips[:, -1:]
    rates = flips.mean(axis=(2, 3))
    accuracy = (noisy == y[None, None, :, None]).mean(axis=(2, 3))
    return {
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
