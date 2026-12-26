"""Neighborhood diagnostics in actual activation and projected coordinates."""

from __future__ import annotations

import numpy as np


def distances(x, anchor):
    """Avoid allocating a second copy of a large flattened activation matrix."""
    origin = x[anchor].astype(np.float64)
    out = np.empty(len(x), dtype=np.float64)
    chunk = max(1, 1_000_000 // max(x.shape[1], 1))
    for i in range(0, len(x), chunk):
        d = x[i : i + chunk] - origin
        out[i : i + chunk] = np.sqrt(np.einsum("ij,ij->i", d, d))
    return out


def _rank(dist, rows, index):
    order = np.lexsort((rows, dist))
    order = order[order != index]
    rank = np.empty(len(dist), dtype=np.int64)
    rank[index] = 0
    rank[order] = np.arange(1, len(rows))
    return rank


def _recall(a, b):
    # A neighbor belongs to the intersection from threshold max(ra,rb) onward.
    return np.cumsum(np.bincount(np.maximum(a, b), minlength=len(a))[1:]) / np.arange(1, len(a))


def neighborhood(result, point):
    n = len(result["rows"])
    if n < 2 or not 0 <= point < n * result["views"]:
        raise ValueError("至少需要两个样本，选中点须在投影范围内。")
    view, j = divmod(point, n)
    tags = [("original", view), ("pc2", view), ("pc3", view)]
    if result["views"] == 2:
        tags.append(("other", 1 - view))
    out = {
        "index": j,
        "view": view,
        "layer": result["layer"],
        "rows": result["rows"],
        "ids": result["ids"],
        "labels": result["labels"],
        "source": {
            k: result.get(k) for k in ("run", "step", "state", "data_hash", "request", "target", "basis_id")
        },
        "max_k": min(n - 1, 128, max(1, 6_000_000 // result["features"].shape[1] - 1)),
    }
    for key, v in tags:
        section = slice(v * n, (v + 1) * n)
        coords = (
            result["xyz"][section, : int(key[-1])] if key.startswith("pc") else result["features"][section]
        )
        d = distances(coords, j)
        order = _rank(d, out["rows"], j)
        out[key] = {"distance": d, "rank": order}
        if key != "original":
            out[key]["overlap"] = _recall(out["original"]["rank"], order)
    return out


def local_spectrum(result, case, k):
    if not 1 <= k <= case["max_k"]:
        raise ValueError("超出近邻数量范围。")
    near = np.where(case["original"]["rank"] <= k)[0]
    rows = near + case["view"] * len(case["rows"])
    x = result["features"][rows].astype(np.float64)
    x -= x.mean(axis=0)
    eig = np.linalg.eigvalsh((x @ x.T) / k)[::-1].clip(min=0)
    total = eig.sum()
    others = near[near != case["index"]]
    return {
        "k": k,
        "indices": near,
        "eigenvalues": eig,
        "participation_ratio": float(total**2 / (eig @ eig)) if total > 1e-25 else None,
        "radius": float(case["original"]["distance"][near].max()),
        "same_class": float((case["labels"][others] == case["labels"][case["index"]]).mean()),
    }
