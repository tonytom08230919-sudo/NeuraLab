"""Discrete first changes along matched rays. Pure NumPy for workers and archived Qt views."""

from __future__ import annotations

import numpy as np

PAIR_GROUPS = ("earlier", "later", "same", "only_edit", "only_base", "neither")


def with_crossings(result, flips=None):
    """Derive from recorded labels only. Never rewrite a historical observation.

    first_flip_index[k, n, d] is an index into the ordered nominal radii, or -1
    when unobserved. No behavior between measurements is assumed. All rates use
    the same denominator N*D, including rays with no change inside the grid.
    """
    if "first_flip_index" in result:
        return result
    if flips is None:
        flips = result["noisy_pred"] != result["clean_pred"][None, :, :, None]
    nr, nk, n, d = flips.shape
    if not n or not d or nr != len(result["radii"]) or nk != len(result["ranks"]):
        raise ValueError("配对预测与扫描网格不一致。")
    radii = np.asarray(result["radii"])
    if not np.isfinite(radii).all() or radii[0] != 0 or not (np.diff(radii) > 0).all():
        raise ValueError("半径须从零开始并严格递增。")
    first = np.full((nk, n, d), -1, dtype=np.int16)
    hits = np.empty((nr, nk), dtype=np.int64)
    for i, changed in enumerate(flips):
        new = changed & (first == -1)
        first[new] = i
        hits[i] = new.sum(axis=(1, 2))
    cumulative = hits.cumsum(axis=0)
    ever = cumulative / (n * d)
    base = result["base_index"]
    summary = {
        **result["summary"],
        "first_flip": hits / (n * d),
        "ever_flip": ever,
        "delta_ever_flip": ever - ever[:, [base]],
        "returned": (cumulative - flips.sum(axis=(2, 3))) / (n * d),
    }
    return {
        **result,
        "first_flip_index": first,
        "crossing_spec": {
            "axes": ["rank", "sample", "direction"],
            "index_into": "radii",
            "unobserved": -1,
            "reference": "each model's own clean class",
            "denominator": n * d,
        },
        "summary": summary,
    }


def pair_mask(result, j, group="all", same_clean=False):
    """Return a [sample, direction] mask, distinguishing ties from censoring."""
    base = result["base_index"]
    t, b = result["first_flip_index"][j], result["first_flip_index"][base]
    if group == "all":
        mask = np.ones(t.shape, dtype=bool)
    elif group == "earlier":
        mask = (t >= 0) & (t < b)
    elif group == "later":
        mask = (b >= 0) & (b < t)
    elif group == "same":
        mask = (t >= 0) & (t == b)
    elif group == "only_edit":
        mask = (t >= 0) & (b < 0)
    elif group == "only_base":
        mask = (b >= 0) & (t < 0)
    elif group == "neither":
        mask = (t < 0) & (b < 0)
    elif group == "returned":
        mask = np.zeros(t.shape, dtype=bool)
        for i, pred in enumerate(result["noisy_pred"][:, j]):
            mask |= (t >= 0) & (t < i) & (pred == result["clean_pred"][j, :, None])
    else:
        raise ValueError(f"未知的配对筛选条件 {group}。")
    if same_clean:
        mask &= (result["clean_pred"][j] == result["clean_pred"][base])[:, None]
    return mask


def selected_rates(result, j, mask):
    """Endpoint and cumulative rates for a fixed subset of sample/direction pairs."""
    n = int(mask.sum())
    if not n:
        raise ValueError("当前筛选没有匹配的方向。")
    if n == mask.size:
        return tuple(result["summary"][key][:, j] for key in ("flip", "ever_flip"))
    t = result["first_flip_index"][j]
    freq = np.bincount(t[mask] + 1, minlength=len(result["radii"]) + 1)
    clean = result["clean_pred"][j, :, None]
    now = [np.count_nonzero((p != clean) & mask) for p in result["noisy_pred"][:, j]]
    return np.asarray(now) / n, np.cumsum(freq[1:]) / n


def paired_counts(result):
    """Disjoint groups per rank. The returned subset can overlap any observed group."""
    base = result["base_index"]
    for j, rank in enumerate(result["ranks"]):
        for same_clean in (False, True):
            matched = result["clean_pred"][j] == result["clean_pred"][base]
            n = int(matched.sum()) if same_clean else len(matched)
            d = result["first_flip_index"].shape[-1]
            yield {
                "rank": rank,
                "baseline": j == base,
                "same_clean_only": same_clean,
                "samples": n,
                "directions_per_sample": d,
                "pairs": n * d,
                **{
                    group: int(pair_mask(result, j, group, same_clean).sum())
                    for group in (*PAIR_GROUPS, "returned")
                },
            }
