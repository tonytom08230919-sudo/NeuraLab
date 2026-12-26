"""Single-unit arithmetic over captured tensors. No synthetic edges or inferred data path."""

from __future__ import annotations

import numpy as np

PAIRS = {"full": ("base", "edit"), "input": ("base", "perturbed"), "edit": ("perturbed", "edit")}


def captured(result, key):
    values = result["trace"][key].get("affine")
    if values is None:
        raise ValueError("这份旧记录未保存线性层的实测输入。可从同一步重新测量。")
    if "reason" in values:
        raise ValueError(values["reason"])
    return values


def available(result, comparison):
    a, b = PAIRS[comparison]
    first, second = captured(result, a), captured(result, b)
    for item in ("x", "z"):
        if first[item].shape != second[item].shape:
            raise ValueError("两次调用的形状不同，无法逐项配对。请在删除前后各建一条分支分别观察。")
    if first["kind"] != second["kind"]:
        raise ValueError("两次调用的线性算子类型不同。")
    return first["z"].shape


def _operand(info, i, pos, count):
    x = info["x"]
    if info["kind"] == "dense":
        return x.astype(np.float64), np.arange(len(x))[:, None], np.ones(len(x), dtype=bool)
    # PyTorch flattens a kernel in the order channel, row, column. Indices of
    # padded zeros are retained but marked outside the support of the input.
    g = info["groups"]
    c, h, w = x.shape
    kh, kw = info["kernel"]
    kh_stride, kw_stride = info["stride"]
    ph, pw = info["padding"]
    dh, dw = info["dilation"]
    ci, rr, cc = np.unravel_index(np.arange(count), (c // g, kh, kw))
    ci = ci + (i // (len(info["z"]) // g)) * (c // g)
    rr = pos[0] * kh_stride - ph + rr * dh
    cc = pos[1] * kw_stride - pw + cc * dw
    valid = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    values = np.zeros(count, dtype=np.float64)
    values[valid] = x[ci[valid], rr[valid], cc[valid]]
    return values, np.column_stack((ci, rr, cc)), valid


def _terms(result, key, i, pos):
    info = captured(result, key)
    params = result["base" if key == "perturbed" else key]
    w = params["w"][i].astype(np.float64)
    a, coords, valid = _operand(info, i, pos, len(w))
    b = float(params["bias"][i]) if params["bias"] is not None else 0.0
    idx = (i, *pos)
    z = float(info["z"][idx])
    feature = result["trace"][key]["features"][result["layer"]]
    activation = float(feature["value"][idx])
    gradient = feature["grad"]
    grad = float(gradient[idx]) if gradient is not None else None
    terms = w * a
    predicted = float(terms.sum() + b)
    return {
        "weight": w,
        "input": a,
        "contribution": terms,
        "bias": b,
        "z": z,
        "activation": activation,
        "gradient": grad,
        "z_recomputed": predicted,
        "residual": z - predicted,
        "coordinates": coords,
        "valid": valid,
        "factored": info["factored"],
        "source": info["source"],
        "nonlinearity": info["activation"],
    }


def decompose(result, comparison="full", unit=0, pos=()):
    """Exact symmetric change of products, separated from the applied nonlinearity."""
    shape = available(result, comparison)
    if len(shape) != 1 + len(pos) or any(not 0 <= v < size for v, size in zip((unit, *pos), shape)):
        raise ValueError("请检查输出单元及空间位置。")
    left, right = PAIRS[comparison]
    a = _terms(result, left, unit, pos)
    b = _terms(result, right, unit, pos)
    if not np.array_equal(a["coordinates"], b["coordinates"]):
        raise ValueError("两次调用的输入坐标不对应。")
    weight_part = (b["weight"] - a["weight"]) * (a["input"] + b["input"]) / 2
    input_part = (a["weight"] + b["weight"]) * (b["input"] - a["input"]) / 2
    delta = b["contribution"] - a["contribution"]
    bias = b["bias"] - a["bias"]
    change = b["z"] - a["z"]
    reconstructed = float(weight_part.sum() + input_part.sum() + bias)
    t = result["trace"]
    return {
        "run": result["run"],
        "step": result["step"],
        "layer": result["layer"],
        "state": result["state"],
        "sample_id": t["id"],
        "row": t["row"],
        "target": t["target"],
        "ref": t["ref"],
        "unit": unit,
        "position": list(pos),
        "before": left,
        "after": right,
        "conditions": result["request"],
        "a": a,
        "b": b,
        "by_weight": weight_part,
        "by_input": input_part,
        "delta": delta,
        "delta_bias": bias,
        "delta_z": change,
        "reconstructed": reconstructed,
        "residual": change - reconstructed,
        "max_product_error": float(np.abs(delta - weight_part - input_part).max()),
    }
