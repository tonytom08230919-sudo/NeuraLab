"""Detailed sample-level and dataset-level observations of the same counterfactual."""

from __future__ import annotations

import numpy as np
import torch

from .affine import capture_affine
from .interventions import Prepared, first_linear, prepare
from .metrics import cpu, decision_section, paired_metrics, perturb, spectrum, subset
from .models import matrix, weight_module
from .runtime import source_identity


def probe_input(session, opt):
    data = session.data
    row = int(opt.get("row", data.splits["val"][0]))
    if not 0 <= row < len(data.x):
        raise ValueError("样本行号越界。")
    x = data.x[row : row + 1].to(session.device)
    xp = x.clone()
    if opt.get("draw"):
        spec = opt["draw"]
        ix = int(spec["index"])
        if not 0 <= ix < int(spec["params"]["directions"]):
            raise ValueError("方向编号不在本次测量范围内。")
        xp = perturb(x, data, spec["params"], [row])[0][:, ix].clone()
    if opt.get("plane_delta") is not None:
        if data.plane is None:
            raise ValueError("样本所在平面未知。")
        dv = np.asarray(opt["plane_delta"], dtype="float32") @ data.plane.T
        xp = xp + torch.as_tensor(dv, device=x.device)
    for key, val in (opt.get("delta") or {}).items():
        if not 0 <= int(key) < x.numel():
            raise ValueError("输入坐标越界。")
        xp.view(-1)[int(key)] += float(val)
    if opt.get("random_radius", 0):
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(opt.get("seed", 823))))
        xp += (noise / noise.norm().clamp_min(1e-12)).to(x) * float(opt["random_radius"])
    if "bounds" in data.meta:
        xp.clamp_(*data.meta["bounds"])
    if not torch.isfinite(xp).all():
        raise ValueError("输入含非有限值。")
    return row, x, xp


def _forward(v, x, layer, target, ref, clean=None):
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), capture_affine(v.net, layer) as affine, v.applied(clean) as features:
        scores = v.net(x)
        margin = scores[0, target] - scores[0, ref]
        acts = {"input": x, **features}
        valid = {k: a for k, a in acts.items() if a.requires_grad}
        op = weight_module(v.net, layer)
        params = {k: p for k, p in op.named_parameters() if p.requires_grad}
        values = list(valid.values()) + list(params.values())
        grad = (
            torch.autograd.grad(margin, values, allow_unused=True)
            if margin.requires_grad and values
            else [None] * len(values)
        )
        ag = dict(zip(valid, grad[: len(valid)]))
        pg = dict(zip(params, grad[len(valid) :]))
        partials = {}
        for name, a in acts.items():
            g = ag.get(name)
            partials[name] = {
                "value": cpu(a[0]),
                "norm": float(a.detach().norm()),
                "grad": cpu(g[0]) if g is not None else None,
                "gnorm": float(g.norm()) if g is not None else None,
            }
        out = {
            "margin": float(margin.detach()),
            # Map keys are sorted for serialization. Preserve actual hook order separately.
            "calls": list(features),
            "logits": cpu(scores[0]),
            "prob": cpu(scores[0].softmax(0)),
            "pred": int(scores[0].argmax()),
            "features": partials,
            "affine": affine,
            "grad": {k: cpu(g) for k, g in pg.items() if g is not None},
        }
    return out, {key: a.detach() for key, a in features.items()}


def trace_sample(session, v, layer, opt=None):
    opt = opt or {}
    row, x, xp = probe_input(session, opt)
    base = Prepared(session.net, [], [])
    with torch.no_grad():
        ranking = session.net(x)[0].argsort(descending=True).tolist()
    target = int(opt["target"]) if opt.get("target", -1) >= 0 else ranking[0]
    ref = int(opt["ref"]) if opt.get("ref", -1) >= 0 else next(r for r in ranking if r != target)
    if target == ref or max(ref, target) >= len(ranking):
        raise ValueError("目标类别与参照类别须为不同且有效的编号。")
    clean, activations = _forward(base, x, layer, target, ref)
    pert = _forward(base, xp, layer, target, ref)[0] if not torch.equal(x, xp) else clean
    edit = _forward(v, xp, layer, target, ref, activations)[0] if v.log else pert
    baseline_gap = clean["margin"] - pert["margin"]
    shift = edit["margin"] - pert["margin"]
    comparisons = []
    for key in dict.fromkeys([*clean["features"], *pert["features"], *edit["features"]]):

        def diff(a, b, key=key):
            left, right = a["features"].get(key), b["features"].get(key)
            if left is None or right is None or left["value"].shape != right["value"].shape:
                return None
            return float(np.linalg.norm((left["value"] - right["value"]).ravel()))

        comparisons.append(
            {
                "layer": key,
                "perturbation": diff(clean, pert),
                "intervention": diff(pert, edit),
                "total": diff(clean, edit),
            }
        )
    return {
        "row": row,
        "id": str(session.data.ids[row]),
        "label": int(session.data.y[row]),
        "target": target,
        "ref": ref,
        "base": clean,
        "perturbed": pert,
        "edit": edit,
        "input_delta": float((xp - x).norm()),
        "change": shift,
        "recovery": shift / baseline_gap if abs(baseline_gap) > 1.0e-6 else None,
        "comparisons": comparisons,
    }


def layer_data(net, key):
    op = weight_module(net, key)
    w = matrix(op)
    bias = getattr(op, "bias", None)
    return {
        "stats": spectrum(w),
        "w": cpu(w) if w is not None else None,
        "bias": cpu(bias) if isinstance(bias, torch.Tensor) else None,
        "original_shape": list(op.weight.shape) if w is not None else [],
        "parameters": sum(p.numel() for p in op.parameters()),
        "bytes": sum(p.numel() * p.element_size() for p in op.parameters()),
    }


def _check_paired_event(trace, sample, operations, state):
    """Flag batch-size/numeric differences when following a measured ray into the inspector."""
    expected = (sample.get("draw") or {}).get("expected")
    if not expected or operations != expected["operations"]:
        return
    if sample.get("random_radius") or sample.get("delta") or sample.get("plane_delta") is not None:
        return
    checks = {
        "state": not expected.get("state") or expected["state"] == state,
        "clean": expected["clean"] == trace["base"]["pred"],
        "perturbed": expected["perturbed"] == trace["perturbed"]["pred"],
        "edit": expected["edit"] == trace["edit"]["pred"],
        "radius": bool(np.isclose(expected["radius"], trace["input_delta"], rtol=1e-5, atol=1e-7)),
    }
    trace["event_check"] = {"matched": all(checks.values()), "checks": checks, "expected": expected}


def inspect(session, request, *, cancel=None):
    layer = request["layer"]
    operations = request.get("operations", [])
    v = prepare(session.net, operations, session.data)
    opts = dict(request.get("sample") or {})
    if "row" not in opts:
        opts["row"] = int(subset(session, request.get("probe"))[1][0])
    elif int(opts["row"]) not in session.data.splits[subset(session, request.get("probe"))[0]["split"]]:
        raise ValueError("所选样本与当前数据划分不符，请重新选择。")
    trace = trace_sample(session, v, layer, opts)
    state = session.state_hash()
    _check_paired_event(trace, opts, operations, state)
    base = layer_data(session.net, layer)
    edited = layer_data(v.net, layer) if v.log else base
    q = dict(request.get("probe", {}))
    preview = bool(request.get("preview"))
    if preview:
        q.update(max_samples=min(int(q.get("max_samples") or 192), 192), jacobian=False)
    metrics = paired_metrics(session, v, q, cancel=cancel)
    section = decision_section(
        session, v, metrics["rows"], 76 if preview else 155, trace["target"], trace["ref"]
    )
    return {
        "run": session.rid,
        "step": session.step,
        "layer": layer,
        "preview": preview,
        "operations": v.log,
        "request": request,
        "trace": trace,
        "base": base,
        "edit": edited,
        "metrics": metrics,
        "section": section,
        "total": len(session.data.splits[metrics["params"]["split"]]),
        "can_project": (session.data.plane is not None and first_linear(session.net, layer)),
        "parameters": sum(p.numel() for p in v.net.parameters()),
        "base_parameters": sum(p.numel() for p in session.net.parameters()),
        "state": state,
        "data_hash": session.data.fingerprint(),
        "verification": session.verification,
        "calculated_with": source_identity(),
    }
