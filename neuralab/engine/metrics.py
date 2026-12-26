"""Paired, finite-radius perturbations and exact probability Jacobian norms."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .interventions import Prepared


def cpu(x):
    # A CPU view of a parameter would otherwise change when training resumes.
    return x.detach().to(device="cpu", copy=True).numpy()


def subset(session, options):
    params = {**session.cfg["probe"], **(options or {})}
    params["sampler"] = "pcg64-row-v1"
    data = session.data
    if int(params.get("max_samples", 0)) < 0 or not 0 <= int(params["seed"]) < 2**63:
        raise ValueError("请检查样本数和随机种子。")
    rows = data.section(params["split"], int(params.get("max_samples", 0)), int(params["seed"]))
    return params, rows


def probe_batch_size(data, directions):
    """Use identical forward shapes across standalone probes, grids and replay."""
    d = int(directions)
    if not 1 <= d <= 512:
        raise ValueError("扰动方向数须为 1–512。")
    return max(1, min(512, 4096 // d, 4_000_000 // (data.x[0].numel() * d)))


def unit_directions(x, data, params, rows):
    """Key directions by frozen row and seed so previews and scans share exact draws.

    PCG64 is indexed by (row << 64) | seed. Increasing the direction count keeps
    the original prefix. Floating point products may differ slightly across devices.
    """
    n = len(x)
    d = int(params.get("directions", 8))
    if not 1 <= d <= 512:
        raise ValueError("扰动方向数须为 1–512。")
    dim = x[0].numel()
    if dim * d * n > 80_000_000 or len(rows) != n:
        raise ValueError("请减少扰动方向数或核对行号。")
    raw = np.empty((n, d, dim), dtype=np.float32)
    for i, row in enumerate(rows):
        key = (int(row) << 64) | int(params["seed"])
        generator = np.random.Generator(np.random.PCG64(key))
        generator.standard_normal((d, dim), dtype=np.float32, out=raw[i])
    noise = torch.from_numpy(raw).to(x)
    space = params.get("space", "all")
    if space != "all":
        if space not in ("normal", "tangent", "plane"):
            raise ValueError("未知的扰动空间。")
        if data.plane is None or (space == "normal" and dim == 2):
            raise ValueError("当前数据没有此方向空间，请选择全空间扰动。")
        q = torch.as_tensor(data.plane, device=x.device, dtype=x.dtype)
        tangent = (noise @ q) @ q.T
        noise = noise - tangent if space == "normal" else tangent
    return F.normalize(noise, dim=-1)


def apply_radius(x, data, unit, radius):
    """Return clipped inputs and realized lengths, which need not equal the nominal radius."""
    if radius < 0 or not math.isfinite(radius):
        raise ValueError("请检查扰动半径。")
    # Scale into a fresh buffer and reuse it for the sum. Neither the shared
    # unit directions nor the clean input may be modified by a radius sweep.
    perturbed = (unit * radius).reshape(unit.shape[:2] + x.shape[1:])
    perturbed.add_(x[:, None])
    if "bounds" in data.meta:
        perturbed.clamp_(*data.meta["bounds"])
    radii = (perturbed - x[:, None]).flatten(2).norm(dim=2)
    return perturbed, radii


def perturb(x, data, params, rows):
    return apply_radius(x, data, unit_directions(x, data, params, rows), float(params["epsilon"]))


def jacobian_norm(view, baseline, x):
    """Frobenius norm of ∂softmax(f(x))/∂x per row, for row-independent classifiers."""
    with torch.enable_grad():
        z = x.detach().clone().requires_grad_(True)
        probs = view.predict(z, baseline, x).softmax(1)
        squares = z.new_zeros(len(x))
        if not probs.requires_grad:
            return squares
        for i in range(probs.shape[1]):
            grad = torch.autograd.grad(
                probs[:, i].sum(), z, retain_graph=i + 1 < probs.shape[1], allow_unused=True
            )[0]
            if grad is not None:
                squares += grad.flatten(1).square().sum(1)
    return squares.detach().sqrt()


def reduce_samples(values):
    result = {"n": len(values["label"])}
    for key in ("correct", "loss", "flip", "noisy_correct", "radius", "prob_change", "jacobian"):
        if key in values:
            result[{"correct": "acc", "noisy_correct": "noisy_acc"}.get(key, key)] = float(
                np.asarray(values[key], dtype=np.float64).mean()
            )
    return result


@torch.no_grad()
def paired_metrics(session, view=None, options=None, *, detail=True, cancel=None):
    """Every model receives exactly the same perturbed tensors and sample order."""
    params, rows = subset(session, options)
    data = session.data
    d = int(params["directions"])
    batch = probe_batch_size(data, d)
    base = Prepared(session.net, [], [])
    views = [base]
    if view is not None and (view.net is not session.net or view.dynamic):
        views.append(view)
    per = [{} for _ in views]
    for start in range(0, len(rows), batch):
        if cancel and cancel():
            raise InterruptedError("已停止计算。")
        x, y = data.take(rows[start : start + batch], session.device)
        xp, radii = perturb(x, data, params, rows[start : start + batch])
        for v, out in zip(views, per):
            logits = v.predict(x, session.net)
            probs = logits.softmax(1)
            if not torch.isfinite(probs).all():
                raise ValueError("模型产生非有限概率。")
            noisy = v.predict(
                xp.flatten(0, 1), session.net, x.repeat_interleave(d, dim=0) if v.patches else None
            )
            noisy = noisy.view(len(x), d, -1)
            if not torch.isfinite(noisy).all():
                raise ValueError("扰动后产生了非有限的分类分数。")
            pred, predp = logits.argmax(-1), noisy.argmax(-1)
            flip = (predp != pred[:, None]).float()
            acc = (predp == y[:, None]).float()
            change = (noisy.softmax(-1) - probs[:, None]).norm(dim=-1)
            fields = {
                "label": y,
                "pred": pred,
                "correct": (pred == y),
                "loss": F.cross_entropy(logits, y, reduction="none"),
                "flip": flip.mean(1),
                "noisy_correct": acc.mean(1),
                "radius": radii.mean(1),
                "prob_change": change.mean(1),
            }
            if detail:
                fields.update(
                    prob=probs, logits=logits, flips=flip.bool(), noisy_pred=predp, actual_radii=radii
                )
            if params.get("jacobian", False):
                fields["jacobian"] = jacobian_norm(v, session.net, x)
            for k, tensor in fields.items():
                out.setdefault(k, []).append(cpu(tensor))
    arrays = [{k: np.concatenate(v) for k, v in out.items()} for out in per]
    a, b = arrays[0], arrays[-1]
    changed = b["pred"] != a["pred"]
    result = {
        "params": params,
        "rows": rows,
        "ids": data.ids[rows],
        "base": reduce_samples(a),
        "edit": reduce_samples(b),
        "changed": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
    }
    correct = a["correct"]
    if correct.any():
        result["originally_correct"] = {
            name: reduce_samples({k: v[correct] for k, v in values.items()})
            for name, values in (("base", a), ("edit", b))
        }
    if detail:
        result.update(clean=a, modified=b)
    return result


def spectrum(weight):
    if weight is None:
        return {}
    w = weight.detach().to("cpu", torch.float64)
    values = torch.linalg.svdvals(w)
    sq = values.square()
    normalized = sq / sq.sum().clamp_min(1e-30)
    tol = float(values[0]) * max(w.shape) * torch.finfo(weight.dtype).eps
    freq = values / values.sum().clamp_min(1e-30)
    erank = float((-(freq * freq.clamp_min(1e-30).log()).sum()).exp()) if values[0] > 0 else 0.0
    return {
        "singular": cpu(values),
        "energy": cpu(normalized.cumsum(0)),
        "frobenius": float(w.norm()),
        "rank": int((values > tol).sum()),
        "tolerance": tol,
        "stable_rank": float(sq.sum() / sq[0].clamp_min(1e-30)),
        "entropy_rank": erank,
        "min": float(w.min()),
        "max": float(w.max()),
        "std": float(w.std(unbiased=False)),
        "mean": float(w.mean()),
        "shape": list(w.shape),
        "size": w.numel(),
    }


def class_slice(data, rows, ref):
    """Get a 2-D affine section. Unknown coordinates are fixed at the training mean."""
    if len(data.shape) != 1 or data.x.shape[1] < 2:
        return None
    if data.plane is not None:
        q = data.plane
        center = data.center
        labels = ["z₁", "z₂"] if data.meta["kind"] == "plane" else ["x₁", "x₂"]
    else:
        if not hasattr(data, "_section"):
            xx = data.x[data.splits["train"][:1024]].numpy()
            if xx.size > 12_000_000:
                return None
            center = xx.mean(0)
            _, _, vh = np.linalg.svd(xx - center, full_matrices=False)
            data._section = (vh[:2].T.copy(), center)
        q, center = data._section
        labels = ["PC1", "PC2"]
    points = (data.x[rows].numpy() - center) @ q
    train = (data.x[data.splits["train"]].numpy() - center) @ q
    lower, upper = train.min(0), train.max(0)
    size = np.maximum(upper - lower, 0.1)
    lower, upper = (
        np.minimum(lower - 0.09 * size, points.min(0)),
        np.maximum(upper + 0.09 * size, points.max(0)),
    )
    return {
        "q": q,
        "center": center,
        "coords": points,
        "low": lower,
        "high": upper,
        "axes": labels,
        "slice": bool(data.shape[0] > 2),
        "exact": data.plane is not None and data.meta.get("off_noise", 0.0) == 0.0,
    }


@torch.no_grad()
def decision_section(session, view, rows, resolution=125, target=1, ref=0):
    data = session.data
    plane = class_slice(data, rows, ref)
    if plane is None:
        return None
    nx, ny = int(resolution), max(48, int(resolution * 0.72))
    gx, gy = [
        np.linspace(a, b, k, dtype=np.float32) for a, b, k in zip(plane["low"], plane["high"], [nx, ny])
    ]
    grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    if data.classes == 2:
        target, ref = 1, 0

    def run(v):
        scores = []
        for unit in np.array_split(grid, max(1, math.ceil(len(grid) * data.shape[0] / 1_000_000))):
            x = torch.from_numpy(unit @ plane["q"].T + plane["center"]).to(session.device)
            logits = v.predict(x, session.net)
            scores.append((logits[:, target] - logits[:, ref]).cpu().numpy())
        return np.concatenate(scores).reshape(ny, nx)

    orig = run(Prepared(session.net, [], []))
    edited = run(view) if view.log else orig
    return {**plane, "base": orig, "edit": edited, "gx": gx, "gy": gy, "target": target, "ref": ref}
