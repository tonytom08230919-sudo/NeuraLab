"""Descriptive uncertainty across paired training runs, with no dependency on Torch or Qt."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

BOOTSTRAP_SEED = 61123
DRAWS = 20_000


@lru_cache(maxsize=512)
def paired_interval(differences: tuple[float, ...]) -> tuple[float, float] | None:
    """Pointwise percentile interval; inputs are one contrast per paired training seed."""
    n = len(differences)
    if n < 2:
        return None
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("配对差值必须是一列有限的数。")
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    means = np.empty(DRAWS, dtype=np.float64)
    chunk = max(1, 250_000 // n)
    for start in range(0, DRAWS, chunk):
        part = means[start : start + chunk]
        indices = rng.integers(n, size=(len(part), n))
        part[:] = values[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def rank_statistics(study):
    """All available complete A,B,C triples at each rank, matching the default desktop filter."""
    for level in study.get("summary", {}).get("levels", []):
        for stage, suffix in (("start", "_before_"), ("end", "_")):
            for mode in ("B", "C"):
                for metric in ("acc", "flip", "noisy_acc", "loss"):
                    key = mode + suffix + metric
                    scale = 100 if metric != "loss" else 1
                    values = tuple(r[key] * scale for r in level["differences"])
                    bounds = paired_interval(values)
                    yield {
                        "rank": level["level"],
                        "stage": stage,
                        "contrast": mode + "-A",
                        "metric": metric,
                        "n": len(values),
                        "unit": "pp" if scale == 100 else "nats",
                        "mean": float(np.mean(values)) if values else None,
                        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        "lower": bounds[0] if bounds else None,
                        "upper": bounds[1] if bounds else None,
                        "method": "paired_percentile_95",
                        "draws": DRAWS,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    }
