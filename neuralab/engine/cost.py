"""Direct measurements of a deployed parameterization, separate from an SVD preview."""

from __future__ import annotations

import time

import numpy as np
import torch
from safetensors.torch import save

from .models import Graph, graph_copy, replace_factors, weight_module

_FILE_LIMIT = 96 * 1024**2


@torch.no_grad()
def model_cost(net, x, *, repeats=7):
    """Wall time including launches, synchronized on CUDA; excludes host/device transfers."""
    params = list(net.parameters())
    weight_bytes = sum(p.numel() * p.element_size() for p in params)
    # A file may contain buffers and multiple names for a shared parameter.
    # Estimate its tensor payload before allocating any host-side copies.
    state = net.state_dict()
    file_bytes = None
    if sum(v.nbytes for v in state.values()) <= _FILE_LIMIT:
        file_bytes = len(save({k: v.detach().cpu().contiguous().clone() for k, v in state.items()}))
    result = {
        "weights": sum(p.numel() for p in params),
        "trainable": sum(p.numel() for p in params if p.requires_grad),
        "bytes": weight_bytes,
        "file_bytes": file_bytes,
        "batch": len(x),
        "device": str(x.device),
        "repeats": repeats,
        "warmup": 3,
    }
    for _ in range(3):
        net(x)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
        start_memory = torch.cuda.memory_allocated(x.device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        net(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    result.update(
        latency_ms=float(np.median(samples)),
        timings_ms=samples,
        peak_delta_bytes=(torch.cuda.max_memory_allocated(x.device) - start_memory) if x.is_cuda else None,
    )
    return result


@torch.no_grad()
def deploy_cost(original, dense, layer, k, x):
    """Benchmark actual factors only when supported and smaller than dense storage."""
    op = weight_module(dense, layer)
    w = op.weight.flatten(1)
    candidate = dense
    mode = "dense"
    error = 0.0
    if (
        isinstance(original, Graph)
        and isinstance(op, (torch.nn.Linear, torch.nn.Conv2d))
        and 0 < k * sum(w.shape) < w.numel()
    ):
        candidate = graph_copy(original)
        replace_factors(candidate, layer, k)
        a, b = dense(x), candidate(x)
        error = float((a - b).abs().max())
        if not torch.allclose(a, b, atol=2.0e-5, rtol=1.0e-4):
            # Keep the measured dense layout if the deployed candidate differs.
            # Its hypothetical factor count must not be reported as a measured cost.
            return {
                **model_cost(dense, x),
                "mode": "dense",
                "max_logit_difference": error,
                "fallback": "双因子起点超出容差，已实测稠密截断。请检查卷积 TF32 等精度设置。",
            }
        mode = "factors"
    return {**model_cost(candidate, x), "mode": mode, "max_logit_difference": error}
