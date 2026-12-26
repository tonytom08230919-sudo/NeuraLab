"""Time fixed rank/radius scans. All measured arrays must match the supplied reference exactly."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PySide6.QtCore import QLockFile

from neuralab.config import lab_root
from neuralab.engine import runtime as rt
from neuralab.engine.response import response_map
from neuralab.engine.training import Session
from neuralab.store import Store, save_json

CASES = {
    "moons": (
        "L3",
        [1, 2, 3, 4, 6, 8, 16, 32],
        [0, 0.025, 0.05, 0.08, 0.12, 0.16, 0.25, 0.4],
        240,
        8,
        "all",
    ),
    "plane": ("L2", [1, 2, 4, 8], [0, 0.15, 0.3, 0.6, 0.9], 240, 16, "normal"),
    "digits_mlp": ("L2", [8, 16, 32], [0, 0.5, 1.25, 2.5], 512, 8, "all"),
    "cnn": ("L3", [4, 8, 16], [0, 0.5, 1.25, 2.5], 128, 8, "all"),
}


def signatures(result):
    arrays = {
        key: result[key]
        for key in (
            "rows",
            "ids",
            "labels",
            "clean_pred",
            "noisy_pred",
            "actual_radii",
            "prob_change",
            "clean_acc",
        )
    }
    for key in ("delta_flip", "flip", "gained", "lost", "noisy_acc", "delta_acc", "prob_change"):
        arrays["summary." + key] = result["summary"][key]

    def digest(a):
        h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    return {key: digest(v) for key, v in arrays.items()}


def measure(s, case, n, reference=None):
    layer, ranks, radii, limit, d, space = CASES[case]
    request = {
        "layer": layer,
        "ranks": ranks,
        "radii": radii,
        "probe": {"split": "val", "space": space, "max_samples": limit, "directions": d, "seed": 823},
    }
    spec = {"state": s.state_hash(), "data": s.data.fingerprint(), "request": request}
    if reference and spec != reference["spec"]:
        raise ValueError(f"{case}: state, dataset or protocol mismatch")
    expected = reference["arrays"] if reference else None
    durations = []
    peaks = []
    cuda = s.device.type == "cuda"
    for iteration in range(n + 2):
        if cuda:
            torch.cuda.synchronize(s.device)
            torch.cuda.reset_peak_memory_stats(s.device)
        t0 = time.perf_counter()
        result = response_map(s, request)
        if cuda:
            torch.cuda.synchronize(s.device)
        dt = (time.perf_counter() - t0) * 1000
        if iteration >= 2:
            durations.append(dt)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated(s.device))
        hashes = signatures(result)
        if expected is not None and hashes != expected:
            raise ValueError(
                f"{case}: different arrays {sorted(k for k, v in hashes.items() if v != expected.get(k))}"
            )
        expected = hashes
        if s.state_hash() != spec["state"]:
            raise ValueError("The baseline changed during evaluation.")
        shape = list(result["noisy_pred"].shape)
        del result
    return {
        "spec": spec,
        "arrays": expected,
        "shape": shape,
        "samples_ms": durations,
        "median_ms": float(np.median(durations)),
        "p90_ms": float(np.quantile(durations, 0.9)),
        "peak_allocated_bytes": max(peaks) if peaks else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--out", type=Path, default=Path("reports/response-benchmark.json"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("Provide at least one timed iteration.")
    if args.reference and args.reference.resolve() == args.out.resolve():
        parser.error("Use a different file to preserve the reference.")
    home = args.home.resolve()
    if not (home / "examples.json").exists():
        parser.error("Create a demo library first with python -m neuralab.demo --home <path>.")
    examples = json.loads((home / "examples.json").read_text("utf8"))["runs"]
    cases = args.cases or [name for name in CASES if name in examples]
    reference = json.loads(args.reference.read_text("utf8")) if args.reference else None
    if reference and set(cases) != set(reference["cases"]):
        parser.error("The case list must match the reference.")
    rt.setup()
    lock = QLockFile(str(home / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        raise SystemExit("Close the desktop using the selected demo library.")
    store = Store(home)
    try:
        results = {"warmup": 2, "iterations": args.iterations, "cases": {}}
        for key in cases:
            meta = examples[key]
            s = Session.open(store, meta["id"], meta["step"])
            if s.verification["kind"] == "failed" or s.state_hash() != meta["state"]:
                raise ValueError("The example snapshot does not match its manifest.")
            row = measure(s, key, args.iterations, reference["cases"][key] if reference else None)
            row["environment"] = rt.environment(s.device)
            results["cases"][key] = row
            print(
                key,
                row["shape"],
                round(row["median_ms"], 2),
                "ms",
                len(row["arrays"]),
                "arrays",
                flush=True,
            )
            del s
        if reference:
            results["reference_matches"] = True
        save_json(args.out, results)
    finally:
        store.close()
        lock.unlock()


if __name__ == "__main__":
    main()
