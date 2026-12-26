"""Scoped PyTorch settings and reproducibility utilities."""

import functools
import hashlib
import os
import platform
import random
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

from neuralab import __version__


def setup():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")


def device_for(choice):
    chosen = ("cuda" if torch.cuda.is_available() else "cpu") if choice == "auto" else choice
    if str(chosen).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("此环境无法使用 CUDA。可选择 CPU 创建新实验。")
    return torch.device(chosen)


def deterministic(enabled):
    torch.use_deterministic_algorithms(bool(enabled))
    torch.backends.cudnn.deterministic = bool(enabled)


def configure(train):
    """The cuDNN convolution precision switch is independent of torch matmul precision."""
    deterministic(train.get("deterministic", True))
    torch.backends.cudnn.allow_tf32 = bool(train.get("cudnn_tf32", False))
    torch.set_float32_matmul_precision("highest")


@functools.lru_cache(maxsize=1)
def _driver():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            check=True,
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


@functools.lru_cache(maxsize=1)
def core_digest():
    """Identify calculation sources independent of install directory and line endings."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    files = [
        root / f
        for f in (
            "__init__.py",
            "config.py",
            "store.py",
            "pathways.py",
            "neighbors.py",
            "stats.py",
            "crossings.py",
        )
    ]
    for f in sorted(
        [*files, *(root / "engine").glob("*.py")], key=lambda p: p.relative_to(root).as_posix()
    ):
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def _read_revision(root):
    """Best-effort Git provenance. Ignore parent repositories and unrelated working files."""
    if not (root / ".git").exists():
        return None

    def git(*args):
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            env={k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.stdout.strip()

    try:
        git("ls-files", "--error-unmatch", "--", "neuralab/engine/runtime.py")
        commit = git("rev-parse", "--verify", "HEAD").decode("ascii")
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            return None
        dirty = git("status", "--porcelain=v1", "--untracked-files=normal", "--", "neuralab")
        return {"commit": commit, "neuralab_dirty": bool(dirty)}
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


@functools.lru_cache(maxsize=1)
def _worker_revision():
    # Snapshot once with the loaded code, never spawn Git for each slider event.
    return _read_revision(Path(__file__).resolve().parents[2])


def source_identity():
    revision = _worker_revision()
    return {
        "neuralab": __version__,
        "calculation_sources_sha256": core_digest(),
        "git": dict(revision) if revision else None,
    }


def environment(device):
    return {
        **source_identity(),
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "driver": _driver() if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "gpu_memory": torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else None,
        "processor": platform.processor(),
        "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
        "system": platform.platform(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "precision": torch.get_float32_matmul_precision(),
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cpu_threads": torch.get_num_threads(),
    }


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def rng_state(device):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], torch.from_numpy(state[1].astype(np.int64)), *state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np_state[1].numpy().astype(np.uint32), *np_state[2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def hash_state(obj):
    """Canonical digest of numerical state, independent of .pt zip containers."""
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            t = item.detach().cpu().contiguous()
            h.update(str((tuple(t.shape), t.dtype)).encode())
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                h.update(repr(key).encode())
                add(item[key])
        elif isinstance(item, (list, tuple)) and len(item) < 128:
            for value in item:
                add(value)
        else:
            h.update(repr(item).encode())
        h.update(b"\x00")

    add(obj)
    return h.hexdigest()
