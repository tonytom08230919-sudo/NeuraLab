"""Versioned experiment descriptions, shared by the desktop and worker."""

from __future__ import annotations

import json
import os
import site
import sys
from pathlib import Path

from . import SCHEMA

ROOT = Path(__file__).resolve().parent.parent


def _writable_root(root):
    """Keep existing source libraries in place. Installed wheels may be read-only."""
    if (root / "pyproject.toml").is_file() and (root / "Start-NeuraLab.cmd").is_file():
        return root
    if os.name == "nt":
        parent = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        parent = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(parent) / "NeuraLab"


def guide_path():
    """Resolve F1 help for a source checkout, --target, virtualenv or user install."""
    guide = "工作台指南.md"
    if ROOT == DATA_ROOT:
        return ROOT / "docs" / guide
    for base in (ROOT, Path(sys.prefix), Path(site.getuserbase())):
        path = base / "share" / "neuralab" / guide
        if path.is_file():
            return path
    return ROOT / "share" / "neuralab" / guide


DATA_ROOT = _writable_root(ROOT)
DEFAULT_LAB = DATA_ROOT / "labdata"

DATASETS = {
    "moons": "双月",
    "spirals": "双螺旋",
    "rings": "同心圆",
    "plane": "高维嵌入",
    "mnist": "MNIST",
    "csv": "CSV 表格",
    "numpy": "NumPy 数组",
    "images": "图像目录",
}
ACTIVATIONS = ["relu", "tanh", "gelu", "silu", "sigmoid", "identity"]
NODE_TYPES = [
    "dense",
    "conv",
    "flatten",
    "maxpool",
    "avgpool",
    "globalpool",
    "dropout",
    "batchnorm",
    "activation",
    "add",
    "concat",
    "identity",
]
SPLITS = {"val": "验证集", "test": "测试集", "train": "训练集"}


def lab_root() -> Path:
    return Path(os.getenv("NEURALAB_HOME", str(DEFAULT_LAB))).expanduser().resolve()


def mlp(widths=(64, 64), activation="tanh", dropout=0.0):
    layers = [{"type": "flatten"}]
    for width in widths:
        layers.append({"type": "dense", "units": int(width), "activation": activation})
        if dropout:
            layers.append({"type": "dropout", "p": float(dropout)})
    layers.append({"type": "dense", "units": 0})
    return {"kind": "graph", "layers": layers}


def cnn(residual=False):
    layers = [{"type": "conv", "units": 16, "kernel": 3, "activation": "relu"}]
    if residual:
        layers.extend(
            [{"type": "conv", "units": 16, "kernel": 3}, {"type": "add", "source": 1, "activation": "relu"}]
        )
    layers.extend(
        [
            {"type": "maxpool", "kernel": 2},
            {"type": "conv", "units": 32, "kernel": 3, "activation": "relu"},
            {"type": "maxpool", "kernel": 2},
            {"type": "flatten"},
            {"type": "dense", "units": 64, "activation": "relu"},
            {"type": "dense", "units": 0},
        ]
    )
    return {"kind": "graph", "layers": layers}


def default_config():
    return {
        "schema": SCHEMA,
        "name": "双月 · 降秩实验",
        "data": {
            "kind": "moons",
            "n": 1600,
            "seed": 42,
            "noise": 0.13,
            "dim": 64,
            "off_noise": 0.0,
            "source": "moons",
            "standardize": False,
        },
        "model": mlp(),
        "train": {
            "seed": 7,
            "device": "auto",
            "lr": 0.008,
            "batch": 96,
            "steps": 260,
            "optimizer": "adam",
            "decay": 0.0,
            "interval": 0,
            "validate_every": 10,
            "deterministic": True,
            "cudnn_tf32": False,
        },
        "probe": {
            "epsilon": 0.12,
            "directions": 8,
            "seed": 823,
            "space": "all",
            "split": "val",
            "max_samples": 0,
        },
    }


def json_text(value, pretty=False) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
    )
