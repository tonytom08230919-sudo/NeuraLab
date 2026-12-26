"""Import an exported step and its initial checkpoint into a separate local run.

The loader never imports Python from the bundle. For an external model, its
original locally reviewed source must be present or explicitly re-selected.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from neuralab import SCHEMA
from neuralab.store import atomic_file, new_id

from .data import Samples
from .export import verify_export
from .models import build
from .runtime import hash_state
from .training import Session, normalise


def _history(path, step):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != step + 1:
        raise ValueError("训练记录数与导出步骤不符。")
    for index, row in enumerate(rows):
        if int(row["step"]) != index:
            raise ValueError("导出历史缺少连续的训练步。")
        row["step"] = index
        for k in ("acc", "loss", "lr", "v_acc", "v_loss", "elapsed"):
            row[k] = float(row[k]) if row.get(k) else None
        row["batch_hash"] = row.get("batch_hash") or None
    return rows


def restore_arrays(folder, prefix="analysis"):
    """Inverse of export._flatten. Numeric arrays remain non-executable data."""
    folder = Path(folder)
    tree = json.loads((folder / f"{prefix}.json").read_text(encoding="utf8"))
    with np.load(folder / f"{prefix}.npz", allow_pickle=False) as arrays:

        def visit(x):
            if isinstance(x, list):
                return [visit(a) for a in x]
            if isinstance(x, dict):
                if set(x) == {"npz", "shape", "dtype"}:
                    a = arrays[x["npz"]]
                    if str(a.dtype) != x["dtype"] or list(a.shape) != x["shape"]:
                        raise ValueError("分析数组与说明中的维度或类型不符。")
                    return a
                return {k: visit(v) for k, v in x.items()}
            return x

        return visit(tree)


def restore_run(store, folder, source=None):
    folder = Path(folder).resolve(strict=True)
    check = verify_export(folder)
    if check["bad"]:
        raise ValueError("导出文件校验失败。" + "、".join(check["bad"][:6]))
    manifest = json.loads((folder / "checksums.json").read_text("utf8"))
    required = {"experiment.json", "history.csv", "state.pt", "samples.npz"}
    if not required.issubset(manifest):
        raise ValueError(
            "恢复需要含完整样本与训练状态的实验导出目录。缺少 "
            + "、".join(sorted(required - set(manifest)))
        )
    record = json.loads((folder / "experiment.json").read_text("utf8"))
    step = int(record["exported_step"])
    cfg = normalise(record["config"])
    if "cudnn_tf32" not in record["config"]["train"]:
        cfg["train"]["cudnn_tf32"] = bool(record["env"].get("cudnn_tf32", True))
    src = record["id"]
    dataset = record["dataset"]
    samples = Samples.load(folder / "samples.npz", dataset)
    if cfg["model"]["kind"] == "python":
        model_path = Path(source or cfg["model"]["path"])
        if not model_path.is_file():
            raise ValueError("找不到原始模型，请选择哈希一致的本地 .py 文件。")
        if not cfg["model"].get("sha256"):
            raise ValueError("原模型没有记录源码校验值。")
        cfg["model"]["path"] = str(model_path.resolve())
    history = _history(folder / "history.csv", step)
    entries = [("state.pt", step)]
    if step:
        if "initial.pt" not in manifest:
            raise ValueError("此导出目录缺少初始快照，无法恢复完整训练轨迹。")
        entries.insert(0, ("initial.pt", 0))
    net = build(cfg["model"], samples.shape, samples.classes)
    states = []
    for filename, index in entries:
        state = torch.load(folder / filename, map_location="cpu", weights_only=True)
        if state["schema"] != SCHEMA or state["step"] != index or state["run"] != src:
            raise ValueError("快照来源或训练步不匹配。")
        net.load_state_dict(state["model"], strict=True)
        sub = state.get("subspace")
        digest = hash_state(
            (index, state["model"], state["optimizer"], state["rng"], sub["u"] if sub else None)
        )
        if digest != history[index]["state_hash"]:
            raise ValueError(f"第 {index} 步模型或优化器与记录不符。")
        states.append(state)
    if cfg.get("subspace"):
        if "basis.pt" not in manifest:
            raise ValueError("缺少 basis.pt，不能恢复随机子空间实验。")
        basis = torch.load(folder / "basis.pt", map_location="cpu", weights_only=True)
        spec = cfg["subspace"]
        key = spec["basis_key"]
        if len(key) != 64 or any(c not in "abcdef0123456789" for c in key):
            raise ValueError("方向基编号格式不正确。")
        if hash_state(basis) != spec["basis_sha256"] or tuple(basis.shape) != (
            spec["n"],
            spec.get("basis_dim", spec["dim"]),
        ):
            raise ValueError("方向基与导出的参数空间不符。")
        path = store.path("bases/" + key + ".pt")
        if path.exists():
            if hash_state(torch.load(path, weights_only=True, map_location="cpu")) != spec["basis_sha256"]:
                raise ValueError("已有方向基校验失败。")
        else:
            with atomic_file(path) as f:
                torch.save(basis, f)
    analysis = None
    if {"analysis.json", "analysis.npz"} <= manifest.keys():
        analysis = restore_arrays(folder)
        if (
            analysis["run"] != src
            or analysis["step"] != step
            or analysis["data_hash"] != dataset
            or analysis["state"] != history[-1]["state_hash"]
        ):
            raise ValueError("分析记录不属于该状态。")
    cfg["restored_from"] = {
        "run": src,
        "step": step,
        "parent": record.get("parent"),
        "parent_step": record.get("parent_step"),
        "study": cfg.pop("study", ""),
    }
    cfg["name"] = record["name"] + " · 导入"
    rid = store.register(cfg, store.save_samples(samples), record["env"], key=new_id())
    for state in states:
        state["run"] = rid
        store.checkpoint(rid, state["step"], state, "initial" if state["step"] == 0 else "import")
    if analysis is not None:
        analysis["run"] = rid
        req = analysis["request"]
        for key in ("other", "run"):
            if req.get(key) == src:
                req[key] = rid
        if analysis.get("other") == src:
            analysis["other"] = rid
        if isinstance(analysis.get("target"), dict) and analysis["target"].get("run") == src:
            analysis["target"]["run"] = rid
        if analysis.get("kind") == "trajectory":
            for point in analysis["points"]:
                if point["run"] == src:
                    point["run"] = rid
        store.save_observation(rid, step, analysis.get("kind", "inspect"), req, analysis)
    names = ("step", "loss", "acc", "v_loss", "v_acc", "lr", "batch_hash", "state_hash", "elapsed")
    with store.db:
        store.db.executemany(
            "INSERT INTO steps VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(rid, *(row[k] for k in names)) for row in history],
        )
        store.db.execute(
            "UPDATE runs SET head=?,status='paused',note=? WHERE id=?", (step, record["note"], rid)
        )
    return Session.open(store, rid, data=samples)
