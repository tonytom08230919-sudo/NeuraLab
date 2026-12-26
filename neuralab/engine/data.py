"""Datasets are frozen once, including row order, transforms and split membership."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuralab.config import DATASETS, json_text, lab_root


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_arrays(arrays, metadata=None):
    h = hashlib.sha256()
    if metadata:
        h.update(json_text(metadata).encode())
    for k, a in sorted(arrays.items()):
        a = np.ascontiguousarray(a)
        h.update(json_text((k, str(a.dtype), list(a.shape))).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


@dataclass
class Samples:
    x: torch.Tensor  # always CPU, channels first
    y: torch.Tensor  # encoded class indices
    splits: dict[str, np.ndarray]  # global row indices
    meta: dict
    ids: np.ndarray
    plane: np.ndarray | None = None  # D x 2, orthonormal
    center: np.ndarray | None = None
    groups: np.ndarray | None = None  # frozen memberships, including custom hold-outs

    @property
    def shape(self):
        return tuple(self.x.shape[1:])

    @property
    def classes(self):
        return len(self.meta["classes"])

    def arrays(self):
        a = dict(x=self.x.numpy(), y=self.y.numpy(), ids=self.ids, **self.splits)
        if self.plane is not None:
            a.update(plane=self.plane, center=self.center)
        if self.groups is not None:
            a["groups"] = self.groups
        return a

    def fingerprint(self):
        if "_fingerprint" not in self.__dict__:
            self._fingerprint = digest_arrays(self.arrays(), self.meta)
        return self._fingerprint

    def save(self, stream):
        np.savez(stream, **self.arrays(), meta=json_text(self.meta))

    @classmethod
    def load(cls, path, expected=None):
        with np.load(path, allow_pickle=False) as d:
            data = cls(
                torch.from_numpy(d["x"]),
                torch.from_numpy(d["y"]),
                {s: d[s] for s in ("train", "val", "test")},
                json.loads(str(d["meta"])),
                d["ids"],
                d.get("plane"),
                d.get("center"),
                d.get("groups"),
            )
        if expected and data.fingerprint() != expected:
            raise ValueError("数据快照校验失败，请检查实验目录。")
        return data

    def section(self, split, limit=0, seed=823):
        rows = self.splits[split]
        if 0 < limit < len(rows):
            # Nested random prefixes for fast previews and full evaluations.
            return np.random.default_rng(seed).permutation(rows)[:limit]
        return rows

    def take(self, rows, device):
        ix = torch.as_tensor(np.asarray(rows, dtype=np.int64))
        return self.x[ix].to(device), self.y[ix].to(device)

    def summary(self):
        return {
            "shape": list(self.shape),
            "classes": self.meta["classes"],
            "kind": self.meta["kind"],
            "n": len(self.x),
            "splits": {s: len(a) for s, a in self.splits.items()},
            "balance": {
                s: np.bincount(self.y[a].numpy(), minlength=self.classes).tolist()
                for s, a in self.splits.items()
            },
            "meta": self.meta,
            "hash": self.fingerprint(),
            "has_plane": self.plane is not None,
        }


def _toy(kind, n, noise, rng):
    labels = np.arange(n) % 2
    t = rng.random(n)
    if kind == "moons":
        angle = t * np.pi
        x = np.column_stack(
            (
                (1 - 2 * labels) * np.cos(angle) + labels - 0.5,
                (1 - 2 * labels) * np.sin(angle) + 0.5 * labels - 0.25,
            )
        )
    elif kind == "rings":
        angle = 2 * np.pi * t
        x = np.column_stack((np.cos(angle), np.sin(angle))) * (1 - 0.58 * labels[:, None])
    elif kind == "spirals":
        angle = t * 3.25 * np.pi + labels * np.pi
        x = np.column_stack((np.cos(angle), np.sin(angle))) * (0.12 + 1.4 * t[:, None])
    else:
        raise ValueError(f"未知二维生成器 {kind}")
    return x + noise * rng.standard_normal(x.shape), labels


def _splits(labels, rng, groups=None, predefined=None):
    """Stratify per class. When grouping, never split one group's rows."""
    keys = ("train", "val", "test")
    if predefined is not None:
        mapped = np.asarray(predefined).astype(str).reshape(-1)
        if len(mapped) != len(labels) or set(mapped) != set(keys):
            raise ValueError("指定划分列须逐行使用 train、val、test 三种值。")
        result = {s: np.flatnonzero(mapped == s) for s in keys}
        if groups is not None:
            seen = {}
            for g, s in zip(groups, mapped):
                if seen.setdefault(g, s) != s:
                    raise ValueError(f"分组 {g} 跨越多个数据划分。")
    elif groups is not None:
        unique, inverse = np.unique(groups, return_inverse=True)
        if len(unique) < 3:
            raise ValueError("分组划分至少需要 3 个不同的组。")
        order = rng.permutation(len(unique))
        n = max(1, round(0.15 * len(unique)))
        result = {
            s: np.flatnonzero(np.isin(inverse, block))
            for s, block in zip(keys, (order[2 * n :], order[:n], order[n : 2 * n]))
        }
    else:
        result = {s: [] for s in keys}
        for label in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == label))
            n = max(1, round(0.15 * len(idx)))
            if len(idx) < 3:
                raise ValueError("自动分层划分要求每类至少 3 条样本，或提供自定义划分列。")
            for s, block in zip(keys, (idx[2 * n :], idx[:n], idx[n : 2 * n])):
                result[s].append(block)
        result = {s: rng.permutation(np.concatenate(blocks)) for s, blocks in result.items()}
    if set(labels[result["train"]]) != set(labels):
        raise ValueError("训练集缺少类别，请检查分组和数据划分，或更换种子。")
    return {s: np.asarray(v, dtype=np.int64) for s, v in result.items()}


def _read_table(cfg, meta):
    path = Path(cfg["path"])
    meta["source_sha256"] = file_digest(path)
    ids = groups = partition = None
    if cfg["kind"] == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            rows = list(reader)
        if not header or len(set(header)) != len(header) or not rows:
            raise ValueError("CSV 需要一行不重名的表头和有效数据。")
        for i, row in enumerate(rows, 2):
            if len(row) != len(header):
                raise ValueError(f"CSV 第 {i} 行的列数与表头不同。")
        a = np.asarray(rows)
        label = cfg.get("label") or header[-1]
        fields = [label, cfg.get("id"), cfg.get("group"), cfg.get("split_col")]
        if any(f and f not in header for f in fields):
            raise ValueError(f"列名不匹配。实际列名为 {', '.join(header)}")
        if len(set(filter(None, fields))) != len(list(filter(None, fields))):
            raise ValueError("标签、编号、分组和划分列须互不相同。")
        y, ids, groups, partition = [a[:, header.index(f)] if f else None for f in fields]
        meta["features"] = [c for c in header if c not in fields]
        meta["label_column"] = label
        x = a[:, [i for i, c in enumerate(header) if c not in fields]].astype("float32")
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            x, y = data["x" if "x" in data else "X"], data["y"]
            ids, groups, partition = data.get("ids"), data.get("groups"), data.get("split")
            if "bounds" in data:
                bounds = np.asarray(data["bounds"], dtype=np.float32)
                if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                    raise ValueError("bounds 应为两个有限数，由下界到上界排列。")
                if x.ndim == 2 and cfg.get("standardize"):
                    raise ValueError("自定义 bounds 使用模型输入坐标。请先在外部标准化并提供对应的界限。")
                meta["bounds"] = bounds.tolist()
            if "label_ids" in data:
                if ids is None or not np.array_equal(ids.astype(str), data["label_ids"].astype(str)):
                    raise ValueError("标签编号 label_ids 与样本编号 ids 未逐行对齐。")
                meta["label_ids_verified"] = True
    else:
        x = np.load(path, allow_pickle=False)
        label_path = cfg.get("labels_path", "")
        if not label_path:
            raise ValueError("使用 .npy 特征时，请同时指定标签 .npy。")
        y = np.load(label_path, allow_pickle=False)
        meta["labels_sha256"] = file_digest(label_path)
    if x.ndim == 3:
        x = x[:, None]
    elif x.ndim == 4 and cfg.get("channels_last"):
        x = x.transpose(0, 3, 1, 2)
    return x, y, ids, groups, partition


def _read_images(cfg, meta):
    from PIL import Image, ImageOps

    root = Path(cfg["path"])
    paths, xs, ys = [], [], []
    size = int(cfg.get("size", 32))
    mode = "RGB" if cfg.get("rgb", False) else "L"
    h = hashlib.sha256()
    for cls in sorted(root.iterdir()):
        if not cls.is_dir():
            continue
        for path in sorted(cls.rglob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}:
                continue
            name = path.relative_to(root).as_posix()
            h.update(name.encode())
            h.update(file_digest(path).encode())
            with Image.open(path) as im:
                im = (
                    ImageOps.exif_transpose(im)
                    .convert(mode)
                    .resize((size, size), Image.Resampling.BILINEAR)
                )
                a = np.asarray(im, dtype=np.float32) / 255
            paths.append(name)
            xs.append(a[None] if mode == "L" else a.transpose(2, 0, 1))
            ys.append(cls.name)
    if not xs:
        raise ValueError("未找到图像。根目录下需按类别新建子目录。")
    meta.update(image_mode=mode, resize=[size, size], source_sha256=h.hexdigest(), bounds=[0.0, 1.0])
    return np.stack(xs), np.asarray(ys), paths


def _mnist(cfg, root, rng, meta):
    from torchvision.datasets import MNIST

    sets = [
        MNIST(str(root), train=train, download=bool(cfg.get("download", False))) for train in (True, False)
    ]
    n = int(cfg.get("mnist_limit", 0))
    parts, ys, ids, split = [], [], [], []
    for i, ds in enumerate(sets):
        idx = np.arange(len(ds))
        if n:
            idx = rng.permutation(idx)[: (n if not i else max(100, n // 6))]
        parts.append(ds.data[idx].numpy()[:, None])
        ys.append(ds.targets[idx].numpy())
        ids.extend([("test" if i else "train") + f"/{j:05d}" for j in idx])
        if i:
            split.extend(["test"] * len(idx))
        else:
            v = rng.permutation(len(idx))[: max(1, len(idx) // 10)]
            tags = np.full(len(idx), "train")
            tags[v] = "val"
            split.extend(tags.tolist())
    meta.update(bounds=[0.0, 1.0], transform="uint8 / 255", official_test=True)
    return np.concatenate(parts).astype("float32") / 255, np.concatenate(ys), ids, np.asarray(split)


def make_samples(cfg: dict, root: Path | None = None) -> Samples:
    kind = cfg["kind"]
    seed = int(cfg.get("seed", 42))
    rng, splitter = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    meta = {"kind": kind, "name": DATASETS[kind], "seed": seed}
    ids = groups = partition = plane = center = None
    if kind in ("moons", "rings", "spirals", "plane"):
        n = int(cfg.get("n", 1600))
        base = cfg.get("source", "moons") if kind == "plane" else kind
        x, y = _toy(base, n, float(cfg.get("noise", 0.13)), rng)
        if kind == "plane":
            dim = int(cfg.get("dim", 64))
            if dim < 3:
                raise ValueError("嵌入空间至少需要 3 维。")
            plane = np.linalg.qr(rng.standard_normal((dim, 2)))[0]
            x = x @ plane.T
            std = float(cfg.get("off_noise", 0.0))
            if std:
                eps = rng.standard_normal(x.shape)
                x += std * (eps - (eps @ plane) @ plane.T)
            meta.update(off_noise=std, source=base)
        else:
            plane = np.eye(2)
        center = np.zeros(x.shape[1], dtype="float32")
        meta.update(noise=float(cfg.get("noise", 0.13)))
    elif kind == "mnist":
        x, y, ids, partition = _mnist(cfg, root or lab_root() / "datasets", splitter, meta)
    elif kind in ("csv", "numpy"):
        x, y, ids, groups, partition = _read_table(cfg, meta)
    elif kind == "images":
        x, y, ids = _read_images(cfg, meta)
    else:
        raise ValueError("未知数据格式。")
    if x.ndim not in (2, 4) or not x.size:
        raise ValueError("输入应为 N×D、N×H×W 或 N×C×H×W。")
    if np.iscomplexobj(x):
        raise ValueError("暂不支持复数特征。")
    x = np.array(x, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(x).all():
        raise ValueError("特征中有无穷值或缺失值。")
    if "bounds" in meta and (x.min() < meta["bounds"][0] or x.max() > meta["bounds"][1]):
        raise ValueError("输入超出声明的 bounds 范围，请核对数据与预处理。")
    y = np.asarray(y)
    if y.shape not in ((len(x),), (len(x), 1)):
        raise ValueError("标签必须是每个样本一个分类编号或名称。")
    y = y.reshape(-1)
    if y.dtype.kind in "fc" and not np.isfinite(y).all():
        raise ValueError("标签包含非有限值。")
    classes, y = np.unique(y, return_inverse=True)
    meta["classes"] = classes.astype(str).tolist()
    if len(classes) < 2 or len(classes) > 1000 or any(not s.strip() for s in meta["classes"]):
        raise ValueError("需有 2 到 1000 个非空类别。请检查标签列。")
    ids = np.arange(len(x)) if ids is None else np.asarray(ids)
    if (
        ids.ndim != 1
        or len(ids) != len(x)
        or len(np.unique(ids.astype(str))) != len(x)
        or np.any(np.char.strip(ids.astype(str)) == "")
    ):
        raise ValueError("样本编号须为唯一的一维序列，且与特征行数一致。")
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        if len(groups) != len(x) or np.any(np.char.strip(groups.astype(str)) == ""):
            raise ValueError("分组列须逐行提供非空编号。")
        meta["group_count"] = len(np.unique(groups))
    splits = _splits(y, splitter, groups, partition)
    if cfg.get("standardize") and kind in ("csv", "numpy") and x.ndim == 2:
        train = x[splits["train"]].astype("float64")
        mean, std = train.mean(0), train.std(0)
        std[std < 1.0e-10] = 1.0
        x = ((x - mean) / std).astype("float32")
        meta.update(mean=mean.tolist(), std=std.tolist())
    if x.ndim == 2 and x.shape[1] == 2 and plane is None:
        plane, center = np.eye(2), np.zeros(2)
    if plane is not None:
        plane = plane.astype("float32")
        center = center.astype("float32")
    return Samples(
        torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), splits, meta, ids, plane, center, groups
    )
