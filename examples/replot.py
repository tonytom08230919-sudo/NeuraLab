"""Recompute and plot a rank scan, radius map or A/B/C study without NeuraLab or PyTorch.

Example: python examples/replot.py <export folder> --epsilon .12 --out figure.svg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np


def checked_folder(folder):
    root = Path(folder).resolve(strict=True)
    manifest = json.loads((root / "checksums.json").read_text("utf8"))
    for name, wanted in manifest.items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("文件位于导出目录之外")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != wanted:
            raise ValueError(f"校验值不符 {name}")
    return root


def verify_crossings(arrays):
    """Independently recover every measured first change by prefix union and argmax."""
    labels = arrays["analysis.clean_pred"]
    changed = arrays["analysis.noisy_pred"] != labels[None, :, :, None]
    seen = np.logical_or.accumulate(changed, axis=0)
    first = changed.argmax(0).astype(np.int16)
    first[~seen[-1]] = -1
    np.testing.assert_array_equal(first, arrays["analysis.first_flip_index"], strict=True)
    n = changed.shape[2] * changed.shape[3]
    total = seen.sum((2, 3))
    rates = total / n
    for name, expected in {
        "flip": changed.mean((2, 3)),
        "ever_flip": rates,
        "delta_ever_flip": rates - rates[:, -1:],
        "first_flip": np.diff(total, axis=0, prepend=0) / n,
        "returned": (seen & ~changed).mean((2, 3)),
    }.items():
        np.testing.assert_array_equal(arrays["analysis.summary." + name], expected, err_msg=name)


def measurement(root, epsilon=None):
    """Recover means solely from the stored sample and direction axes."""
    meta = json.loads((root / "analysis.json").read_text("utf8"))
    with np.load(root / "analysis.npz", allow_pickle=False) as a:
        y = a["analysis.labels"]
        if meta["kind"] == "response":
            if "first_flip_index" in meta:
                verify_crossings(a)
            radii = meta["radii"]
            e = epsilon if epsilon is not None else meta["probe"]["epsilon"]
            i = next((i for i, v in enumerate(radii) if math.isclose(v, e, abs_tol=1e-10)), None)
            if i is None:
                raise ValueError(f"请用 --epsilon 选择已测半径 {radii}")
            ranks = meta["ranks"]
            pred = a["analysis.clean_pred"]
            flips = a["analysis.noisy_pred"][i] != pred[:, :, None]
            expected = a["analysis.summary.flip"][i]
            gained = (flips & ~flips[-1:]).sum((1, 2))
            lost = (~flips & flips[-1:]).sum((1, 2))
            np.testing.assert_array_equal(gained - lost, flips.sum((1, 2)) - flips[-1].sum())
        elif meta["kind"] == "rank":
            ranks = [v["rank"] for v in meta["rows"]]
            pred = a["analysis.samples.logits"].argmax(-1)
            flips = a["analysis.samples.flips"]
            expected = np.array([v["flip"] for v in meta["rows"]])
            e = meta["params"]["epsilon"]
        else:
            raise ValueError("请导出「秩扫描与压缩」或「秩 × 扰动半径」的最近研究结果。")
        acc = (pred == y).mean(axis=1)
        flip = flips.mean(axis=(1, 2))
        np.testing.assert_allclose(flip, expected, rtol=1e-6, atol=1e-8)
        title = f"{meta['run']}   /   STEP {meta['step']}   /   {meta['layer']}   /   ε = {e:g}   /   {len(y)} 样本 × {flips.shape[-1]} 方向"
        return title, [
            (k, float(a * 100), float(f * 100), 1) for k, a, f in zip(ranks, acc, flip, strict=True)
        ]


def paired(root, tag="C", stage="end"):
    """Use exactly one contrast per complete (seed, rank) triple."""
    plan = json.loads((root / "study.json").read_text("utf8"))
    if plan["kind"] != "ranks":
        raise ValueError("需要 A/B/C 降秩对照的导出。")
    seen = {}
    ids = {}
    for task in plan["tasks"]:
        if task["status"] != "done" or task["mode"] not in ("A", "B", "C"):
            continue
        seed = task["seed"]
        with np.load(root / "runs" / task["run"] / f"{stage}.npz", allow_pickle=False) as a:
            y = a[stage + ".clean.label"]
            prediction = a[stage + ".clean.logits"].argmax(1)
            flips = a[stage + ".clean.noisy_pred"] != prediction[:, None]
            values = np.array([(prediction == y).mean(), flips.mean()])
            np.testing.assert_allclose(
                values, [task[stage]["acc"], task[stage]["flip"]], rtol=1e-6, atol=1e-8
            )
            rows = a[stage + ".ids"]
            np.testing.assert_array_equal(ids.setdefault(seed, rows), rows)
            key = seed, task["mode"], task["level"]
            if key in seen:
                raise ValueError(f"同一对照出现了重复任务 {key}")
            seen[key] = values
    output = []
    for rank in plan["levels"]:
        contrasts = []
        for seed in plan["seeds"]:
            if all((seed, t, None if t == "A" else rank) in seen for t in "ABC"):
                contrasts.append(seen[seed, tag, rank] - seen[seed, "A", None])
        if contrasts:
            mean = np.mean(contrasts, axis=0) * 100
            output.append((rank, float(mean[0]), float(mean[1]), len(contrasts)))
    if not output:
        raise ValueError("没有完整的 A/B/C 对照。")
    phase = "续训后" if stage == "end" else "续训前"
    return f"{plan['title']}   /   {phase}   /   {tag} − A   /   逐种子配对均值", output


def svg(title, rows, contrast=False):
    # Explicit equal-spaced rank categories. Left and right panels each have their own y-axis.
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 428" width="1220" height="428">',
        '<rect width="1220" height="428" fill="white"/>',
        '<g font-family="Microsoft YaHei, sans-serif" fill="#1b2c40">',
        f'<text x="32" y="38" font-size="18" font-weight="bold">{escape(title)}</text>',
    ]
    unit = "变化 / pp" if contrast else " / %"
    for panel, (caption, ink) in enumerate([("准确率", "#0a846e"), ("翻转率", "#a54f20")]):
        left = 102 + panel * 600
        values = np.asarray([r[panel + 1] for r in rows])
        low, high = min(float(values.min()), 0), max(float(values.max()), 0)
        high = max(high, low + 1e-6)
        text.append(f'<text x="{left}" y="80" font-size="16" fill="{ink}">{caption + unit}</text>')
        for j, v in enumerate(np.linspace(low, high, 5)):
            y = 321 - j * 52
            text.extend(
                [
                    f'<path d="M{left} {y}h464" stroke="#dce4ee"/>',
                    f'<text x="{left - 11}" y="{y + 4}" text-anchor="end" font-size="12">{v:.3g}</text>',
                ]
            )
        points = []
        for i, ((rank, _, _, n), v) in enumerate(zip(rows, values, strict=True)):
            x = left + 464 * i / max(1, len(values) - 1)
            y = 321 - 208 * (v - low) / (high - low)
            points.append(f"{x:.2f},{y:.2f}")
            text.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{ink}"><title>k = {rank}, {v:.6g}, n = {n}</title></circle>'
            )
            stride = math.ceil(len(rows) / 14)
            if i % stride == 0 or i == len(rows) - 1:
                text.append(f'<text x="{x:.2f}" y="346" text-anchor="middle" font-size="12">{rank}</text>')
                if contrast:
                    text.append(
                        f'<text x="{x:.2f}" y="366" text-anchor="middle" font-size="11">n={n}</text>'
                    )
        text.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{ink}" stroke-width="2.3"/>'
        )
    footer = "每个秩使用完整配对，n 为独立种子数。" if contrast else "每个点由逐样本记录复算。"
    text.append(
        f'<text x="610" y="404" text-anchor="middle" font-size="14">保留项数 k（按实测档位等距排列）  ·  {footer}</text></g></svg>'
    )
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--tag", choices=("B", "C"), default="C")
    parser.add_argument("--stage", choices=("start", "end"), default="end")
    parser.add_argument("--out", type=Path, default=Path("replot.svg"))
    args = parser.parse_args()
    directory = checked_folder(args.directory)
    contrast = (directory / "study.json").exists()
    title, rows = (
        paired(directory, args.tag, args.stage) if contrast else measurement(directory, args.epsilon)
    )
    if args.out.suffix.lower() != ".svg":
        parser.error("输出文件需使用 .svg 扩展名。")
    args.out.write_text(svg(title, rows, contrast), encoding="utf8")
    print(title)
    for k, acc, flip, n in rows:
        print(f"k={k:4d}   acc={acc:10.5f}   flip={flip:10.5f}   n={n}")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
