"""Build a tiny independent input/weight/logit contract for the residual adapter.

Run from this repository with python -m examples.make_reference. Requires only
NumPy, torch and safetensors. No data or code from the lab engine is used.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .residual import build_model


def stripes():
    """Two noisy views of each motif stay in one split."""
    rng = np.random.default_rng(306)
    y = np.repeat(np.arange(80) % 2, 2)
    x = np.zeros((len(y), 1, 12, 12), dtype=np.float32)
    for i in range(80):
        location = rng.integers(1, 10)
        pair = x[i * 2 : (i + 1) * 2, 0]
        line = slice(location, location + 2)
        if i % 2 == 0:
            pair[:, line, :] = 0.8
        else:
            pair[:, :, line] = 0.8
        pair += rng.normal(0, 0.15, pair.shape)
    ids = np.array([f"stripe-{j:03}" for j in range(len(y))])
    groups = np.array([f"motif-{j // 2:03}" for j in range(len(y))])
    split = np.repeat(["train", "val", "test"], [112, 24, 24])
    return {
        "x": x.clip(0, 1),
        "y": y,
        "ids": ids,
        "label_ids": ids,
        "groups": groups,
        "split": split,
        "bounds": [0, 1],
    }


def write_fixture(root):
    root.mkdir(exist_ok=True, parents=True)
    data = stripes()
    np.savez_compressed(root / "stripes.npz", **data)
    # Optional two-feature CSV with the same row IDs and explicit group split.
    x = data["x"][:, 0]
    with (root / "features.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.writer(f)
        table.writerow(["id", "group", "split", "row_peak", "column_peak", "label"])
        table.writerows(
            zip(
                data["ids"],
                data["groups"],
                data["split"],
                x.mean(2).max(1),
                x.mean(1).max(1),
                data["y"],
                strict=True,
            )
        )
    torch.manual_seed(1783)
    model = build_model((1, 12, 12), 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    train = data["split"] == "train"
    tx = torch.from_numpy(data["x"][train])
    ty = torch.from_numpy(data["y"][train]).long()
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(tx), ty)
        loss.backward()
        opt.step()
    model.eval()
    save_file(model.state_dict(), str(root / "residual.safetensors"))
    indexes = np.flatnonzero(data["split"] == "val")[:8]
    with torch.no_grad():
        special = torch.from_numpy(data["x"][indexes])
        # Explicit computation separate from the platform's hook machinery.
        h = model.stem(special)
        first = model.shared(h)
        second = model.shared(first.relu())
        activation = (h + second).relu()
        logits = model.head(model.pool(activation).flatten(1))
        torch.testing.assert_close(logits, model(special))
        reference = {
            "x": special.numpy(),
            "ids": data["ids"][indexes],
            "classes": np.array(["0", "1"]),
            "y": data["y"][indexes],
            "tap.shared": first.numpy(),
            "tap.shared#2": second.numpy(),
            "tap.activation#2": activation.numpy(),
            "logits": logits.numpy(),
        }
        np.savez_compressed(root / "reference.npz", **reference)
    paths = ["features.csv", "stripes.npz", "residual.safetensors", "reference.npz"]
    checksums = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
    (root / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    write_fixture(Path(__file__).resolve().parent / "fixtures")
