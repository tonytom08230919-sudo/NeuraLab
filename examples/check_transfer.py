"""Check saved NeuraLab exports, replay a response scan in a disposable library and continue training."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from neuralab.config import ROOT
from neuralab.engine.export import verify_export
from neuralab.engine.lab import Laboratory
from neuralab.engine.portable import restore_arrays
from neuralab.engine.runtime import core_digest
from neuralab.store import save_json


def compare_tensors(saved, rerun, name=""):
    checked = {}
    for k, a in saved.items():
        key = name + k
        if isinstance(a, np.ndarray):
            b = rerun[k]
            np.testing.assert_array_equal(a, b, err_msg=key, strict=True)
            checked[key] = {"shape": list(a.shape), "dtype": str(a.dtype)}
        elif isinstance(a, dict):
            checked.update(compare_tensors(a, rerun[k], key + "."))
    return checked


def check(directory, step):
    directory = directory.resolve(strict=True)
    report = {"calculation_sources_sha256": core_digest(), "checksums": {}}
    if (directory / "index.json").is_file():
        index = json.loads((directory / "index.json").read_text("utf8"))
        folders = {key: (directory / name).resolve(strict=True) for key, name in index.items()}
        if any(not folder.is_relative_to(directory) for folder in folders.values()):
            raise ValueError("索引目录超出所选文件夹。")
    else:
        folders = {"response": directory}
    for key, folder in folders.items():
        result = verify_export(folder)
        if result["bad"]:
            raise ValueError(f"{key} 文件不一致 {result['bad']}")
        report["checksums"][key] = result
    folder = folders["response"]
    saved = restore_arrays(folder)
    if saved["kind"] != "response" or not 0 < step < saved["step"]:
        raise ValueError("请选择含训练状态的秩 × 扰动半径导出，重放步号须位于训练历史内部。")
    report.update(source=saved["run"], step=saved["step"], target_step=step)
    with tempfile.TemporaryDirectory() as td:
        lab = Laboratory(Path(td))
        try:
            first = lab.action("restore", {"folder": str(folder)})
            rid = first["run"]["id"]
            if (
                rid == saved["run"]
                or first["step"] != saved["step"]
                or first["verify"]["actual"] != saved["state"]
            ):
                raise ValueError("导入的基准状态不匹配。")
            obs = lab.action("load_observation", {"id": first["observations"][0]["id"]})
            if obs["kind"] != "response" or obs["run"] != rid:
                raise ValueError("导入观测没有绑定至新实验。")
            compare_tensors(saved, obs)
            report["snapshot"] = first["verify"]
            evidence = lab.action("open", {"run": rid, "step": step})["verify"]
            if evidence["kind"] != "replayed" or evidence["checked"] != step or evidence["mismatch"]:
                raise ValueError(evidence)
            report["replay"] = evidence
            lab.action("open", {"run": rid, "step": saved["step"]})
            rerun = lab.action("analysis", {"method": "response", "request": saved["request"]})["result"]
            report["identical"] = compare_tensors(saved, rerun)
            report["predictions"] = saved["noisy_pred"].size
            lab.action("train", {"steps": 3})
            if lab.current.step != saved["step"] + 3:
                raise ValueError("独立续训失败。")
            report["continued_to"] = lab.current.step
            report["status"] = "ok"
        finally:
            lab.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "reports")
    parser.add_argument("--step", type=int, default=213)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "portability.json")
    args = parser.parse_args()
    r = check(args.directory, args.step)
    save_json(args.out, r)
    print(
        r["status"],
        sum(i["files"] for i in r["checksums"].values()),
        "files,",
        len(r["identical"]),
        "arrays,",
        r["predictions"],
        "predictions, continued to",
        r["continued_to"],
    )


if __name__ == "__main__":
    main()
