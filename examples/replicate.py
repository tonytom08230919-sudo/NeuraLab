"""Execute the frozen synthetic replication plan against a local worked example.

This additional experiment never changes the weights of the interactive examples.
It can be stopped and resumed by running the same command with the same library.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLockFile

from neuralab.config import ROOT, lab_root, mlp
from neuralab.engine import runtime as rt
from neuralab.engine.data import file_digest
from neuralab.engine.replication import load_artifact
from neuralab.engine.studies import design, run_study
from neuralab.engine.training import Session
from neuralab.store import Store, save_json


def summarize_pairs(store, study, spec):
    """Rebuild contrasts from predictions. Each training + data seed pair gets one vote."""
    arrays = {}
    for t in study["tasks"]:
        if t["status"] != "done" or t["mode"] == "T":
            continue
        for stage in ("start", "end"):
            m = load_artifact(store, t, stage)
            x = m["clean"]
            pred = x["logits"].argmax(axis=1)
            labels = x["label"]
            perturbed = x["noisy_pred"]
            metrics = {
                "acc": float(np.mean(pred == labels)),
                "flip": float(np.mean(pred[:, None] != perturbed)),
                "noisy_acc": float(np.mean(labels[:, None] == perturbed)),
                "loss": float(np.mean(x["loss"], dtype=np.float64)),
            }
            for name, v in metrics.items():
                if not np.isclose(t[stage][name], v, atol=1e-8, rtol=1e-6):
                    raise ValueError((t["id"], stage, name, v))
            arrays[t["seed"], t["level"], t["mode"], stage] = (metrics, m["rows"], m["dataset"])
    cfg = spec["inference"]
    seed_count = len(spec["seeds"])
    if study["summary"]["matched"] != seed_count * len(spec["levels"]):
        raise ValueError("未取得所有配对，暂不作主结果判读。")
    generator = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    draws = generator.integers(seed_count, size=(cfg["draws"], seed_count))
    rows = []
    for rank in spec["levels"]:
        for stage in ("start", "end"):
            for mode in ("B", "C"):
                for metric in ("acc", "flip", "noisy_acc", "loss"):
                    delta = []
                    for seed in spec["seeds"]:
                        base, ix, ref = arrays[seed, None, "A", stage]
                        edited, jx, source = arrays[seed, rank, mode, stage]
                        np.testing.assert_array_equal(ix, jx)
                        if source != ref or source != study["datasets"][str(seed)]:
                            raise ValueError("数据划分在组内不一致。")
                        delta.append(edited[metric] - base[metric])
                    values = np.asarray(delta) * (1 if metric == "loss" else 100)
                    low, high = np.quantile(values[draws].mean(axis=1), cfg["quantiles"])
                    rows.append(
                        {
                            "rank": rank,
                            "stage": stage,
                            "contrast": mode + "-A",
                            "metric": metric,
                            "n": len(values),
                            "mean": float(values.mean()),
                            "sd": float(values.std(ddof=1)),
                            "lower": float(low),
                            "upper": float(high),
                            "unit": "nats" if metric == "loss" else "pp",
                            "positive": int((values > 0).sum()),
                            "negative": int((values < 0).sum()),
                            "by_pair": values.tolist(),
                        }
                    )
    definition = spec["primary"]
    primary = {
        row["metric"]: row
        for row in rows
        if all(row[k] == definition[k] for k in ("rank", "stage", "contrast"))
    }
    return {
        "study": study["id"],
        "protocol_sha256": study["protocol_sha256"],
        "seeds": study["seeds"],
        "data_seeds": study["data_seeds"],
        "dataset_hashes": study["datasets"],
        "bootstrap": cfg,
        "decision": definition["criterion"],
        "criterion_met": bool(
            primary["flip"]["lower"] > 0 and primary["acc"]["lower"] > definition["accuracy_margin_pp"]
        ),
        "primary": primary,
        "comparisons": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs" / "replication_protocol.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "replication.json")
    args = parser.parse_args()
    manifest = args.home / "examples.json"
    if not manifest.exists():
        raise SystemExit("请先运行 python -m neuralab.demo 生成双月示例。")
    lock = QLockFile(str(args.home / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        raise SystemExit("请先关闭同一实验库的桌面应用。")
    rt.setup()
    store = Store(args.home)
    stop = False

    def pause(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, pause)
    try:
        info = json.loads(manifest.read_text("utf8"))
        ref = info["runs"]["moons"]
        spec = json.loads(args.protocol.read_text("utf8"))
        digest = file_digest(args.protocol)
        print("protocol", digest, flush=True)
        s = Session.open(store, ref["id"], ref["step"])
        if s.state_hash() != ref["state"] or s.verification["kind"] == "failed":
            raise ValueError("基准来源无法核对。")
        if s.cfg["model"] != mlp(spec["model"]["hidden"], spec["model"]["activation"]):
            raise ValueError("模型与方案不一致。")
        if any(s.cfg["data"][k] != v for k, v in spec["data"].items()):
            raise ValueError("数据与方案不一致。")
        key = "new_data_" + digest[:12]
        if key in info["studies"]:
            study = store.study(info["studies"][key])
            if study["protocol_sha256"] != digest:
                raise ValueError("方案版本不符。")
        else:
            study = design(s, spec)
            study.update(protocol=spec, protocol_sha256=digest)
            store.save_study(study)
            info["studies"][key] = study["id"]
            save_json(manifest, info)
        last = 0

        def progress(i, n):
            nonlocal last
            if time.monotonic() - last >= 8:
                print(f"{i:.2f}/{n}", flush=True)
                last = time.monotonic()

        if study["status"] != "done":
            study = run_study(store, study, progress, lambda: stop, data=s.data)
        if study["status"] != "done":
            print(
                study["status"], [t["attempts"][-1] for t in study["tasks"] if t["status"] == "failed"][:2]
            )
            raise SystemExit(1)
        report = summarize_pairs(store, study, spec)
        save_json(args.out, report)
        print(study["id"], report["criterion_met"], flush=True)
        for metric, row in report["primary"].items():
            print(metric, row["mean"], row["lower"], row["upper"], flush=True)
    finally:
        store.close()
        lock.unlock()


if __name__ == "__main__":
    main()
