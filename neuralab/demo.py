"""Populate a new local lab with reproducible, measured tutorial experiments.

Use python -m neuralab.demo --home PATH [--mnist] [--studies]. Re-running
resumes interrupted examples. Existing user experiments are left intact.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import cnn, default_config, lab_root, mlp
from .engine import runtime as rt
from .engine.lab import Laboratory
from .engine.metrics import paired_metrics
from .engine.studies import design, run_study
from .engine.training import Session
from .store import new_id, save_json


class Tutorial:
    def __init__(self, home):
        self.lab = Laboratory(home)
        self.store = self.lab.store
        self.manifest = self.store.root / "examples.json"
        self.log = (
            json.loads(self.manifest.read_text("utf8"))
            if self.manifest.exists()
            else {"tutorial": 1, "runs": {}, "studies": {}}
        )
        if self.log.get("tutorial") != 1:
            raise ValueError("示例记录版本不兼容。")
        self.record = None

    def commit(self):
        save_json(self.manifest, self.log)

    def session(self, key, cfg, note):
        record = self.log["runs"].setdefault(key, {"id": new_id(), "analyses": {}})
        self.record = record
        rid = record["id"]
        self.commit()
        exists = next((r for r in self.store.list_runs() if r["id"] == rid), None)
        if exists:
            s = Session.open(self.store, rid, step=min(cfg["train"]["steps"], exists["head"]))
            if s.verification["kind"] == "failed":
                raise RuntimeError(f"{key} failed replay")
        else:
            cfg["tutorial"] = key
            s = Session.create(self.store, cfg, key=rid)
            self.store.annotate(rid, cfg["name"], note)
        n = cfg["train"]["steps"] - s.step
        if n > 0:
            if s.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            s.train_steps(
                n,
                lambda row: (
                    print(key, row["step"], row.get("v_acc"), flush=True)
                    if row["step"] % 100 == 0
                    else None
                ),
            )
            elapsed = time.perf_counter() - start
            record["wall_s"] = elapsed
            if s.device.type == "cuda":
                record["train_peak_bytes"] = torch.cuda.max_memory_allocated()
        rec = self.store.history(rid, s.step, s.step)[0]
        record.update(
            step=s.step,
            state=s.state_hash(),
            accuracy=rec["v_acc"],
            loss=rec["v_loss"],
            dataset=s.data.fingerprint(),
            split_sizes=s.data.summary()["splits"],
        )
        self.lab._switch(s)
        self.commit()
        print(f"{cfg['name']}  {rid}  step={s.step}  val={record['accuracy']:.4%}", flush=True)
        return s

    def record_analysis(self, label, method, request):
        if label in self.record["analyses"]:
            return self.store.observation(self.record["analyses"][label])
        if method == "inspect":
            res = self.lab.action("inspect", {"request": request})
            oid = self.lab.action("save_view", {"request": request})["id"]
        else:
            reply = self.lab.action("analysis", {"method": method, "request": request})
            res, oid = reply["result"], reply["id"]
        self.record["analyses"][label] = oid
        self.commit()
        return res

    def mnist(self, download, studies=False):
        cfg = default_config()
        cfg.update(name="MNIST · 小型卷积网络", model=cnn())
        cfg["data"].update(kind="mnist", mnist_limit=0, download=download)
        cfg["train"].update(steps=420, batch=128, lr=0.0015, interval=60, validate_every=60)
        cfg["probe"].update(epsilon=2.5, directions=8, max_samples=512)
        s = self.session(
            "cnn",
            cfg,
            "验证集来自官方训练集。工作台按固定种子抽取 512 个样本，训练历史评估完整的 6,000 个验证样本。打开干预对照，可检查真实的扰动翻转与卷积通道响应。",
        )
        m = paired_metrics(s)
        choices = np.argwhere(m["clean"]["flips"] & m["clean"]["correct"][:, None])
        i, j = map(int, choices[0]) if len(choices) else (0, 0)
        row = int(m["rows"][i])
        sample = {"row": row, "draw": {"params": m["params"], "index": j}}
        self.log["digit"] = {"row": row, "id": str(m["ids"][i]), "direction": j}
        self.record_analysis(
            "feature_pca",
            "pca",
            {"layer": "L3", "pool": True, "probe": {"max_samples": 256}, "sample_row": row},
        )
        self.record_analysis(
            "pixel_change",
            "inspect",
            {"layer": "L3", "sample": sample, "operations": [], "probe": cfg["probe"]},
        )
        if studies:
            self.batch(
                s,
                "conv_ranks",
                {
                    "kind": "ranks",
                    "layer": "L3",
                    "seeds": [3, 7, 17],
                    "levels": [4, 8],
                    "train_steps": 180,
                    "train": {"cudnn_tf32": False},
                    "extra_steps": 40,
                    "measure_every": 10,
                    "probe": {"split": "val", "directions": 8, "max_samples": 512, "epsilon": 2.5},
                    "title": "MNIST · 卷积通道降秩 · FP32",
                    "hypothesis": "将 L3 的 32×144 核矩阵截断到秩 4 或 8。固定 512 个验证样本、扰动与每次训练的批次顺序，比较 40 步续训前后的准确率、翻转率和数值秩。",
                },
            )
        cfg = default_config()
        cfg.update(name="MNIST · 全连接网络", model=mlp((128, 64), "relu"))
        cfg["data"].update(kind="mnist", mnist_limit=0, download=download)
        cfg["train"].update(steps=420, batch=128, lr=0.0025, interval=60, validate_every=60)
        cfg["probe"].update(epsilon=2.5, directions=8, max_samples=512)
        other = self.session(
            "digits_mlp",
            cfg,
            "与卷积网络共享样本和划分。保存的输入扰动使用同一幅图像、同一个方向，供逐层对照。",
        )
        assert s.data.fingerprint() == other.data.fingerprint()
        self.record_analysis(
            "pixel_change",
            "inspect",
            {"layer": "L3", "sample": sample, "operations": [], "probe": cfg["probe"]},
        )

    def plane(self):
        cfg = default_config()
        cfg["name"] = "已知平面 · 2D → 64D"
        cfg["data"].update(kind="plane", dim=64, off_noise=0.0)
        cfg["probe"].update(space="normal", epsilon=0.6, directions=16)
        s = self.session(
            "plane",
            cfg,
            "第一层 L2 直接接收 x = Qz。对比秩 2 的 SVD 截断与 (WQ)Qᵀ。正交扰动半径为 0.6，保持同一组验证样本与方向。",
        )
        self.record_analysis("plane_pca", "pca", {"layer": "input", "probe": {"max_samples": 240}})
        for key, op in (
            ("svd2", {"kind": "rank", "layer": "L2", "rank": 2}),
            ("project", {"kind": "project", "layer": "L2"}),
        ):
            result = self.record_analysis(
                key,
                "inspect",
                {
                    "layer": "L2",
                    "operations": [op],
                    "sample": {},
                    "probe": {**s.cfg["probe"], "jacobian": True},
                },
            )
            m = result["metrics"]
            self.record[key] = {
                "rank": result["edit"]["stats"]["rank"],
                "base": m["base"],
                "edit": m["edit"],
                "max_abs": float(np.abs(m["clean"]["logits"] - m["modified"]["logits"]).max()),
            }
        self.commit()

    def moons(self):
        cfg = default_config()
        cfg["name"] = "双月 · 降秩与改判"
        s = self.session(
            "moons",
            cfg,
            "从 L3 的 64 × 64 权重开始拖动秩滑块。切到 L2 查看单元交互。实验档案已保存秩扫描、PCA、参数轨迹、局部有效维度和一次扰动翻转。",
        )
        for name, method, request in [
            ("surface", "surface", {"n": 17, "extent": 0.35, "seed": 17, "probe": {"max_samples": 240}}),
            ("trajectory", "trajectory", {"points": 18}),
            ("interpolate", "interpolate", {"other": s.rid, "other_step": 0, "align": False, "n": 41}),
            ("ggn", "effective", {"merged": True, "probe": {"max_samples": 64}}),
            (
                "response",
                "response",
                {
                    "layer": "L3",
                    "ranks": [1, 2, 3, 4, 6, 8, 16, 32, 64],
                    "radii": [0, 0.025, 0.05, 0.08, 0.12, 0.16, 0.25, 0.4],
                    "probe": {"max_samples": 240, "directions": 8},
                },
            ),
            (
                "interactions",
                "ablate",
                {"layer": "L2", "target": 1, "ref": 0, "probe": {"max_samples": 128, "directions": 3}},
            ),
            (
                "pca",
                "pca",
                {"layer": "L3", "other": s.rid, "other_step": 30, "probe": {"max_samples": 240}},
            ),
            (
                "rank",
                "rank",
                {
                    "layer": "L3",
                    "ranks": [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64],
                    "tolerance_pp": 1.0,
                    "probe": {"max_samples": 240, "jacobian": True},
                },
            ),
        ]:
            self.record_analysis(name, method, request)
        met = paired_metrics(s)
        i, j = map(int, np.argwhere(met["clean"]["flips"])[0])
        self.record_analysis(
            "flip",
            "inspect",
            {
                "layer": "L2",
                "operations": [],
                "probe": met["params"],
                "sample": {"row": int(met["rows"][i]), "draw": {"params": met["params"], "index": j}},
            },
        )
        self.record_analysis(
            "rank2",
            "inspect",
            {
                "layer": "L3",
                "operations": [{"kind": "rank", "rank": 2, "layer": "L3"}],
                "probe": {**met["params"], "jacobian": True},
                "sample": {},
            },
        )
        self.commit()
        return s

    def batches(self, s):
        for label, spec in [
            (
                "pairs",
                {
                    "kind": "interactions",
                    "layer": "L2",
                    "units": list(range(16)),
                    "seeds": [3, 7, 17],
                    "top": 5,
                    "target": 1,
                    "ref": 0,
                    "train_steps": 150,
                    "probe": {"directions": 4, "max_samples": 128},
                    "title": "神经元交互 · 预留样本复核",
                    "hypothesis": "每个模型在验证集中选择平均绝对交互最大的五对，与其余配对中的随机五对在测试集比较。",
                },
            ),
            (
                "subspace",
                {
                    "kind": "subspace",
                    "train_steps": 120,
                    "seeds": [3, 7, 17],
                    "basis_seeds": [13, 27],
                    "levels": [8, 32, 128, 512],
                    "threshold": 0.9,
                    "title": "随机子空间 · 达标率",
                    "hypothesis": "固定数据与 120 步预算，扫描随机子空间维度。每个初始化分别使用两组正交方向，验证准确率阈值 90%。",
                },
            ),
            (
                "ranks",
                {
                    "kind": "ranks",
                    "layer": "L3",
                    "seeds": [1, 2, 3, 4, 5],
                    "levels": [2, 4, 8, 16],
                    "train_steps": 150,
                    "extra_steps": 40,
                    "measure_every": 10,
                    "title": "降秩与恢复 · 五次独立训练",
                    "hypothesis": "保持样本与扰动相同，比较目标秩 2、4、8、16 的初始性能及续训 40 步后的表现。每个秩至多五组独立对照。",
                },
            ),
        ]:
            self.batch(s, label, spec)

    def batch(self, s, label, spec):
        if label in self.log["studies"]:
            plan = self.store.study(self.log["studies"][label])
        else:
            plan = design(s, spec)
            self.store.save_study(plan)
            self.log["studies"][label] = plan["id"]
            self.commit()
        if plan["status"] != "done":
            plan = run_study(self.store, plan, data=s.data)
        print(label, plan["status"], plan["summary"]["success"], flush=True)
        errors = [t["attempts"][-1].get("error") for t in plan["tasks"] if t["status"] == "failed"]
        if errors:
            raise RuntimeError(str(errors[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--mnist", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--studies", action="store_true")
    args = parser.parse_args()
    from PySide6.QtCore import QLockFile

    args.home.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(args.home.resolve() / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        raise SystemExit("请先关闭正在使用同一实验库的 NeuraLab。")
    demo = Tutorial(args.home)
    try:
        if args.mnist:
            demo.mnist(args.download, args.studies)
        demo.plane()
        main_session = demo.moons()
        if args.studies:
            demo.batches(main_session)
        demo.log["env"] = rt.environment(main_session.device)
        demo.commit()
    finally:
        demo.lab.close()
        lock.unlock()


if __name__ == "__main__":
    main()
