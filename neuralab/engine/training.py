"""Training, branch construction, and checkpoint replay with step-level verification."""

from __future__ import annotations

import copy
import hashlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from neuralab import SCHEMA
from neuralab.config import default_config

from . import runtime as rt
from .data import Samples, file_digest, make_samples
from .models import build, describe, load_weights
from .subspace import Subspace


def normalise(config):
    cfg = default_config()
    cfg.update(copy.deepcopy(config))
    for key in ("data", "train", "probe"):
        cfg[key] = {**default_config()[key], **cfg[key]}
    if cfg["schema"] != SCHEMA:
        raise ValueError("实验配置版本不适用。")
    train = cfg["train"]
    if int(train["batch"]) < 1 or not 0 < float(train["lr"]) < 100:
        raise ValueError("请检查学习率和批量大小。")
    if not cfg.get("name", "").strip():
        raise ValueError("请填写实验名称。")
    return cfg


def optimizer(params, cfg):
    kw = {"lr": float(cfg["lr"]), "weight_decay": float(cfg.get("decay", 0))}
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(params, momentum=float(cfg.get("momentum", 0.9)), **kw)
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(params, **kw)
    if cfg["optimizer"] != "adam":
        raise ValueError("未知优化器。")
    return torch.optim.Adam(params, **kw)


@torch.no_grad()
def evaluate(model, samples, rows, device, batch=512):
    if not len(rows):
        raise ValueError("选定样本为空。")
    was_training = model.training
    model.eval()
    try:
        loss, right = 0.0, 0
        for i in range(0, len(rows), batch):
            x, y = samples.take(rows[i : i + batch], device)
            logits = model(x)
            loss += F.cross_entropy(logits, y, reduction="sum").item()
            right += int((logits.argmax(1) == y).sum())
        return {"loss": loss / len(rows), "acc": right / len(rows), "n": len(rows)}
    finally:
        model.train(was_training)


class Session:
    """The mutable head belongs to one run. Historical views must fork to train."""

    def __init__(self, store, cfg, data, net, device, saved=None):
        self.store, self.cfg, self.data, self.net, self.device = store, cfg, data, net, device
        self.train = t = cfg["train"]
        self.step, self.elapsed = 0, 0.0
        self.net.eval()
        self.sub = (
            Subspace(net, cfg["subspace"], store, (saved or {}).get("subspace"))
            if cfg.get("subspace")
            else None
        )
        params = [self.sub.u] if self.sub is not None else [p for p in net.parameters() if p.requires_grad]
        if not params:
            raise ValueError("模型中没有可训练参数。")
        self.opt = optimizer(params, t)
        self.budget = int(t["steps"])
        n = sum(p.numel() for p in net.parameters())
        self.interval = int(t.get("interval", 0)) or min(
            500, max(25, ((12 * n * self.budget) // 500_000_000) + 1)
        )
        self.validate_every = max(1, int(t.get("validate_every", 10)))
        self.epoch = -1
        self.batch = min(len(data.splits["train"]), int(t["batch"]))
        self.batches = (len(data.splits["train"]) + self.batch - 1) // self.batch
        if self.batches > 1 and len(data.splits["train"]) % self.batch == 1 and self.batch > 1:
            self.batches -= 1  # merge the singleton into the preceding batch for BatchNorm
        self.order = None
        self.rng = None
        self.verification = {"kind": "live", "from": 0, "steps": 0, "errors": []}
        self._head = 0
        self._broken = False

    @classmethod
    def create(cls, store, config, *, data=None, net=None, parent=None, parent_step=None, key=None):
        cfg = normalise(config)
        t = cfg["train"]
        device = rt.device_for(t["device"])
        rt.configure(t)
        rt.seed_all(int(t["seed"]))
        data = data or make_samples(cfg["data"], store.root / "datasets")
        if cfg.get("reference_check") and data.fingerprint() != cfg["reference_check"]["dataset"]:
            raise ValueError("参考核对之后数据源发生变化，请重新检查输入。")
        if net is None:
            net = build(cfg["model"], data.shape, data.classes, device)
            weight_path = cfg.get("weights")
            if weight_path:
                cfg["weights_sha256"] = file_digest(weight_path)
                load_weights(net, weight_path, device)
        else:
            net.to(device)
        expected = cfg.get("reference_check", {}).get("model_hash")
        if expected and rt.hash_state(net.state_dict()) != expected:
            raise ValueError("参考核对后模型或权重发生变化，请重新核对。")
        describe(net, data.x[:2].to(device), data.classes)
        obj = cls(store, cfg, data, net, device)
        # Control dropout independently of random numbers consumed in net construction.
        rt.seed_all(int(t["seed"]) + 1_000_003)
        obj.rng = rt.rng_state(device)
        v = evaluate(net, data, data.splits["val"], device)
        if not np.isfinite(v["loss"]):
            raise ValueError("初始损失不是有限值。")
        obj.record0 = {
            "step": 0,
            "loss": None,
            "acc": None,
            "v_loss": v["loss"],
            "v_acc": v["acc"],
            "lr": t["lr"],
            "state_hash": obj.state_hash(),
            "elapsed": 0.0,
        }
        obj.rid = store.register(
            cfg,
            store.save_samples(data),
            rt.environment(device),
            parent=parent,
            parent_step=parent_step,
            key=key,
        )
        obj.snapshot("initial")
        store.record(obj.rid, obj.record0)
        store.status(obj.rid, "paused")
        return obj

    def state_hash(self):
        return rt.hash_state(
            (
                self.step,
                self.net.state_dict(),
                self.opt.state_dict(),
                self.rng,
                self.sub.u if self.sub else None,
            )
        )

    @property
    def head(self):
        return self._head

    def batch_indices(self, step):
        epoch, which = divmod(step, self.batches)
        if epoch != self.epoch:
            rng = np.random.default_rng(np.random.SeedSequence([int(self.train["seed"]), epoch]))
            self.order = rng.permutation(self.data.splits["train"])
            self.epoch = epoch
        end = None if which == self.batches - 1 else (which + 1) * self.batch
        return self.order[which * self.batch : end]

    def snapshot(self, reason="manual"):
        if self._broken or self.verification["kind"] == "failed":
            raise ValueError("当前状态无法校验，请重新打开实验。")
        state = {
            "schema": SCHEMA,
            "step": self.step,
            "run": self.rid,
            "model": self.net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "rng": self.rng,
            "elapsed": self.elapsed,
            "next": self.batch_indices(self.step).tolist(),
            "subspace": self.sub.state() if self.sub else None,
        }
        self.store.checkpoint(self.rid, self.step, state, reason)

    @torch.enable_grad()
    def update(self, *, replay=False, force_eval=False):
        # A projection or interpolation may invoke replay inside a no_grad block.
        if self._broken or self.verification["kind"] == "failed":
            raise ValueError("请重新载入最近的可用快照。")
        if not replay and self.step != self._head:
            raise ValueError("当前为历史步骤。请从此步创建分支，或返回最新一步再继续。")
        begin = time.perf_counter()
        rt.configure(self.train)
        rt.restore_rng(self.rng, self.device)
        indices = self.batch_indices(self.step)
        x, y = self.data.take(indices, self.device)
        self._broken = True
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        logits = (self.sub or self.net)(x)
        loss = F.cross_entropy(logits, y)
        if not bool(loss.isfinite()):
            raise FloatingPointError("训练损失非有限，已停止。请调低学习率并从历史步骤建分支。")
        loss.backward()
        self.opt.step()
        if self.sub:
            self.sub.materialize()
        self.net.eval()
        self.step += 1
        self.rng = rt.rng_state(self.device)
        record = {
            "step": self.step,
            "loss": loss.item(),
            "acc": (logits.detach().argmax(1) == y).float().mean().item(),
            "batch_hash": hashlib.sha256(indices.tobytes()).hexdigest(),
            "lr": self.opt.param_groups[0]["lr"],
            "state_hash": self.state_hash(),
        }
        if not replay and (force_eval or self.step % self.validate_every == 0 or self.step == self.budget):
            val = evaluate(self.net, self.data, self.data.splits["val"], self.device)
            if not np.isfinite(val["loss"]):
                raise FloatingPointError("验证损失非有限。")
            record.update(v_loss=val["loss"], v_acc=val["acc"])
        self.elapsed += time.perf_counter() - begin
        record["elapsed"] = self.elapsed
        self._broken = False
        if not replay:
            self.store.record(self.rid, record)
            self._head = self.step
            self.verification = {"kind": "live", "from": self.step, "steps": 0, "errors": []}
            if self.step % self.interval == 0:
                self.snapshot("auto")
        return record

    def train_steps(self, n, progress=None, cancel=None):
        if n < 0:
            raise ValueError("训练步数不可为负。")
        started = self.step
        for i in range(n):
            if cancel and cancel():
                break
            rec = self.update(force_eval=i == n - 1)
            if progress:
                progress(rec)
        complete = self.step == started + n
        self.finish("done" if complete else "paused")
        return complete

    def finish(self, status="paused"):
        if self.head == self.step and not self._broken:
            self.snapshot("end" if status == "done" else "pause")
            self.store.status(self.rid, status)

    @classmethod
    def open(cls, store, rid, step=None, *, data=None, device=None, progress=None):
        run = store.run(rid)
        step = run["head"] if step is None else int(step)
        if not 0 <= step <= run["head"]:
            raise ValueError("训练步超出已完成范围。")
        cfg = normalise(run["config"])
        t = cfg["train"]
        # Runs predating the explicit switch used the cuDNN default (TF32 allowed).
        if "cudnn_tf32" not in run["config"]["train"]:
            t["cudnn_tf32"] = bool(run["env"].get("cudnn_tf32", True))
        device = rt.device_for(device or run["env"]["device"])
        rt.configure(t)
        if data is None or data.fingerprint() != run["dataset"]:
            data = Samples.load(store.data_path(run["dataset"]), run["dataset"])
        saved, errors = store.nearest(rid, step)
        rt.seed_all(int(t["seed"]))
        net = build(cfg["model"], data.shape, data.classes, device)
        net.load_state_dict(saved["model"], strict=True)
        obj = cls(store, cfg, data, net, device, saved)
        obj.rid = rid
        obj.opt.load_state_dict(saved["optimizer"])
        obj.step, obj.elapsed, obj.rng = saved["step"], saved["elapsed"], saved["rng"]
        obj._head = run["head"]
        if obj.batch_indices(obj.step).tolist() != saved["next"]:
            raise ValueError("快照中的下一批样本与当前划分不符。")
        ref = store.history(rid, obj.step, step)
        if not ref or len(ref) != step - obj.step + 1:
            raise ValueError("训练历史不完整。")
        verify = {
            "kind": "snapshot" if step == obj.step else "replayed",
            "from": obj.step,
            "steps": step - obj.step,
            "errors": errors,
            "checked": 0,
            "reference": ref[-1]["state_hash"],
            "mismatch": None,
            "max_loss_error": 0.0,
        }
        actual = obj.state_hash()
        if ref[0]["state_hash"] != actual:
            verify.update(kind="failed", mismatch=obj.step)
        for expected in ref[1:]:
            got = obj.update(replay=True)
            verify["checked"] += 1
            verify["max_loss_error"] = max(verify["max_loss_error"], abs(got["loss"] - expected["loss"]))
            actual = got["state_hash"]
            if (
                actual != expected["state_hash"]
                or got["batch_hash"] != expected["batch_hash"]
                or got["loss"] != expected["loss"]
            ) and verify["mismatch"] is None:
                verify.update(kind="failed", mismatch=obj.step)
            if progress:
                progress(obj.step, step)
        verify["actual"] = actual
        obj.verification = verify
        return obj

    def summary(self):
        run = self.store.run(self.rid)
        run["config"]["train"]["cudnn_tf32"] = self.train["cudnn_tf32"]
        run["env"].setdefault("cudnn_tf32", self.train["cudnn_tf32"])
        layers = describe(self.net, self.data.x[:2].to(self.device), self.data.classes)
        return {
            "run": run,
            "step": self.step,
            "head": self.head,
            "verify": self.verification,
            "snapshots": self.store.checkpoints(self.rid),
            "interval": self.interval,
            "elapsed": self.elapsed,
            "device": str(self.device),
            "data": self.data.summary(),
            "model": layers,
            "history": self.store.history(self.rid),
        }
