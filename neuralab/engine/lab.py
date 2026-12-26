"""Local application service shared by the GUI worker and scripted experiments."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from neuralab.config import default_config
from neuralab.store import Store, new_id, save_json

from . import runtime as rt
from .data import file_digest, make_samples
from .export import export_run, export_study, save_weights
from .geometry import effective_dimension, interpolation, landscape, representations, trajectory
from .inspection import inspect, trace_sample
from .interventions import fork_session, prepare
from .models import authorize, build, describe, load_weights, observe
from .reproduction import repeat_plan
from .response import response_map
from .scans import ablations, coverage, rank_scan
from .studies import design, run_study
from .training import Session, normalise

METHODS = {
    "ablate": ablations,
    "rank": rank_scan,
    "response": response_map,
    "pca": representations,
    "trajectory": trajectory,
    "interpolate": interpolation,
    "surface": landscape,
    "effective": effective_dimension,
}


def choose_layer(info):
    dense = [r for r in info["layers"] if r["matrix"]]
    if not dense:
        return info["layers"][0]["name"]
    return max(dense, key=lambda r: min(r["matrix"]))["name"]


class Laboratory:
    def __init__(self, root=None):
        rt.setup()
        self.store = Store(root)
        self.current = self.view = None
        self.prepared_study = None

    def close(self):
        self.store.close()

    def listing(self):
        studies = []
        for study in self.store.studies():
            studies.append(
                {
                    k: study[k]
                    for k in ("id", "title", "kind", "status", "summary", "estimate")
                    if k in study
                }
            )
        return {
            "runs": self.store.list_runs(),
            "studies": studies,
            "observations": self.store.observations(self.current.rid) if self.current else [],
        }

    def describe(self):
        return {**self.current.summary(), **self.listing()}

    def _switch(self, new):
        self.current = new
        self.view = None
        return self.describe()

    def _preview_config(self, config):
        cfg = normalise(config)
        rt.seed_all(cfg["train"]["seed"])
        data = make_samples(cfg["data"], self.store.root / "datasets")
        net = build(cfg["model"], data.shape, data.classes)
        if cfg.get("weights"):
            load_weights(net, cfg["weights"])
        rows = data.splits["val"][:12]
        x, y = data.take(rows, "cpu")
        info = describe(net, x, data.classes)
        with torch.no_grad():
            scores = net.eval()(x)
        verification = {}
        ref_details = {}
        if cfg.get("reference"):
            ref_details = {
                "sha256": file_digest(cfg["reference"]),
                "model_hash": rt.hash_state(net.state_dict()),
                "atol": 2.0e-5,
                "rtol": 1.0e-4,
            }
            with np.load(cfg["reference"], allow_pickle=False) as ref, torch.no_grad(), observe(net) as f:
                if "x" not in ref or "logits" not in ref:
                    raise ValueError("参考 NPZ 需要 x 和 logits。")
                xref = ref["x"].astype("float32")
                if xref.shape[1:] != data.shape or not len(xref):
                    raise ValueError(f"参考输入应具有形状 N × {data.shape}，收到 {xref.shape}。")
                if not np.isfinite(xref).all():
                    raise ValueError("参考输入含非有限值。")
                if "y" in ref and "ids" not in ref:
                    raise ValueError("参考标签 y 需要提供 ids 才能与样本逐行核对。")
                ref_details["n"] = len(xref)
                if "classes" in ref and ref["classes"].astype(str).tolist() != data.meta["classes"]:
                    raise ValueError("参考类别顺序与所载入数据不符。")
                if "ids" in ref:
                    rowmap = {str(key): i for i, key in enumerate(data.ids)}
                    ix = [rowmap.get(str(s), -1) for s in ref["ids"]]
                    if len(ix) != len(xref) or min(ix) < 0 or len(set(ix)) != len(ix):
                        raise ValueError("参考样本编号缺失、重复或与输入不匹配。")
                    actual_x = data.x[ix].numpy()
                    if not np.allclose(actual_x, xref, atol=2.0e-5, rtol=1.0e-4):
                        raise ValueError("参考输入与对应样本的预处理结果不符。")
                    if "y" in ref and not np.array_equal(data.y[ix].numpy(), ref["y"]):
                        raise ValueError("参考标签与对应样本不符。")
                    ref_details["rows"] = ix
                    verification["x"] = float(np.max(np.abs(actual_x - xref)))
                logits = net(torch.from_numpy(xref))
                for name in ("logits", *[k for k in ref if k.startswith("tap.")]):
                    if name != "logits" and name[4:] not in f:
                        raise ValueError(f"参考调用 {name} 未执行，请检查 TAPS 与样本路径。")
                    pred = logits if name == "logits" else f[name[4:]]
                    actual = pred.detach().cpu().numpy()
                    if actual.shape != ref[name].shape:
                        raise ValueError(f"{name} 与参考形状不一致。")
                    if not np.isfinite(actual).all() or not np.isfinite(ref[name]).all():
                        raise ValueError(f"{name} 含有非有限值，无法核对。")
                    error = float(np.max(np.abs(actual - ref[name])))
                    verification[name] = error
                    if not np.allclose(actual, ref[name], rtol=1.0e-4, atol=2.0e-5):
                        raise ValueError(f"{name} 与参考输出不符，最大绝对差 {error:.5g}。")
        return {
            "data": data.summary(),
            "model": info,
            "x": x.numpy(),
            "y": y.numpy(),
            "reference_meta": ref_details,
            "rows": rows,
            "ids": data.ids[rows],
            "logits": scores.numpy(),
            "reference": verification,
        }

    def action(self, op, args, notify=None, cancel=None):
        notify = notify or (lambda event, value: None)
        cancel = cancel or (lambda: False)
        last = [0.0]

        def progress(done, total):
            if time.monotonic() - last[0] > 0.10 or done >= total:
                notify("progress", {"done": done, "total": total})
                last[0] = time.monotonic()

        s, store = self.current, self.store
        if s is not None:
            rt.configure(s.train)
        if op == "info":
            return {"env": rt.environment(rt.device_for("auto")), "home": str(store.root), **self.listing()}
        if op == "authorize":
            authorize(args["path"], args["sha256"])
            return True
        if op == "preview_config":
            return self._preview_config(args["config"])
        if op == "restore":
            from .portable import restore_run

            return self._switch(restore_run(store, args["folder"], args.get("source")))
        if op == "list":
            return self.listing()
        if op == "create":
            config = dict(args["config"])
            if config.get("reference"):
                checked = self._preview_config(config)
                config["reference_check"] = {
                    **checked["reference_meta"],
                    "max_errors": checked["reference"],
                    "dataset": checked["data"]["hash"],
                    "device": "cpu",
                }
            return self._switch(Session.create(store, config))
        if op == "open":
            return self._switch(
                Session.open(
                    store, args["run"], args.get("step"), data=s.data if s else None, progress=progress
                )
            )
        if op == "bootstrap":
            runs = [r for r in store.list_runs() if not r.get("study")]
            if runs:
                rid = args.get("run") if args.get("run") in {r["id"] for r in runs} else runs[0]["id"]
                return self._switch(Session.open(store, rid, progress=progress))
            cfg = default_config()
            cfg["name"] = "双月 · 基准模型"
            first = Session.create(store, cfg)
            first.train_steps(
                cfg["train"]["steps"], lambda row: progress(row["step"], first.budget), cancel
            )
            return self._switch(first)
        if op == "study_get":
            return store.study(args["id"])
        if op == "study_detail":
            from .replication import load_artifact

            study = store.study(args["id"])
            task = next(t for t in study["tasks"] if t["id"] == args["task"])
            return load_artifact(store, task, args["label"])
        if op == "study_export":
            return export_study(store, store.study(args["id"]), args.get("root"))
        if op == "load_observation":
            return store.observation(args["id"])
        if not s:
            raise ValueError("请先新建或加载实验。")
        if "expect" in args and args["expect"] != [s.rid, s.step]:
            raise ValueError("当前快照已经变化，已阻止过期操作。")
        if op == "snapshot":
            s.snapshot()
            return self.describe()
        if op == "dataset":
            return {**s.data.arrays(), "metadata": s.data.summary()}
        if op == "note":
            store.annotate(s.rid, args["name"], args["note"])
            return self.describe()
        if op == "fork":
            return self._switch(fork_session(s, **args["fork"]))
        if op == "train":
            if s.cfg.get("study"):
                raise ValueError("请在批量实验中恢复任务。自行续训可从该步新建独立分支。")
            start = s.step
            self.view = None
            duration = int(args["steps"])
            if not 1 <= duration <= 10_000_000:
                raise ValueError("训练步数超出范围。")
            show = args.get("live")
            records = []
            next_view = time.monotonic() + 0.35

            def tick(row):
                nonlocal next_view
                records.append(row)
                if time.monotonic() - last[0] > 0.14 or row["step"] == start + duration:
                    notify("steps", {"records": records.copy(), "done": s.step - start, "total": duration})
                    records.clear()
                    last[0] = time.monotonic()
                if show and time.monotonic() >= next_view and not cancel():
                    req = {**show, "preview": True, "operations": []}
                    notify("live", inspect(s, req))
                    next_view = time.monotonic() + 0.45

            try:
                s.train_steps(duration, tick, cancel)
            except Exception:
                store.status(s.rid, "failed")
                self.current = Session.open(store, s.rid, data=s.data)
                raise
            return self.describe()
        if op == "inspect":
            result = inspect(s, args["request"], cancel=cancel)
            if not result["preview"]:
                self.view = result
            return result
        if op == "trace":
            req = args["request"]
            view = prepare(s.net, req.get("operations", []), s.data)
            return trace_sample(s, view, req["layer"], req.get("sample"))
        if op == "save_view":
            req = args["request"]
            if self.view is None or self.view["request"] != req or self.view["step"] != s.step:
                self.view = inspect(s, req, cancel=cancel)
            oid = store.save_observation(s.rid, s.step, "inspect", req, self.view)
            return {"id": oid, **self.listing()}
        if op == "analysis":
            req, kind = args["request"], args["method"]
            started = time.perf_counter()
            result = METHODS[kind](s, req, progress, cancel)
            if kind == "ablate":
                result["coverage"] = coverage(s, result)
            result.update(
                run=s.rid,
                step=s.step,
                request=req,
                kind=kind,
                state=s.state_hash(),
                elapsed=time.perf_counter() - started,
                verification=s.verification,
                data_hash=s.data.fingerprint(),
                calculated_with=rt.source_identity(),
            )
            oid = store.save_observation(s.rid, s.step, kind, req, result)
            return {"id": oid, "result": result, "observations": store.observations(s.rid)}
        if op == "study_repeat":
            self.prepared_study = repeat_plan(store.study(args["id"]))
            return self.prepared_study
        if op == "study_plan":
            self.prepared_study = design(s, args["request"])
            return self.prepared_study
        if op == "study_run":
            if self.prepared_study and self.prepared_study["id"] == args["id"]:
                plan = self.prepared_study
                self.prepared_study = None
            else:
                plan = store.study(args["id"])
            result = run_study(store, plan, progress, cancel, data=s.data)
            rt.configure(s.train)
            return {"study": result, **self.listing()}
        if op == "export_weights":
            view = prepare(s.net, args.get("operations", []), s.data)
            if view.dynamic:
                raise ValueError("临时激活依赖输入，请导出对照实验。")
            out = Path(args["root"]) / ("model_" + new_id())
            out.mkdir(parents=True)
            save_weights(out, view.net)
            save_json(
                out / "metadata.json",
                {
                    "classes": s.data.meta["classes"],
                    "shape": s.data.shape,
                    "source": [s.rid, s.step],
                    "operations": view.log,
                    "transforms": s.data.meta,
                },
            )
            return str(out)
        if op == "export":
            if args.get("id"):
                result = store.observation(args["id"])
            else:
                req = args.get("request")
                if req and (
                    self.view is None or self.view["request"] != req or self.view["step"] != s.step
                ):
                    self.view = inspect(s, req, cancel=cancel)
                result = self.view
            return export_run(s, root=args.get("root"), result=result, include_data=args.get("data", True))
        raise KeyError(op)
