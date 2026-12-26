"""Counterfactual edits. Always derive a fresh network from a read-only reference."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .models import (
    Factors,
    Graph,
    Node,
    graph_copy,
    matrix,
    module_for,
    observe,
    remove_neurons,
    replace_factors,
    stable_svd,
    weight_module,
)


def indices(op, width=None):
    values = sorted({int(i) for i in op.get("indices", [])})
    if not values or min(values) < 0 or (width is not None and max(values) >= width):
        raise ValueError("请给出有效的单元编号，首个单元编号为 0。")
    return values


def reconstruct_svd(decomposition, k):
    u, s, vh = decomposition
    return (u[:, :k] * s[:k]) @ vh[:k, :]


def truncate(w, k):
    if not 0 <= k <= min(w.shape):
        raise ValueError(f"秩须在 0 到 {min(w.shape)} 之间。")
    decomposition = stable_svd(w)
    s = decomposition[1]
    return (w.clone() if k == len(s) else reconstruct_svd(decomposition, k).to(w)), s


def first_linear(net, key):
    if not isinstance(net, Graph):
        return False
    position = int(key[1:]) - 1
    return (
        net.spec["layers"][position]["type"] == "dense"
        and sum(node.op is weight_module(net, key) for node in net.layers.values()) == 1
        and all(
            r["type"] in ("identity", "flatten") and r.get("activation", "identity") == "identity"
            for r in net.spec["layers"][:position]
        )
    )


def quantize(w, bits):
    if bits in ("fp16", "bf16"):
        dtype = torch.float16 if bits == "fp16" else torch.bfloat16
        return w.to(dtype).to(w), 1.0
    bits = int(bits)
    if not 2 <= bits <= 16:
        raise ValueError("对称量化位宽支持 2 到 16 位。")
    limit = 2 ** (bits - 1) - 1
    scale = float(w.abs().max()) / limit or 1.0
    return (w / scale).round().clamp(-limit, limit) * scale, scale


@dataclass
class Prepared:
    net: torch.nn.Module
    dynamic: list
    log: list

    @property
    def patches(self):
        return any(op["kind"] == "patch" for op in self.dynamic)

    @contextmanager
    def applied(self, clean=None, capture=None):
        """clean is a dict of unperturbed features, with matching order and row count."""
        modified = set()

        def alter(key, y):
            out = y
            for i, op in enumerate(self.dynamic):
                if op["layer"] != key:
                    continue
                modified.add(i)
                ix = indices(op, out.shape[1])
                where = (slice(None), ix)
                if op.get("position") is not None:
                    r, c = map(int, op["position"])
                    if out.ndim != 4 or not 0 <= r < out.shape[2] or not 0 <= c < out.shape[3]:
                        raise ValueError("空间位置越界。")
                    where += (r, c)
                out = out.clone()
                if op["kind"] == "patch":
                    if clean is None or key not in clean or clean[key].shape != out.shape:
                        raise ValueError("回填需要相同形状的原始激活。")
                    out[where] = clean[key][where].detach()
                elif op["kind"] == "gain":
                    out[where] = out[where] * float(op["value"])
                else:
                    out[where] = float(op.get("value", 0.0))
            return out

        if capture is False and not self.dynamic:
            yield {}
            return
        choose = None if capture is None else set(capture or []) | {op["layer"] for op in self.dynamic}
        with observe(self.net, alter, select=choose) as values:
            yield values
            if len(modified) != len(self.dynamic):
                raise ValueError("有干预位置未实际执行。请检查网络路径与调用编号。")

    def predict(self, x, baseline=None, clean_x=None):
        clean = None
        if self.patches:
            with torch.no_grad(), observe(baseline, select={o["layer"] for o in self.dynamic}) as clean:
                baseline(clean_x if clean_x is not None else x)
        with self.applied(clean, capture=False):
            return self.net(x)


@torch.no_grad()
def prepare(reference, operations, data):
    """Apply ordered edits in isolation. No-op preview uses the original in eval mode."""
    net = graph_copy(reference).eval() if operations else reference
    logs, dynamic = [], []
    for spec in copy.deepcopy(operations):
        kind, key = spec["kind"], spec["layer"]
        layer = module_for(net, key)
        op = weight_module(net, key)
        if kind in ("set", "patch", "gain", "mask"):
            # A persistent mask runs inside Node.forward before hooks. Once a
            # dynamic edit exists on this call, later masks must stay in order.
            if (
                kind == "mask"
                and isinstance(layer, Node)
                and spec.get("position") is None
                and not any(item["layer"] == key for item in dynamic)
            ):
                ix = indices(spec, net.sizes[key][0])
                layer.row["mask"] = sorted(set(layer.row.get("mask", [])) | set(ix))
            else:
                dynamic.append(spec)
            logs.append(spec)
            continue
        if kind == "delete":
            if dynamic:
                raise ValueError("请先完成结构删除，再在新编号上施加临时激活干预。")
            count = sum(p.numel() for p in net.parameters())
            remove_neurons(net, key, indices(spec))
            spec["removed"] = count - sum(p.numel() for p in net.parameters())
            logs.append(spec)
            continue
        if kind == "factor":
            replace_factors(net, key, int(spec["rank"]))
            logs.append(spec)
            continue
        if isinstance(op, Factors):
            replace_factors(net, key)
            op = weight_module(net, key)
            spec["materialized"] = True
        w = matrix(op)
        if w is None:
            raise ValueError("此处没有可修改的二维权重。请选择全连接或卷积层。")
        orig = w.detach().clone()
        value = spec.get("value")
        if kind == "rank":
            k = int(spec["rank"])
            updated, s = truncate(w, k)
            spec.update(tail_sq=float(s[k:].square().sum()), rank_max=len(s))
        elif kind == "project":
            if data.plane is None or not first_linear(net, key) or w.shape[1] != len(data.plane):
                raise ValueError("已知平面投影仅适用于直接读取嵌入数据的第一层全连接权重。")
            q = torch.as_tensor(data.plane, device=w.device, dtype=torch.float64)
            updated = ((w.double() @ q) @ q.T).to(w)
        elif kind in ("weight", "bias"):
            row = int(spec["row"])
            if not 0 <= row < w.shape[0]:
                raise ValueError("行号越界。")
            updated = w.clone()
            if kind == "bias":
                if getattr(op, "bias", None) is None:
                    raise ValueError("当前层没有偏置项。")
                spec["before"] = float(op.bias[row])
                op.bias[row] = float(value)
                if not torch.isfinite(op.bias).all():
                    raise ValueError("编辑产生了非有限偏置。")
            else:
                col = int(spec["col"])
                if not 0 <= col < w.shape[1]:
                    raise ValueError("列号越界。")
                spec["before"] = float(w[row, col])
                updated[row, col] = float(value)
        elif kind == "noise":
            noise = torch.randn(w.shape, generator=torch.Generator().manual_seed(int(spec["seed"])))
            updated = w + noise.to(w) * float(spec["sigma"])
        elif kind == "quant":
            updated, spec["scale"] = quantize(w, spec["bits"])
        elif kind == "scale":
            updated = w * float(value)
        else:
            raise ValueError(f"未知干预 {kind}。")
        if not torch.isfinite(updated).all():
            raise ValueError("编辑产生了非有限权重。")
        op.weight.copy_(updated.reshape_as(op.weight))
        if not torch.equal(matrix(op), updated):
            raise ValueError("该权重由参数化函数生成，不能直接编辑。")
        spec["delta_sq"] = float((updated.double() - orig.double()).square().sum().cpu())
        logs.append(spec)
    return Prepared(net, dynamic, logs)


def fork_session(
    session,
    operations=None,
    *,
    mode="edit",
    layer=None,
    rank=None,
    name=None,
    training=None,
    study="",
    key=None,
):
    from .training import Session

    if session.verification["kind"] == "failed":
        raise ValueError("无法基于重放未通过校验的状态创建分支。")
    if mode not in ("edit", "A", "B", "C"):
        raise ValueError("分支类型无效。")
    ops = copy.deepcopy(operations or []) if mode == "edit" else []
    if mode in ("B", "C"):
        ops = [{"kind": "rank" if mode == "B" else "factor", "rank": int(rank), "layer": layer}]
    view = prepare(session.net, ops, session.data)
    if view.dynamic:
        raise ValueError(
            "临时激活回填、空间位置或调用级修改依赖具体输入。请保存对照，或使用图模型的整单元屏蔽建立续训分支。"
        )
    if not ops:
        view.net = graph_copy(session.net)
    cfg = copy.deepcopy(session.cfg)
    for old in ("subspace", "weights", "weights_sha256", "reference", "reference_check"):
        cfg.pop(old, None)
    if isinstance(view.net, Graph):
        cfg["model"] = copy.deepcopy(view.net.spec)
    cfg["name"] = name or f"{session.store.run(session.rid)['name']} · {mode} @{session.step}"
    cfg["branch"] = {
        "mode": mode,
        "layer": layer,
        "rank": rank,
        "operations": view.log,
        "reset_optimizer": True,
        "origin_hash": session.state_hash(),
    }
    cfg["study"] = study
    cfg["train"].update(training or {})
    return Session.create(
        session.store,
        cfg,
        net=view.net,
        data=session.data,
        parent=session.rid,
        parent_step=session.step,
        key=key,
    )
