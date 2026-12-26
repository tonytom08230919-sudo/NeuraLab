"""Shape-checked graph models and opt-in adapters for trusted local Python."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from neuralab.config import NODE_TYPES

from .data import file_digest

ACT = {
    "identity": nn.Identity,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "sigmoid": nn.Sigmoid,
}
TRUSTED = set()  # process-local consent, never read from an experiment file


class NeedsTrust(PermissionError):
    def __init__(self, path, digest):
        self.path, self.digest = str(path), digest
        super().__init__("需要确认此本地模型的 Python 源文件。")


def authorize(path, expected_sha256):
    source = Path(path).resolve(strict=True)
    if file_digest(source) != expected_sha256:
        raise ValueError("确认期间模型源码发生变化，请重新检查。")
    TRUSTED.add((str(source), expected_sha256))


def _external(spec, shape, classes):
    path = Path(spec["path"]).resolve(strict=True)
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if spec.get("sha256", digest) != digest:
        raise ValueError("模型源码已改变。要保留原实验，请恢复原文件或新建实验。")
    if (str(path), digest) not in TRUSTED:
        raise NeedsTrust(path, digest)
    spec["sha256"] = digest
    spec["path"] = str(path)
    name = "_neuralab_external_" + digest
    if name not in sys.modules:
        obj = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(obj)
        sys.modules[name] = mod
        sys.path.insert(0, str(path.parent))
        try:
            # Execute exactly the reviewed bytes, with process-local consent above.
            exec(compile(source, str(path), "exec"), mod.__dict__)  # noqa: S102
        except BaseException:
            sys.modules.pop(name, None)
            raise
        finally:
            sys.path.pop(0)
    mod = sys.modules[name]
    net = mod.build_model(tuple(shape), int(classes))
    if not isinstance(net, nn.Module):
        raise TypeError("build_model 必须返回 torch.nn.Module。")
    names = getattr(mod, "TAPS", None)
    if names is not None:
        if (
            not isinstance(names, (list, tuple))
            or not names
            or len(names) != len(set(names))
            or any(not key or key == "input" or "#" in key for key in names)
        ):
            raise ValueError("TAPS 须列出不重复的模块路径。input 和 # 保留给平台。")
        for key in names:
            net.get_submodule(key)
        if len(set(map(id, (net.get_submodule(key) for key in names)))) != len(names):
            raise ValueError("共享层请在 TAPS 中只列出一个模块路径，调用会自动编号。")
        net._lab_taps = list(names)
    return net


class Factors(nn.Module):
    """Trainable UV+b for a matrix or an output-channel unfolding of a 2D kernel."""

    def __init__(self, inputs, outputs, rank, bias=True, *, kernel=None, stride=1, padding=0):
        super().__init__()
        width = inputs if kernel is None else inputs * kernel**2
        if not 1 <= rank <= min(width, outputs):
            raise ValueError("双因子的内维度须位于有效范围。")
        if kernel is None:
            self.down = nn.Linear(inputs, rank, bias=False)
            self.up = nn.Linear(rank, outputs, bias=bias)
        else:
            self.down = nn.Conv2d(inputs, rank, kernel, stride=stride, padding=padding, bias=False)
            self.up = nn.Conv2d(rank, outputs, 1, bias=bias)

    @property
    def weight(self):
        matrix = self.up.weight.flatten(1) @ self.down.weight.flatten(1)
        return matrix.view(matrix.shape[0], *self.down.weight.shape[1:])

    @property
    def bias(self):
        return self.up.bias

    def forward(self, x):
        return self.up(self.down(x))


class Node(nn.Module):
    def __init__(self, row, shape, classes):
        super().__init__()
        self.row = row
        kind = row["type"]
        units = int(row.get("units", 0)) or classes
        kernel = int(row.get("kernel", 3))
        bias = row.get("bias", True)
        if kind not in NODE_TYPES:
            raise ValueError(f"不支持的节点 {kind}")
        if kind == "dense":
            if len(shape) != 1:
                raise ValueError("全连接层需要向量输入。请先添加 flatten。")
            if units * shape[0] > 75_000_000:
                raise ValueError("此层超过 7500 万个权重。请先降低输入分辨率或加入池化。")
            self.op = (
                Factors(shape[0], units, int(row["rank"]), bias)
                if row.get("rank")
                else nn.Linear(shape[0], units, bias=bias)
            )
        elif kind == "conv":
            if len(shape) != 3:
                raise ValueError("卷积需要 C × H × W 图像输入。")
            if units * shape[0] * kernel**2 > 75_000_000:
                raise ValueError("此层超过 7500 万个权重。请减小卷积核或通道数。")
            padding = int(row.get("padding", kernel // 2))
            stride = int(row.get("stride", 1))
            self.op = (
                Factors(
                    shape[0], units, int(row["rank"]), bias, kernel=kernel, stride=stride, padding=padding
                )
                if row.get("rank")
                else nn.Conv2d(shape[0], units, kernel, padding=padding, stride=stride, bias=bias)
            )
        elif kind == "flatten":
            self.op = nn.Flatten()
        elif kind == "batchnorm":
            self.op = (nn.BatchNorm1d if len(shape) == 1 else nn.BatchNorm2d)(shape[0])
        elif kind == "dropout":
            self.op = nn.Dropout(float(row.get("p", 0.2)))
        elif kind in ("avgpool", "maxpool"):
            if len(shape) != 3:
                raise ValueError("空间池化需要图像特征图。")
            self.op = (nn.MaxPool2d if kind == "maxpool" else nn.AvgPool2d)(kernel)
        elif kind == "globalpool":
            if len(shape) != 3:
                raise ValueError("全局池化需要图像特征图。")
            self.op = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.op = nn.Identity()
        self.act = ACT[row.get("activation", "identity")]()

    def forward(self, x):
        x = self.act(self.op(x))
        if self.row.get("mask"):
            x = x.clone()
            x[:, self.row["mask"]] = 0
        return x


class Graph(nn.Module):
    """The default edge is from the previous node. A join may point to any earlier node."""

    def __init__(self, spec, shape, classes):
        super().__init__()
        self.layers = nn.ModuleDict()
        self.spec = spec
        self.sizes = {"input": tuple(shape)}
        xs = [torch.zeros((2,) + tuple(shape))]
        with torch.no_grad():
            for i, row in enumerate(spec["layers"], 1):
                key = f"L{i}"
                try:
                    inp = self._incoming(row, xs)
                    node = Node(row, inp.shape[1:], classes)
                    if row.get("share"):
                        origin = int(row["share"])
                        if not 1 <= origin < i or row["type"] not in ("dense", "conv"):
                            raise ValueError("共享权重须引用此前的全连接或卷积节点。")
                        other = self.layers[f"L{origin}"].op
                        if repr(other) != repr(node.op):
                            raise ValueError("共享层的输入、输出、偏置、秩与卷积配置必须完全匹配。")
                        node.op = other
                    self.layers[key] = node
                    out = node.eval()(inp)
                    if not out.numel():
                        raise ValueError("输出为空。")
                except (ValueError, RuntimeError, IndexError, KeyError) as e:
                    raise ValueError(f"{key} · {row.get('type')} 无法连接。{e}") from e
                self.sizes[key] = tuple(out.shape[1:])
                xs.append(out)
        if len(xs) < 2 or xs[-1].shape[1:] != (classes,):
            raise ValueError(f"输出须为 {classes} 个分类分数。当前形状为 {tuple(xs[-1].shape[1:])}。")
        self.train()

    @staticmethod
    def _incoming(row, xs):
        x = xs[-1]
        if row["type"] in ("add", "concat"):
            src = int(row["source"])
            if not 0 <= src < len(xs):
                raise ValueError("连接只能引用已有层，0 表示模型输入。")
            other = xs[src]
            if row["type"] == "concat":
                return torch.cat((x, other), dim=1)
            if x.shape != other.shape:
                raise ValueError("残差相加要求两侧形状完全相同。")
            return x + other
        return x

    def forward(self, x):
        xs = [x]
        for layer in self.layers.values():
            xs.append(layer(self._incoming(layer.row, xs)))
        return xs[-1]


def build(spec, shape, classes, device="cpu"):
    net = _external(spec, shape, classes) if spec["kind"] == "python" else Graph(spec, shape, classes)
    return net.to(device)


def load_weights(net, path, device="cpu"):
    if str(path).lower().endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(str(path), device=str(device))
    else:
        state = torch.load(path, map_location=device, weights_only=True)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state_dict", state))
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("请提供仅含模型参数和缓冲区的 state_dict 或 safetensors 文件。")
    # PyTorch loads aliases in order. Reject ambiguous checkpoints with two
    # different source tensors for one tied parameter instead of silently using the last.
    aliases = {}
    for key, target in net.state_dict(keep_vars=True).items():
        first = aliases.setdefault(id(target), key)
        if first != key and first in state and key in state and not torch.equal(state[first], state[key]):
            raise ValueError(f"共享参数 {first} 与 {key} 对应的权重不一致。")
    net.load_state_dict(state, strict=True)


def taps(net):
    if isinstance(net, Graph):
        return dict(net.layers.items())
    if hasattr(net, "_lab_taps"):
        return {s: net.get_submodule(s) for s in net._lab_taps}
    mods = {s: m for s, m in net.named_modules() if s and not list(m.children())}
    return mods or {"output": net}


def base_name(call):
    return call.rsplit("#", 1)[0] if "#" in call else call


def module_for(net, call):
    name = base_name(call)
    modules = taps(net)
    if name not in modules:
        raise ValueError(f"当前模型没有观测位置 {name}。")
    return modules[name]


def weight_module(net, call):
    layer = module_for(net, call)
    return layer.op if isinstance(layer, Node) else layer


def matrix(op):
    w = getattr(op, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim < 2:
        return None
    return w.flatten(1)


def dense_layer_spec(net, name):
    if not isinstance(net, Graph) or module_for(net, name).row["type"] != "dense":
        raise ValueError("该操作需要可编辑图中的全连接层。")
    return net.spec["layers"][int(name[1:]) - 1]


@contextlib.contextmanager
def observe(net, modify=None, select=None):
    """Hooks run per invocation, including repeated use of one module.

    'features' gives tensors for downstream autograd; no detached replay is
    substituted for the actual layer output unless explicitly requested.
    """
    features, calls, handles, versions = {}, {}, [], {}

    def install(name):
        def hook(mod, args, out):
            calls[name] = n = calls.get(name, 0) + 1
            key = name if n == 1 else f"{name}#{n}"
            if select is not None and key not in select:
                return None
            if not isinstance(out, torch.Tensor) or out.ndim < 2:
                return None
            y = modify(key, out) if modify else out
            features[key] = y
            if not y.is_inference():
                versions[key] = y._version
            return y if y is not out else None

        return hook

    try:
        for key, mod in taps(net).items():
            handles.append(mod.register_forward_hook(install(key)))
        yield features
        for key, version in versions.items():
            if features[key]._version != version:
                raise ValueError(
                    f"观测点 {key} 的输出在后续计算中被原地改写，请使用 inplace=False 或调整 TAPS。"
                )
    finally:
        for handle in handles:
            handle.remove()


def describe(net, x, classes):
    previous = net.training
    net.eval()
    try:
        with torch.no_grad(), observe(net) as values:
            logits = net(x)
        if not isinstance(logits, torch.Tensor) or logits.shape != (len(x), classes):
            raise ValueError(f"模型须返回 [批量, {classes}] 的 logits 张量。")
        if not torch.isfinite(logits).all():
            raise ValueError("模型产生非有限的分数。")
        info = []
        seen = {}
        for name, tensor in values.items():
            layer = module_for(net, name)
            op = weight_module(net, name)
            w = matrix(op)
            row = layer.row if isinstance(layer, Node) else {}
            info.append(
                {
                    "name": name,
                    "type": row.get("type", type(op).__name__),
                    "shape": list(tensor.shape[1:]),
                    "count": sum(p.numel() for p in op.parameters()),
                    "matrix": list(w.shape) if w is not None else [],
                    "activation": row.get("activation", ""),
                    "role": "shared" if id(op) in seen else "",
                    "shared_with": seen.get(id(op)),
                    "factor": row.get("rank", 0),
                    "source": row.get("source"),
                    "mask": row.get("mask", []),
                }
            )
            seen.setdefault(id(op), name)
        if not info:
            raise ValueError("没有捕获到可用的层输出，请在模型中指定 TAPS。")
        # A conditional module can be absent from the startup batch. Do not invent
        # an output shape or a call until an actual sample visits that module.
        catalog = {}
        if not isinstance(net, Graph):
            for key, mod in taps(net).items():
                w = matrix(mod)
                catalog[key] = {
                    "type": type(mod).__name__,
                    "count": sum(p.numel() for p in mod.parameters()),
                    "matrix": list(w.shape) if w is not None else [],
                }
        return {
            "layers": info,
            "catalog": catalog,
            "parameters": sum(p.numel() for p in net.parameters()),
            "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
            "nbytes": sum(p.numel() * p.element_size() for p in net.parameters()),
            "graph": isinstance(net, Graph),
        }
    finally:
        net.train(previous)


def graph_copy(net):
    try:
        return copy.deepcopy(net)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("模型无法复制。请勿在模块属性中缓存计算图或打开的文件。") from exc


def stable_svd(w):
    """Small weight spectra use the same double precision CPU driver for all devices."""
    return torch.linalg.svd(w.detach().to(device="cpu", dtype=torch.float64), full_matrices=False)


def replace_factors(net, name, k=None):
    """Factor or materialize a graph node, preserving its convolution and sharing metadata."""
    if not isinstance(net, Graph) or module_for(net, name).row["type"] not in ("dense", "conv"):
        raise ValueError("双因子分解需要图模型中的全连接层或普通卷积层。")
    op = weight_module(net, name)
    w = op.weight.detach()
    conv = op.down if isinstance(op, Factors) else op
    spatial = isinstance(conv, nn.Conv2d)
    options = {}
    if spatial:
        if conv.groups != 1 or conv.kernel_size[0] != conv.kernel_size[1] or conv.dilation != (1, 1):
            raise ValueError("该卷积配置不支持双因子分解。")
        options = {"kernel": conv.kernel_size[0], "padding": conv.padding, "stride": conv.stride}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        if k is None:
            if spatial:
                updated = nn.Conv2d(
                    w.shape[1],
                    w.shape[0],
                    conv.kernel_size,
                    stride=conv.stride,
                    padding=conv.padding,
                    bias=op.bias is not None,
                ).to(w)
            else:
                updated = nn.Linear(w.shape[1], w.shape[0], bias=op.bias is not None).to(w)
            updated.weight.copy_(w)
        else:
            updated = Factors(w.shape[1], w.shape[0], k, bias=op.bias is not None, **options).to(w)
            u, s, v = stable_svd(w.flatten(1))
            root = s[:k].sqrt()
            updated.up.weight.flatten(1).copy_(u[:, :k] * root)
            updated.down.weight.flatten(1).copy_(root[:, None] * v[:k])
        if op.bias is not None:
            updated.bias.copy_(op.bias)
        for node in net.layers.values():
            if node.op is op:
                node.op = updated.train(net.training)
                if k is None:
                    node.row.pop("rank", None)
                else:
                    node.row["rank"] = k


def remove_neurons(net, name, indices):
    """Rewrite connected rows and columns only along a provably simple path."""
    if isinstance(net, Graph) and isinstance(weight_module(net, name), nn.Conv2d):
        return _remove_conv_channels(net, name, indices)
    if isinstance(weight_module(net, name), Factors):
        raise ValueError("当前层已分解。可在新分支展开为稠密权重，或直接屏蔽。")  # noqa: TRY004 - unsupported edit on a valid network
    row = dense_layer_spec(net, name)
    pos = int(name[1:])
    graph = net.spec["layers"]
    if pos == len(graph) or any(r["type"] in ("add", "concat") or r.get("share") for r in graph):
        raise ValueError("结构删除需要无分支的隐藏层。可改用激活屏蔽。")
    nxt = pos
    while nxt < len(graph) and graph[nxt]["type"] in ("dropout", "activation", "identity"):
        if graph[nxt].get("activation", "identity") == "sigmoid":
            raise ValueError("中间的 Sigmoid 不保持零值，无法保证删除与屏蔽等价。")
        nxt += 1
    if nxt >= len(graph) or graph[nxt]["type"] != "dense":
        raise ValueError("下一个参数层须为全连接层。可改用屏蔽。")
    a, b = module_for(net, name), module_for(net, f"L{nxt + 1}")
    if not isinstance(a.op, nn.Linear) or not isinstance(b.op, nn.Linear):
        raise ValueError("请先将相邻低秩层展开为稠密权重。")  # noqa: TRY004 - user operation validation
    n = a.op.out_features
    keep = [i for i in range(n) if i not in indices]
    if not keep or min(indices) < 0 or max(indices) >= n:
        raise ValueError("编号越界，或删除后层为空。")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        left = nn.Linear(a.op.in_features, len(keep), bias=a.op.bias is not None).to(a.op.weight)
        right = nn.Linear(len(keep), b.op.out_features, bias=b.op.bias is not None).to(b.op.weight)
        left.weight.copy_(a.op.weight[keep])
        if left.bias is not None:
            left.bias.copy_(a.op.bias[keep])
        right.weight.copy_(b.op.weight[:, keep])
        if right.bias is not None:
            right.bias.copy_(b.op.bias)
        a.op, b.op = left.train(net.training), right.train(net.training)
    row.update(units=len(keep), mask=[j for j, i in enumerate(keep) if i in row.get("mask", [])])
    net.sizes[name] = (len(keep),)
    for mid in range(pos, nxt):
        net.sizes[f"L{mid + 1}"] = (len(keep),)
        node = graph[mid]
        if "mask" in node:
            node["mask"] = [j for j, i in enumerate(keep) if i in node["mask"]]


def _remove_conv_channels(net, name, indices):
    """Channel surgery for sequential Conv → zero-preserving ops → Conv or flatten → Linear."""
    graph = net.spec["layers"]
    if any(r["type"] in ("concat", "add") or r.get("share") for r in graph):
        raise ValueError("含有分支或共享层，无法保证通道删除后所有使用者的形状。请改用通道屏蔽。")
    node = module_for(net, name)
    op = node.op
    n = op.out_channels
    keep = [i for i in range(n) if i not in indices]
    if not keep or min(indices) < 0 or max(indices) >= n:
        raise ValueError("通道编号越界，或删除后没有剩余通道。")
    if op.groups != 1:
        raise ValueError("结构删除仅支持普通卷积。")
    nxt = int(name[1:])
    allowed = {"maxpool", "avgpool", "globalpool", "dropout", "identity", "activation", "flatten"}
    while nxt < len(graph) and graph[nxt]["type"] in allowed:
        if graph[nxt].get("activation", "identity") == "sigmoid":
            raise ValueError("中间层不能保持零值，请改用屏蔽。")
        nxt += 1
    if nxt >= len(graph):
        raise ValueError("该层没有可安全修改的后继权重。")
    next_node = module_for(net, f"L{nxt + 1}")
    right = next_node.op

    def conv_like(source, inputs, outputs):
        return nn.Conv2d(
            inputs,
            outputs,
            source.kernel_size,
            source.stride,
            source.padding,
            source.dilation,
            groups=1,
            bias=source.bias is not None,
            padding_mode=source.padding_mode,
        ).to(source.weight)

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        left = conv_like(op, op.in_channels, len(keep))
        left.weight.copy_(op.weight[keep])
        if op.bias is not None:
            left.bias.copy_(op.bias[keep])
        if isinstance(right, nn.Conv2d) and right.groups == 1 and right.in_channels == n:
            updated = conv_like(right, len(keep), right.out_channels)
            updated.weight.copy_(right.weight[:, keep])
        elif isinstance(right, nn.Linear) and right.in_features % n == 0:
            block = right.in_features // n
            updated = nn.Linear(block * len(keep), right.out_features, bias=right.bias is not None).to(
                right.weight
            )
            updated.weight.copy_(right.weight.reshape(right.out_features, n, block)[:, keep].flatten(1))
        else:
            raise ValueError("中间含有归一化、双因子或其他非直接连接。请使用通道屏蔽。")
        if right.bias is not None:
            updated.bias.copy_(right.bias)
        node.op = left.train(net.training)
        next_node.op = updated.train(net.training)
    node.row["units"] = len(keep)
    for index in range(int(name[1:]), nxt + 1):
        key = f"L{index}"
        original = net.sizes[key]
        block = original[0] // n if len(original) == 1 else 1
        net.sizes[key] = (len(keep) * block, *original[1:])
        row = graph[index - 1]
        if row.get("mask"):
            old = set(row["mask"])
            row["mask"] = [
                j * block + t for j, c in enumerate(keep) for t in range(block) if c * block + t in old
            ]
