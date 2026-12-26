"""Capture the actual operand and affine output at one invocation, before hooks and activation."""

from contextlib import contextmanager

from torch import nn

from .metrics import cpu
from .models import Factors, Node, module_for, weight_module


@contextmanager
def capture_affine(net, layer):
    """Observe one selected call. A graph node can share its op with earlier nodes."""
    parent = module_for(net, layer)
    weight = weight_module(net, layer)
    op = weight.down if isinstance(weight, Factors) else weight
    if type(op) not in (nn.Linear, nn.Conv2d):
        yield {"reason": "仅支持全连接、普通二维卷积及其双因子形式。"}
        return
    call = int(layer.rsplit("#", 1)[1]) if "#" in layer else 1
    slot = {"reason": "此样本没有执行所选调用。"}
    kind = "conv" if isinstance(op, nn.Conv2d) else "dense"
    spec = {"kind": kind, "factored": isinstance(weight, Factors), "source": None, "activation": "identity"}
    if kind == "conv":
        if op.padding_mode != "zeros" or isinstance(op.padding, str):
            yield {"reason": "当前只分解使用显式零填充的 Conv2d。"}
            return
        spec.update(
            kernel=list(op.kernel_size),
            stride=list(op.stride),
            padding=list(op.padding),
            dilation=list(op.dilation),
            groups=op.groups,
        )
    idx = 0

    def incoming(_module, args):
        nonlocal idx
        idx += 1
        if idx != call:
            return
        if not args or args[0].ndim != (4 if kind == "conv" else 2):
            slot["reason"] = "单元分解需要 N×D 或 N×C×H×W 的输入。"
            return
        slot["x"] = cpu(args[0][0])

    def output(tensor):
        if idx == call and "x" in slot:
            slot.update(spec)
            slot["z"] = cpu(tensor[0])
            slot.pop("reason", None)

    handles = []
    try:
        handles.append(parent.register_forward_pre_hook(incoming))
        if isinstance(parent, Node):
            i = int(layer[1:])
            spec["source"] = "input" if i == 1 else f"L{i - 1}"
            spec["activation"] = parent.row.get("activation", "identity")
            handles.append(parent.act.register_forward_pre_hook(lambda m, args: output(args[0])))
        else:
            handles.append(parent.register_forward_hook(lambda m, args, y: output(y)))
        yield slot
    finally:
        for h in handles:
            h.remove()
