"""Linked model topology, decision view, sample probe and training transport."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QSizePolicy, QSlider, QStackedWidget, QWidget

from neuralab.config import DATASETS, SPLITS

from .fields import Boundary
from .plots import AC, AL, AR, LEFT, NONE, Canvas, Curve, Heatmap, color, line, pen, rounded, text
from .theme import (
    BLUE,
    ORANGE,
    PURPLE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    card,
    combo,
    label,
    num,
    pct,
    row,
    scroller,
    separator,
    spin,
    title,
)

TYPE_NAMES = {
    "dense": "全连接",
    "conv": "卷积",
    "dropout": "Dropout",
    "flatten": "展平",
    "add": "残差相加",
    "maxpool": "最大池化",
    "avgpool": "平均池化",
    "concat": "特征拼接",
    "batchnorm": "批归一化",
    "globalpool": "全局池化",
    "activation": "激活",
    "identity": "直连",
}


# label, measured forward, comparison forward, tensor
TRACE_MODES = {
    "activation": ("最终激活 h", "edit", None, "value"),
    "delta": ("总变化 Δh", "edit", "base", "value"),
    "gradient": ("最终梯度 ∂m/∂h", "edit", None, "grad"),
    "base": ("原始激活", "base", None, "value"),
    "perturbed": ("仅扰动激活", "perturbed", None, "value"),
    "input_effect": ("输入引起的 Δh", "perturbed", "base", "value"),
    "edit_effect": ("干预引起的 Δh", "edit", "perturbed", "value"),
    "base_grad": ("原始梯度 ∂m/∂h", "base", None, "grad"),
    "perturbed_grad": ("仅扰动梯度 ∂m/∂h", "perturbed", None, "grad"),
}


def shape(values):
    return " × ".join(str(x) for x in values)


class Topology(Canvas):
    chosen = Signal(str)

    def __init__(self):
        super().__init__()
        self.layers = []
        self.summary = {}
        self.measured = False
        self.selected = ""
        self.hit = []
        self.export_title = "模型结构"
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_state(self, info, key):
        self.measured = False
        self.hit = []
        self.setToolTip("")
        self.summary = {}
        self.selected = key
        rows = info["model"]["layers"]
        self.layers = [
            {
                "name": "input",
                "type": "input",
                "title": "输入层",
                "shape": info["data"]["shape"],
                "activation": "",
                "matrix": [],
            }
        ]
        for i, entry in enumerate(rows):
            if entry["type"] == "flatten" and i == 0 and len(info["data"]["shape"]) == 1:
                continue
            name = TYPE_NAMES.get(entry["type"], entry["type"])
            if entry["type"] == "dense" and i == len(rows) - 1:
                name = "输出层"
            elif entry["type"] == "dense":
                name = "隐藏层 " + str(1 + sum(r["type"] == "dense" for r in rows[:i]))
            self.layers.append({**entry, "title": name})
        self.setMinimumHeight(len(self.layers) * 76 + 3)
        self.update()

    def set_trace(self, trace, mode):
        self.measured = True
        self.summary = {}
        self.setToolTip("")
        self.measure, end, start, field = TRACE_MODES[mode]
        self.example = trace["id"]
        self.margin = f"z[{trace['target']}] − z[{trace['ref']}]"
        for item in self.layers:
            key = item["name"]
            data = trace[end]["features"].get(key, {}).get(field)
            if start:
                a = trace[start]["features"].get(key, {}).get(field)
                if a is None or data is None or a.shape != data.shape:
                    continue
                data = data - a
            if data is None or not data.size or not data.ndim or not np.all(np.isfinite(data)):
                continue
            n = len(data)
            offsets = np.array_split(np.arange(n), min(9, n))
            values = np.array([np.mean(data[g[0] : g[-1] + 1], dtype=np.float64) for g in offsets])
            self.summary[key] = (values, [(int(g[0]), int(g[-1])) for g in offsets], data.shape)
        self.update()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        i = self._hit(event.position())
        if i < 0:
            self.setToolTip("")
            return
        item = self.layers[i]
        name = item["name"]
        lines = [name + "   ·   " + item["title"] + "   ·   输出 " + shape(item["shape"])]
        if item.get("source") is not None:
            lines.append("另一路输入  " + (f"L{item['source']}" if item["source"] else "原始输入"))
        if item.get("shared_with"):
            lines.append("共享权重  " + item["shared_with"])
        if self.measured:
            lines.append(f"样本 {self.example}    ·    m = {self.margin}")
            lines.append(self.measure)
            detail = self.summary.get(name)
            if detail:
                values, ranges, dimensions = detail
                lines.append("实测张量 " + shape(dimensions) + "   ·   单元 / 通道分组均值")
                for (start, end), v in zip(ranges, values):
                    bucket = f"{start}–{end}" if end != start else str(start)
                    lines.append(f"{bucket}     {v:+.6g}")
            else:
                lines.append("未执行、未计算或形状不兼容")
        self.setToolTip("\n".join(lines))

    def _hit(self, pos):
        return next((i for i, rec in enumerate(self.hit) if rec.contains(pos)), -1)

    def clear_layers(self):
        self.layers = []
        self.hit = []
        self.measured = False
        self.summary = {}
        self.setMinimumHeight(70)
        self.setToolTip("")
        self.update()

    def mousePressEvent(self, event):
        i = self._hit(event.position())
        if i > 0 and event.button() == LEFT:
            self.selected = self.layers[i]["name"]
            self.update()
            self.chosen.emit(self.selected)

    def draw(self, p, r):
        if not self.layers:
            return super().draw(p, r)
        self.hit = []
        for i, layer in enumerate(self.layers):
            top = 2 + i * 76
            rec = QRectF(2, top, r.width() - 4, 59)
            self.hit.append(rec)
            active = layer["name"] == self.selected
            hover = self.mouse and rec.contains(self.mouse)
            ink = TEAL if active else SUB
            if i:
                p.setPen(pen("#42546d", 1.25))
                line(p, 26, top - 17, 26, top)
                line(p, 22.5, top - 7, 26, top - 3)
                line(p, 29.5, top - 7, 26, top - 3)
            rounded(
                p,
                rec,
                "#153734" if active else "#1b293a" if hover else "#151f2c",
                "#459f8c" if active else "#2b3b51",
                7,
            )
            if self.measured:
                record = self.summary.get(layer["name"])
                if record is None:
                    text(p, QRectF(8, top + 18, 31, 22), "—", QUIET, 13)
                else:
                    values = record[0]
                    peak = max(1e-30, float(np.max(abs(values))))
                    for j, v in enumerate(values):
                        x = (
                            15 + (j % 3) * 8 + (3 - len(values)) * 4
                            if len(values) < 3
                            else 15 + (j % 3) * 8
                        )
                        y = top + 18 + (j // 3) * 8 + (3 - ((len(values) + 2) // 3)) * 4
                        p.setPen(NONE)
                        strength = abs(float(v)) / peak
                        p.setBrush(
                            color(ORANGE if v > 0 else BLUE, round(60 + 195 * strength))
                            if v
                            else color(QUIET, 70)
                        )
                        p.drawRoundedRect(QRectF(x, y, 6.1, 6.1), 1.5, 1.5)
            elif not i or i == len(self.layers) - 1:
                for j, cc in enumerate((BLUE, ORANGE)):
                    p.setPen(NONE)
                    p.setBrush(QColor(cc))
                    p.drawEllipse(QPointF(22 + j * 10, top + 27 + j * 5), 3.2, 3.2)
            else:
                for j in range(9):
                    p.setBrush(color(ink, 175))
                    p.setPen(NONE)
                    p.drawRoundedRect(QRectF(17 + (j % 3) * 7.2, top + 20 + (j // 3) * 7.2, 4, 4), 1.2, 1.2)
            text(
                p,
                QRectF(47, top + 7, rec.width() - 54, 23),
                layer["title"][:14],
                TEAL if active else TEXT,
                13,
                AL,
                False,
                True,
            )
            desc = shape(layer["matrix"] or layer["shape"])
            kind = layer.get("activation", "")
            if kind and kind != "identity":
                desc += f"  ·  {kind}"
            if layer.get("shared_with"):
                desc += f"  ↔ {layer['shared_with']}"
            elif layer.get("factor"):
                desc += f"  k={layer['factor']}"
            text(p, QRectF(47, top + 29, rec.width() - 48, 23), desc, ink, 12, AL, True)
            if i > 0:
                tag = layer["name"]
                if len(tag) > 9:
                    tag = tag[-9:]
                text(
                    p,
                    QRectF(rec.right() - 72, top + 6, 63, 24),
                    tag,
                    TEAL if active else QUIET,
                    11,
                    AR,
                    True,
                )
            if layer.get("source") is not None:
                src = next(
                    (j for j, other in enumerate(self.layers) if other["name"] == f"L{layer['source']}"), 0
                )
                x = rec.right() - 8
                p.setPen(pen(PURPLE, 1.4, 160, True))
                line(p, x, 2 + src * 76 + 47, x, top + 7)


class LayerRail(QFrame):
    changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setMinimumWidth(198)
        self.setMaximumWidth(370)
        self.up = box(True, (13, 14, 13, 13), 9, self)
        self.type = label("", TEAL, 12, True, True)
        self.heading = title("网络结构")
        self.up.addLayout(row(self.heading, None, self.type))
        self.count = label("—", QUIET, 12)
        self.up.addWidget(self.count)
        self.net = Topology()
        self.trace = None
        self.summary_mode = combo([(key, val[0]) for key, val in TRACE_MODES.items()])
        self.summary_mode.setToolTip(
            "悬停节点查看当前样本的组均值。按单元或通道顺序分成至多九组，每层按最大绝对组均值归一。\n"
            "原始为基准模型与原输入。仅扰动改变输入。最终在同一扰动输入上再应用干预。\n"
            "输入变化 = 仅扰动 − 原始，干预变化 = 最终 − 仅扰动，总变化 = 最终 − 原始。"
        )
        self.summary_mode.currentIndexChanged.connect(self.remap)
        self.up.addWidget(self.summary_mode)
        self.absent = label("", ORANGE, 11, wrap=True)
        self.absent.hide()
        self.up.addWidget(self.absent)
        self.up.addWidget(scroller(self.net), 1)
        self.up.addWidget(label("分组均值  ·  蓝负橙正  ·  逐层归一", QUIET, 11, wrap=True))
        self.net.chosen.connect(self.changed)
        self.up.addWidget(separator())
        self.dataset = label("—", TEXT, 14, True)
        self.data_btn = btn("", "data", "ghost", "查看样本与划分")
        self.up.addLayout(row(self.dataset, None, self.data_btn))
        self.split = combo([(k, v) for k, v in SPLITS.items()])
        self.split.setToolTip("切换观测数据划分。调参建议使用验证集。")
        self.split_count = label("", SUB, 12, False, True)
        self.up.addLayout(row(self.split, self.split_count))
        self.details = label("—", QUIET, 12, wrap=True)
        self.up.addWidget(self.details)
        self.configure = btn("数据与模型设置", "settings", "ghost")
        self.up.addWidget(self.configure)

    def set_state(self, state, layer):
        self.trace = None
        model = state["model"]
        self.model = model
        self.input_shape = state["data"]["shape"]
        self.absent.hide()
        self.heading.setText("网络结构" if model["graph"] else "调用顺序")
        self.type.setText(
            "CNN"
            if any(r["type"] == "conv" for r in model["layers"])
            else "MLP"
            if model["graph"]
            else "PyTorch"
        )
        self.count.setText(f"{model['parameters']:,} 参数   ·   {model['nbytes'] / 1024:,.1f} KiB")
        self.net.set_state(state, layer)
        d = state["data"]
        self.dataset.setText(DATASETS[d["kind"]])
        self.details.setText(f"{d['n']:,} 个样本  ·  {len(d['classes'])} 类\n输入   {shape(d['shape'])}")
        self.set_split_count(state)

    def set_trace(self, trace):
        self.trace = trace
        self.remap()

    def entry(self, name):
        original = next((r for r in self.model["layers"] if r["name"] == name), None)
        if self.model["graph"]:
            return original
        module = name.rsplit("#", 1)[0]
        item = self.model.get("catalog", {}).get(module)
        if item is None:
            return original
        dims = original["shape"] if original else [0]
        if self.trace:
            current = TRACE_MODES[self.summary_mode.currentData()][1]
            for stage in (current, "edit", "perturbed", "base"):
                feature = self.trace[stage]["features"].get(name)
                if feature is not None:
                    dims = list(feature["value"].shape)
                    break
        return {
            **item,
            "name": name,
            "shape": dims,
            "activation": "",
            "shared_with": module if name != module else None,
        }

    def remap(self, *_):
        if not self.trace:
            return
        mode = self.summary_mode.currentData()
        if not self.model["graph"]:
            stage = self.trace[TRACE_MODES[mode][1]]
            calls = stage.get("calls")
            self.heading.setText("调用顺序" if calls is not None else "观测位置")
            if calls is None:
                # Older observations retain the union of paths, in first appearance order.
                calls = [
                    p["layer"]
                    for p in self.trace["comparisons"]
                    if p["layer"] != "input" and p["layer"] in stage["features"]
                ]
            rows = [row for name in calls if (row := self.entry(name)) is not None]
            selected = self.net.selected
            self.absent.setText(f"当前路径未经过 {selected}，请核对所选调用。")
            self.absent.setVisible(selected not in calls)
            if [l["name"] for l in self.net.layers[1:]] != calls or any(
                self.net.layers[i + 1]["shape"] != v["shape"] for i, v in enumerate(rows)
            ):
                self.net.set_state(
                    {"model": {"layers": rows}, "data": {"shape": self.input_shape}}, selected
                )
        self.net.set_trace(self.trace, mode)

    def set_split_count(self, state):
        self.split_count.setText(f"n = {state['data']['splits'][self.split.currentData()]:,}")


class Metrics(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setFixedHeight(92)
        l = box(False, (0, 12, 0, 12), 0, self)
        self.fields = []
        for i, (desc, tip) in enumerate(
            [
                ("分类准确率", "所选数据划分上的正确比例。下方为相对原始快照的百分点差。"),
                ("交叉熵损失", "按样本平均的负对数似然，使用自然对数。"),
                ("扰动翻转率", "每个样本在随机等长方向上预测改变的比例，再对样本求均值。"),
                ("扰动后准确率", "各扰动方向上相对真实标签的平均准确率。"),
            ]
        ):
            if i:
                l.addWidget(separator(True))
            cell, cl = card((16, 0, 10, 0), 1, name="kpi")
            cell.setToolTip(tip)
            cl.addWidget(label(desc, SUB, 12))
            value = label("—", TEXT, 23, True, True)
            cl.addWidget(value)
            change = label("—", QUIET, 11)
            cl.addWidget(change)
            self.fields.append((value, change))
            l.addWidget(cell, 1)

    def set_result(self, m):
        for i, (key, (lbl, delta)) in enumerate(zip(["acc", "loss", "flip", "noisy_acc"], self.fields)):
            a, b = m["base"][key], m["edit"][key]
            lbl.setText(num(b, 5) if i == 1 else pct(b, 2))
            diff = b - a
            if abs(diff) < 1.0e-7:
                delta.setText("与基准一致")
                tint = QUIET
            else:
                d = f"{diff:+.4g}" if i == 1 else f"{100 * diff:+.2f} pp"
                delta.setText(f"Δ {d}  ·  {num(a, 4) if i == 1 else pct(a, 1)}")
                tint = TEAL if (diff > 0) == (key in ("acc", "noisy_acc")) else ORANGE
            delta.setStyleSheet(f"color:{tint};")


class DecisionCard(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        l = box(True, (16, 12, 16, 11), 6, self)
        self.title = title("决策边界")
        self.caption = label("", QUIET, 12)
        self.mode = combo([(0, "叠加对照"), (1, "仅基准"), (2, "标出变化区")])
        self.mode.setFixedWidth(119)
        self.channel = combo([])
        self.channel.setMaximumWidth(114)
        self.channel.setToolTip("切换显示和编辑的通道。RGB 合成模式点击像素时选择红色通道。")
        self.channel.hide()
        self.channel.currentIndexChanged.connect(lambda _: self.draw_inputs())
        self.last_trace = None
        self.channel_count = 0
        self.sensitivity = btn("敏感度", "chart", "ghost", "逐样本翻转率、概率变化与输入雅可比")
        self.fit = btn("", "fit", "ghost", "重置缩放")
        self.save = btn("", "export", "ghost", "保存矢量图")
        l.addLayout(
            row(
                self.title,
                6,
                self.caption,
                None,
                self.sensitivity,
                self.mode,
                self.channel,
                self.fit,
                self.save,
                gap=5,
            )
        )
        self.stack = QStackedWidget()
        self.plane = Boundary()
        self.stack.addWidget(self.plane)
        images = QWidget()
        il = box(False, 0, 10, images)
        self.views = []
        self.view_labels = []
        for t in ["原始输入", "扰动输入", "梯度 ∂m/∂x"]:
            c, cl = card(5, 2, name="inner")
            hm = Heatmap()
            hm.axis = False
            hm.square = True
            txt = label(t, SUB, 12)
            txt.setAlignment(AC)
            cl.addWidget(hm, 1)
            cl.addWidget(txt)
            il.addWidget(c)
            self.views.append(hm)
            self.view_labels.append(txt)
        self.stack.addWidget(images)
        l.addWidget(self.stack, 1)
        self.legend = label("", SUB, 12)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.guide = label("", QUIET, 11)
        self.guide.setMinimumWidth(0)
        self.guide.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.guide.setAlignment(AR)
        l.addLayout(row(self.legend, self.guide))
        l.addWidget(separator())
        self.sample = label("", TEXT, 12, True)
        self.pred = label("", SUB, 12)
        self.pred.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.pred.setMinimumWidth(130)
        self.group = combo(
            [
                ("all", "全部样本"),
                ("changed", "干预改判"),
                ("clean", "基准扰动翻转"),
                ("modified", "干预后扰动翻转"),
                ("wrong", "干预后误判"),
            ]
        )
        self.group.setFixedWidth(161)
        self.group.setToolTip("翻转组逐方向重放实际评估中的扰动，左右箭头切换事件")
        self.prev = btn("", "back", "ghost", "上一个样本")
        self.next = btn("", "arrow", "ghost", "下一个样本")
        self.trace = btn("追踪样本", "target", "soft")
        line1 = row(self.sample, 4, self.pred, self.group, self.prev, self.next, self.trace, gap=4)
        line1.setStretch(2, 1)
        l.addLayout(line1)
        self.mode.currentIndexChanged.connect(self.plane.change_mode)
        self.fit.clicked.connect(self.plane.reset)
        self.save.clicked.connect(
            lambda: self.plane.export() if self.stack.currentIndex() == 0 else self.views[1].export()
        )

    def set_result(self, res):
        m = res["metrics"]
        counts = [
            m["base"]["n"],
            m["changed"],
            m["clean"]["flips"].sum(),
            m["modified"]["flips"].sum(),
            (~m["modified"]["correct"]).sum(),
        ]
        for i, (name, count) in enumerate(
            zip(("全部样本", "干预改判", "基准扰动翻转", "干预后翻转", "干预后误判"), counts)
        ):
            self.group.setItemText(i, f"{name}  ·  {count:,}")
        d = res["section"]
        self.channel.hide()
        self.stack.setCurrentIndex(0 if d is not None else 1)
        self.mode.setVisible(d is not None)
        self.fit.setVisible(d is not None)
        self.title.setText(("决策边界" if d.get("exact") else "输入空间切片") if d else "样本与输入梯度")
        self.caption.setText(
            f"{SPLITS[m['params']['split']]}   ·   {m['base']['n']:,} / {res['total']:,}"
            + ("   ·   快速预览" if res["preview"] else "")
        )
        self.plane.set(res)
        if d:
            multi = m["clean"]["prob"].shape[1] > 2
            left = (
                f"分数差 {d['target']} − {d['ref']}  "
                if multi
                else f'<span style="color:{BLUE}">● 类别 0</span>　<span style="color:{ORANGE}">◆ 类别 1</span>　'
            )
            self.legend.setText(
                left
                + (
                    f'<span style="color:{SUB}">┄ 基准</span>　<span style="color:{TEAL}">━ 干预后</span>'
                    if res["operations"]
                    else f'<span style="color:{TEAL}">━ 决策边界</span>'
                )
            )
            self.guide.setText("点选或拖动样本  ·  滚轮缩放" if d["exact"] else "投影点与切片预测可能不同")
            self.plane.setToolTip(
                "颜色为真实类别，粉色环为误判，绿色环为预测改变。背景为固定类别的分数差。"
            )
        else:
            self.legend.setText("点击像素可编辑扰动量")
            self.guide.setText("梯度使用选定类别的分数差")
        self.set_trace(res["trace"])
        if res["request"].get("sample", {}).get("draw"):
            draw = res["request"]["sample"]["draw"]
            self.guide.setText(
                f"回看扰动方向 {draw['index'] + 1}    ·    实际 L₂ {num(res['trace']['input_delta'], 5)}"
            )

    def set_trace(self, t):
        self.plane.selected = t["row"]
        self.plane.update()
        sid = str(t["id"])
        self.sample.setText(f"#{sid[:16]}  ·  真值 {t['label']}")
        self.sample.setToolTip(sid)
        a, b = t["base"], t["edit"]
        summary = f"预测 {a['pred']} → {b['pred']}    {pct(a['prob'][a['pred']], 1)} → {pct(b['prob'][b['pred']], 1)}"
        self.pred.setText(summary)
        self.pred.setToolTip(summary)
        self.last_trace = t
        if self.stack.currentIndex() == 1:
            data = t["base"]["features"]["input"]["value"]
            channels = data.shape[0] if data.ndim == 3 else 0
            if self.channel_count != channels:
                with QSignalBlocker(self.channel):
                    self.channel.clear()
                    if channels == 3:
                        self.channel.addItem("RGB 合成", -1)
                    for i in range(channels):
                        self.channel.addItem(f"通道 {i}", i)
                self.channel_count = channels
            self.channel.setVisible(channels > 1)
            self.draw_inputs()

    def draw_inputs(self):
        if self.last_trace is None:
            return
        channel = self.channel.currentData() or 0
        self.view_labels[2].setText("梯度通道 L₂ 范数" if channel < 0 else "梯度 ∂m/∂x")
        values = [self.last_trace[k]["features"]["input"] for k in ("base", "perturbed", "edit")]
        inputs = [v["value"] for v in values[:2]]
        normalized = all(0 <= a.min() and a.max() <= 1 for a in inputs)
        limit = max(float(abs(a).max()) for a in inputs) or 1.0
        for i, (hm, a) in enumerate(zip(self.views, values)):
            v = a["grad" if i == 2 else "value"]
            mode = "signed"
            if v is not None and v.ndim == 3:
                if channel < 0:
                    if i == 2:
                        v = np.linalg.norm(v, axis=0)
                        mode = "positive"
                    elif normalized:
                        mode = "rgb"
                    else:
                        v = v.mean(0)
                else:
                    v = v[channel]
                    if i != 2 and normalized:
                        mode = "image"
            hm.set(v, mode, name=self.view_labels[i].text(), limit=limit if i != 2 else None)


class Timeline(QFrame):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setMinimumHeight(151)
        self.setMaximumHeight(210)
        l = box(True, (13, 7, 13, 8), 3, self)
        self.title = label("训练历史", TEXT, 14, True)
        self.step = label("0 / 0", TEAL, 14, True, True)
        self.status = label("", QUIET, 11)
        self.metric_box = combo(
            [("loss", "训练损失"), ("acc", "训练准确率"), ("v_loss", "验证损失"), ("v_acc", "验证准确率")]
        )
        self.metric_box.setFixedWidth(119)
        self.end = btn("", "end", "ghost", "回到最新训练步")
        self.snap = btn("", "snap", "ghost", "保存当前快照")
        self.goto = spin(0, 0, 0)
        self.goto.setFixedWidth(84)
        self.goto.setToolTip("输入目标训练步后按 Enter 重放")
        l.addLayout(
            row(
                self.title,
                self.step,
                self.status,
                None,
                self.metric_box,
                self.goto,
                self.end,
                self.snap,
                gap=6,
            )
        )
        self.plot = Curve(compact=True)
        self.plot.setMinimumHeight(55)
        self.plot.setCursor(Qt.CursorShape.PointingHandCursor)
        self.plot.selected.connect(lambda x: self.seek.emit(min(self.head, max(0, round(x)))))
        l.addWidget(self.plot, 1)
        self.play = btn("继续训练", "play", "primary")
        self.once = btn("", "step", tip="仅更新一步")
        self.amount = spin(1, 1000000, 100, 25)
        self.amount.setFixedWidth(92)
        self.branch = btn("从此步建分支", "branch")
        self.info = btn("重放依据", "info", "ghost")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(60)
        self.slider.setToolTip("拖动后松开，从最近快照重放")
        self.slider.valueChanged.connect(lambda x: self.step.setText(f"{x:,} / {self.head:,}"))
        self.slider.sliderReleased.connect(lambda: self.seek.emit(self.slider.value()))
        self.goto.editingFinished.connect(self._seek)
        self.end.clicked.connect(lambda: self.seek.emit(self.head))
        self.metric_box.currentIndexChanged.connect(self.redraw)
        self.history = []
        self.head = self.current = 0
        self.marks = []
        bottom = row(
            self.play,
            self.once,
            self.amount,
            label("步", QUIET, 12),
            self.slider,
            self.info,
            self.branch,
            gap=7,
        )
        bottom.setStretch(4, 1)
        l.addLayout(bottom)

    def _seek(self):
        if self.goto.value() != self.current:
            self.seek.emit(self.goto.value())

    def redraw(self):
        key = self.metric_box.currentData()
        metric = self.metric_box.currentText()
        self.plot.set(
            [(metric, [x["step"] for x in self.history], [x.get(key) for x in self.history], BLUE)],
            "训练步",
            metric,
            xr=(0, max(1, self.head)),
            cursor=self.current,
            marks=self.marks,
            percent="acc" in key,
        )

    def _controls(self):
        self.step.setText(f"{self.current:,} / {self.head:,}")
        with QSignalBlocker(self.slider), QSignalBlocker(self.goto):
            for item in (self.goto, self.slider):
                item.setRange(0, self.head)
                item.setValue(self.current)
        self.redraw()

    def set_state(self, s):
        self.head, self.current = s["head"], s["step"]
        self.history = s["history"].copy()
        self.marks = [x["step"] for x in s["snapshots"]]
        v = s["verify"]
        status = {
            "snapshot": "原始快照",
            "live": "当前状态",
            "replayed": f"重放 {v['steps']} 步 · 已校验",
            "failed": "重放校验失败",
        }
        self.status.setText(status[v["kind"]])
        self.status.setToolTip(str(v))
        self._controls()

    def live(self, records):
        self.history.extend(records)
        self.head = self.current = records[-1]["step"]
        self.status.setText("训练中")
        self._controls()
