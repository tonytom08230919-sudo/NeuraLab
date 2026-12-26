"""Linked tensor comparison, sample tracing and measured neuron-pair effects."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHeaderView,
    QLineEdit,
    QTabWidget,
    QWidget,
)

from .dialogs import RawDialog, message
from .pathways import PathwayTab
from .plots import Curve, Heatmap
from .theme import (
    BLUE,
    ORANGE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    card,
    combo,
    hint,
    label,
    num,
    number_list,
    pct,
    populate,
    row,
    separator,
    spin,
    table,
)


def display_shape(x):
    if x is None:
        return None
    if x.ndim == 1:
        step = min(32, int(math.sqrt(len(x))))
        while step > 1 and len(x) % step:
            step -= 1
        return x.reshape(-1, max(1, step)) if step > 1 else x[None, :]
    if x.ndim > 2:
        return x.reshape(len(x), -1)
    return x


class TensorTab(QWidget):
    edit = Signal(int, int, float)
    unit = Signal(int)

    def __init__(self):
        super().__init__()
        self.data = None
        l = box(True, (0, 10, 0, 0), 9, self)
        self.var = combo(
            [
                ("w", "权重矩阵 W"),
                ("act", "神经元激活 h"),
                ("g", "激活梯度 ∂m/∂h"),
                ("gw", "权重梯度 ∂m/∂W"),
                ("bias", "偏置 b"),
            ]
        )
        self.mode = combo([("edit", "干预后"), ("delta", "干预后 − 基准"), ("perturbed", "仅扰动输入")])
        self.channel = spin(-1, 4096, -1)
        self.channel.setSpecialValueText("全部通道")
        self.channel.setToolTip("特征图通道，−1 展开全部通道")
        self.channel.setMaximumWidth(125)
        self.raw = btn("数值", "grid")
        self.selected = label("—", TEAL, 14, True, True)
        l.addLayout(row(self.selected, self.var, self.mode, self.channel, None, self.raw))
        self.maps = []
        self.labels = []
        pair = row(gap=9)
        for name in ["基准", "干预后"]:
            frame, col = card(10, 7, name="inner")
            desc = label(name, SUB, 12, True)
            col.addWidget(desc)
            hm = Heatmap()
            hm.setMinimumHeight(130)
            col.addWidget(hm, 1)
            pair.addWidget(frame, 1)
            self.maps.append(hm)
            self.labels.append(desc)
            hm.selected.connect(self.picked)
        l.addLayout(pair, 4)
        self.info = label("点选权重打开编辑器，点选激活定位单元。", SUB, 12, wrap=True)
        l.addWidget(self.info)
        self.dist = Curve()
        self.dist.setMinimumHeight(135)
        l.addWidget(self.dist, 2)
        self.var.currentIndexChanged.connect(self.draw)
        self.mode.currentIndexChanged.connect(self.draw)
        self.channel.valueChanged.connect(self.draw)
        self.raw.clicked.connect(self._raw)

    def _raw(self):
        if self.data:
            param = self.var.currentData()
            key = {
                "w": "base.w",
                "act": f"trace.base.features.{self.data['layer']}.value",
                "g": f"trace.base.features.{self.data['layer']}.grad",
                "gw": "trace.base.grad.weight",
                "bias": "base.bias",
            }[param]
            RawDialog(self, self.data, prefer=key).exec()

    def _value(self, key, which):
        data = self.data
        trace = data["trace"][which]
        if key in ("w", "bias"):
            return data["base" if which == "perturbed" else which][key]
        if key == "gw":
            return trace["grad"].get("weight")
        part = trace["features"].get(data["layer"], {})
        return part.get("grad" if key == "g" else "value")

    def set_result(self, data):
        self.data = data
        self.selected.setText(data["layer"][:20])
        if data["base"]["w"] is None and self.var.currentData() == "w":
            self.var.setCurrentIndex(1)
        self.draw()

    def draw(self):
        if not self.data:
            return
        key, mode = self.var.currentData(), self.mode.currentData()
        a = self._value(key, "base")
        b = self._value(key, "perturbed" if mode == "perturbed" else "edit")
        acts = key in ("act", "g") and a is not None and a.ndim == 3
        self.channel.setVisible(acts)
        self.arrays = [a, b]
        if acts:
            with QSignalBlocker(self.channel):
                self.channel.setMaximum(a.shape[0] - 1)
            if self.channel.value() >= 0:
                c = self.channel.value()
                a = a[c]
                b = b[c] if b is not None and len(b) > c else None
        if mode == "delta":
            b = b - a if a is not None and b is not None and a.shape == b.shape else None
        extent = max([float(np.max(abs(v))) for v in (a, b) if v is not None and v.size] or [1.0])
        hist = []
        edges = np.linspace(-max(extent, 1.0e-8), max(extent, 1.0e-8), 55)
        for i, (v, hm, ink) in enumerate(zip((a, b), self.maps, (BLUE, TEAL))):
            name = "基准" if i == 0 else self.mode.currentText()
            hm.placeholder = "无此张量或形状已改变"
            hm.set(display_shape(v), "signed", name, extent)
            if v is not None:
                self.labels[i].setText(
                    f"{name}   ·   {' × '.join(map(str, v.shape))}    ‖·‖₂  {num(np.linalg.norm(v))}"
                )
                hist.append((name, (edges[:-1] + edges[1:]) / 2, np.histogram(v, bins=edges)[0], ink))
            else:
                self.labels[i].setText(f"{name}   ·   未计算")
        self.dist.set(hist, "张量数值", "频数 · 54 个区间")
        self.info.setText(
            f"蓝色为负  ·  橙色为正   |   同一色阶 ±{num(extent)}     "
            + ("点击矩阵元素可编辑权重" if key == "w" else "点击单元可选择干预编号")
        )

    def picked(self, i, j):
        key = self.var.currentData()
        a, b = self.arrays
        if key == "w" and b is not None and i < b.shape[0] and j < b.shape[1]:
            self.edit.emit(i, j, float(b[i, j]))
        elif key in ("act", "g") and a is not None:
            unit = i * display_shape(a).shape[1] + j if a.ndim == 1 else i
            if a.ndim == 3 and self.channel.value() >= 0:
                unit = self.channel.value()
            self.unit.emit(unit)


class TraceTab(QWidget):
    selected = Signal(str)

    def __init__(self):
        super().__init__()
        l = box(True, (0, 10, 0, 0), 9, self)
        self.sample = label("—", TEAL, 14, True)
        self.raw = btn("原始张量", "grid")
        l.addLayout(row(self.sample, None, self.raw))
        self.score = table(["状态", "预测", "最高概率", "目标分数", "参照分数", "分数差 m"])
        self.score.setFixedHeight(130)
        self.score.horizontalHeader().setStretchLastSection(False)
        self.score.horizontalHeader().setMinimumSectionSize(38)
        self.score.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        l.addWidget(self.score)
        self.explain = label("", SUB, 12, wrap=True)
        l.addWidget(self.explain)
        l.addWidget(separator())
        l.addWidget(label("逐层传播   ·   激活变化与梯度范数", TEXT, 13, True))
        self.path = table(["调用", "‖原激活‖", "输入影响", "干预影响", "总变化", "‖原梯度‖", "‖新梯度‖"])
        self.path.setMinimumHeight(105)
        self.path.cellClicked.connect(self.choose)
        l.addWidget(self.path, 1)
        self.curve = Curve()
        self.curve.setMinimumHeight(120)
        self.curve.discrete = True
        l.addWidget(self.curve, 1)
        self.t = None
        self.raw.clicked.connect(
            lambda: RawDialog(self, self.t, "逐层传播原始数据").exec() if self.t else None
        )

    def choose(self, i, j):
        key = self.path.item(i, 0).text()
        if key != "input":
            self.selected.emit(key)

    def set_trace(self, t):
        self.t = t
        m, r = t["target"], t["ref"]
        self.sample.setText(f"样本 #{t['id'][:14]}    ·    真值 {t['label']}    ·    m = z[{m}] − z[{r}]")
        values = []
        for name, state in zip(("原始输入", "仅扰动", "扰动 + 干预"), ("base", "perturbed", "edit")):
            a = t[state]
            values.append(
                (
                    name,
                    a["pred"],
                    pct(a["prob"].max()),
                    num(a["logits"][m]),
                    num(a["logits"][r]),
                    num(a["margin"]),
                )
            )
        populate(self.score, values, {5: TEAL})
        self.explain.setText(
            f"输入 L₂ 距离 {num(t['input_delta'])}    ·    干预引起 Δm = {num(t['change'])}    ·    "
            f"相对恢复 {pct(t['recovery'])}   （基准差过小时留空）"
        )
        paths = []
        for j in t["comparisons"]:
            k = j["layer"]
            a = t["base"]["features"].get(k, {})
            b = t["edit"]["features"].get(k, {})
            paths.append(
                (
                    k,
                    num(a.get("norm")),
                    num(j["perturbation"]),
                    num(j["intervention"]),
                    num(j["total"]),
                    num(a.get("gnorm")),
                    num(b.get("gnorm")),
                )
            )
        populate(self.path, paths, {0: TEAL, 3: ORANGE})
        self.curve.set(
            [
                (n, range(len(paths)), [v[k] for v in t["comparisons"]], c)
                for n, k, c in [
                    ("输入影响", "perturbation", BLUE),
                    ("干预影响", "intervention", ORANGE),
                    ("总变化", "total", TEAL),
                ]
            ],
            "观测顺序 · 各次前向首次出现的位置，0 为输入",
            "激活变化 L₂",
        )


class AblationTab(QWidget):
    start = Signal(object)
    mask_requested = Signal(object)

    def __init__(self):
        super().__init__()
        self.width_n = 0
        self.result = None
        self.trace = None
        self.units = QLineEdit()
        self.units.setPlaceholderText("0-7, 12   ·   留空全层")
        self.units.setToolTip("输入需要研究的神经元编号，从 0 开始。")
        self.pairs = QCheckBox("两两扫描")
        self.pairs.setChecked(True)
        self.mode = combo([("absolute", "平均 |I|"), ("signed", "平均 I")])
        self.mode.setFixedWidth(120)
        self.range_box = combo([("group", "样本子集"), ("one", "当前样本")])
        self.range_box.setMaximumWidth(114)
        self.n = spin(1, 50000, 128, 16)
        self.directions = spin(1, 64, 2)
        self.run = btn("开始扫描", "play", "primary")
        self.raw = btn("", "grid", "ghost", "查看逐样本结果")
        self.count = label("—", QUIET, 12, wrap=True)
        self.scope = label("—", TEAL, 13, True)
        l = box(True, (0, 10, 0, 0), 8, self)
        l.addLayout(row(self.scope, self.units, self.pairs, self.run))
        l.addLayout(
            row(
                self.range_box,
                label("上限", QUIET, 12),
                self.n,
                label("方向数", QUIET, 12),
                self.directions,
                None,
                self.mode,
                self.raw,
            )
        )
        l.addWidget(self.count)
        self.heat = Heatmap()
        self.heat.square = True
        self.heat.placeholder = "选择范围，运行单元消融与交互分析"
        self.heat.selected.connect(self.pick)
        self.expand = QCheckBox("显示全层")
        self.expand.toggled.connect(self.redraw)
        self.samples = btn("所选组合的逐样本数据", "grid")
        self.samples.clicked.connect(self.pair_samples)
        self.samples.setEnabled(False)
        self.heat.setMinimumHeight(195)
        self.caption = label("单元交互", TEXT, 13, True)
        self.info = label("对角线是单删影响，其他位置是联合影响减去两次单删影响。", SUB, 12, wrap=True)
        self.table = table(["屏蔽", "平均 m", "损失", "准确率", "翻转率"])
        self.table.setMaximumHeight(176)
        self.table.setMinimumHeight(130)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setMinimumSectionSize(36)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.apply = btn("仅屏蔽选中组合", "nodes", "soft", "清除临时干预，从扫描的基准与首个样本开始追踪")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(lambda: self.mask_requested.emit(self.selection))
        details, d = card(11, 9, name="inner")
        d.addWidget(self.caption)
        d.addWidget(self.info)
        d.addWidget(self.table)
        d.addWidget(self.samples)
        d.addWidget(self.apply)
        d.addWidget(self.expand)
        d.addStretch()
        d.addWidget(hint("仅以原始快照为基准。交互仅适用于当前样本与分数差。未测配对不进入均值。"))
        details.setMinimumWidth(265)
        result = row(self.heat, details)
        result.setStretch(0, 6)
        result.setStretch(1, 5)
        l.addLayout(result, 1)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.units.textChanged.connect(self._scope)
        self.pairs.toggled.connect(self._scope)
        self.range_box.currentIndexChanged.connect(lambda i: self.n.setEnabled(i == 0))
        self.run.clicked.connect(self.request)
        self.raw.clicked.connect(
            lambda: RawDialog(self, self.result, "神经元扫描", "signed").exec() if self.result else None
        )

    def set_source(self, layer, trace, result):
        probe = result["metrics"]["params"]
        origin = (
            result["run"],
            result["step"],
            layer["name"],
            trace["target"],
            trace["ref"],
            probe["split"],
            probe["seed"],
            probe["epsilon"],
            probe["space"],
        )
        if self.result and self.result["request"].get("row") not in (None, trace["row"]):
            self.origin = None
        self.trace = trace
        self.probe = result["metrics"]["params"]
        if origin == getattr(self, "origin", None):
            return
        self.origin = origin
        self.width_n = layer["shape"][0]
        self.scope.setText(f"{layer['name']}   /   {self.width_n}")
        self.units.setText("" if self.width_n <= 128 else "0-31")
        self._scope()
        self.result = None
        self.apply.setEnabled(False)
        self.samples.setEnabled(False)
        self.table.setRowCount(0)
        self.heat.set(None)
        self.caption.setText("单元交互")
        self.info.setText("对角线为单删影响，非对角为联合影响减去两次单删影响。")

    def _scope(self, *_):
        try:
            units = number_list(self.units.text())
            n = len(units) if units else self.width_n
            k = math.comb(n, 2) if self.pairs.isChecked() else 0
            self.count.setText(
                f"计划  {n} 次单删   ·   {k:,} / {math.comb(self.width_n, 2):,} 对   ·   使用基准快照"
            )
        except ValueError:
            self.count.setText("请输入有效单元编号。")

    def request(self):
        if self.trace is None:
            return
        try:
            units = number_list(self.units.text())
            if not units and self.width_n > 128 and self.pairs.isChecked():
                raise ValueError("当前层较宽，请输入要扫描的范围，例如 0-31。")
            cfg = {
                "layer": self.origin[2],
                "units": units,
                "pairs": self.pairs.isChecked(),
                "target": self.trace["target"],
                "ref": self.trace["ref"],
                "probe": {
                    **self.probe,
                    "directions": self.directions.value(),
                    "max_samples": self.n.value(),
                },
            }
            if self.range_box.currentIndex() == 1:
                cfg["row"] = self.trace["row"]
            self.start.emit(cfg)
        except ValueError as e:
            message(self, "检查范围", str(e), error=True)

    def set_result(self, r):
        self.result = r
        self.n.setValue(r["probe"]["max_samples"] or len(r["rows"]))
        self.directions.setValue(r["probe"]["directions"])
        self.pairs.setChecked(bool(r["request"].get("pairs", True)))
        self.range_box.setCurrentIndex(int(r["request"].get("row") is not None))
        self.units.setText(",".join(map(str, r["units"])) if len(r["units"]) != r["width"] else "")
        coverage = r.get("coverage", {"units": len(r["units"]), "pairs": r["pairs"]})
        self.count.setText(
            f"本次 {r['pairs']:,} / {r['pairs']:,} 对   ·   同条件已测 {coverage['units']}/{r['width']} 单元、"
            f"{coverage['pairs']:,}/{r['total_pairs']:,} 对   ·   n = {len(r['rows'])}   ·   m = z[{r['target']}] − z[{r['ref']}]"
        )
        self.expand.setVisible(r["width"] > len(r["units"]) and r["width"] <= 256)
        self.expand.setChecked(False)
        self.redraw()
        a = np.abs(r["absolute"].copy())
        if r["pairs"]:
            np.fill_diagonal(a, np.nan)
        self.pick(*np.unravel_index(np.nanargmax(a), a.shape))

    def redraw(self):
        if self.result:
            k = self.mode.currentData()
            values = self.result[k]
            names = self.result["units"]
            if self.expand.isChecked() and self.result["width"] <= 256:
                width = self.result["width"]
                full = np.full((width, width), np.nan)
                full[np.ix_(names, names)] = values
                values = full
                names = list(range(width))
            self.heat.set(values, "positive" if k == "absolute" else "signed", "单删 / 交互", names=names)

    def pair_samples(self):
        r = self.result
        if r is None or not self.samples.isEnabled():
            return
        fields = {"行号": r["rows"], "样本 ID": r["ids"], "标签": r["labels"], "评估": r["probe"]}
        for name, idx in self.cases:
            fields["屏蔽 " + name] = {k: r[k][idx] for k in ("margin", "pred", "loss", "flip")}
        if len(self.cases) == 4:
            orig, a, b, both = [r["margin"][ix] for _, ix in self.cases]
            fields["逐样本交互"] = a + b - both - orig
        RawDialog(self, fields, "所选组合逐样本对照", "逐样本交互").exec()

    def pick(self, i, j):
        r = self.result
        if not r:
            return
        pos = (i, j)
        if self.expand.isChecked() and r["width"] <= 256:
            if i not in r["units"] or j not in r["units"]:
                self.info.setText("当前记录中未测量该组合。")
                self.apply.setEnabled(False)
                self.samples.setEnabled(False)
                self.table.setRowCount(0)
                return
            i, j = r["units"].index(i), r["units"].index(j)
        idx = r["lookup"][i, j]
        if idx < 0:
            self.info.setText("该组合未测量。")
            self.apply.setEnabled(False)
            self.samples.setEnabled(False)
            self.table.setRowCount(0)
            return
        a, b = r["units"][i], r["units"][j]
        self.heat.focus = pos
        self.heat.update()
        self.selection = sorted({a, b})
        self.caption.setText(f"{r['layer']}   ·   " + (" × ".join(str(v) for v in self.selection)))
        self.info.setText(
            f"平均{'交互' if i != j else '单删影响'}  {num(r['signed'][i, j], 5)}    ·    "
            f"平均绝对值  {num(r['absolute'][i, j], 5)}"
        )
        if i != j and r["absolute"][i, j] <= 32 * np.finfo(r["margin"].dtype).eps * max(
            1.0, float(np.max(np.abs(r["margin"][0])))
        ):
            self.info.setText(self.info.text() + "\n量级很小，可能包含浮点舍入误差。")
        cases = [("无", 0), (str(a), i + 1)]
        if i != j:
            cases.extend([(str(b), j + 1), (f"{a}+{b}", idx)])
        populate(
            self.table,
            [
                (
                    case,
                    num(r["margin"][u].mean()),
                    num(r["loss"][u].mean()),
                    pct(np.mean(r["pred"][u] == r["labels"]), 1),
                    pct(r["flip"][u].mean(), 1),
                )
                for case, u in cases
            ],
            {1: TEAL},
        )
        self.apply.setEnabled(True)
        self.cases = cases
        self.samples.setEnabled(True)


class Anatomy(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        l = box(True, 13, 6, self)
        self.tabs = QTabWidget()
        self.tensors = TensorTab()
        self.trace = TraceTab()
        self.scan = AblationTab()
        self.links = PathwayTab()
        self.tabs.addTab(self.tensors, "张量对照")
        self.tabs.addTab(self.trace, "梯度与扰动传播")
        self.tabs.addTab(self.scan, "神经元交互")
        self.tabs.addTab(self.links, "单元通路")
        l.addWidget(self.tabs)

    def set_result(self, result, layer):
        self.tensors.set_result(result)
        self.trace.set_trace(result["trace"])
        self.scan.set_source(layer, result["trace"], result)
        self.links.set_result(result)
