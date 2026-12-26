"""The inspector collects edits; the controller re-evaluates the ordered list from its anchor."""

from __future__ import annotations

import math

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QLineEdit,
    QMessageBox,
    QSlider,
    QTabWidget,
    QWidget,
)

from .plots import Bars
from .theme import (
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    combo,
    hint,
    label,
    number_list,
    pct,
    row,
    scroller,
    separator,
    spin,
    title,
)

OPS = {
    "mask": "屏蔽单元 / 通道",
    "delete": "结构删除",
    "weight": "编辑权重",
    "bias": "编辑偏置",
    "noise": "权重高斯噪声",
    "quant": "权重量化模拟",
    "scale": "缩放权重",
    "set": "指定激活值",
    "gain": "缩放激活值",
    "patch": "回填干净激活",
}
OP_NAMES = {"rank": "SVD 截断", "project": "数据平面投影", "factor": "双因子分解", **OPS}


def operation_name(operation):
    op = operation["kind"]
    if op in ("weight", "bias"):
        entry = str(operation["row"])
        if op == "weight":
            entry += "," + str(operation["col"])
        return f"{operation['layer']}  ·  {OP_NAMES[op]} [{entry}] ← {operation['value']:.5g}"
    suffix = str(
        operation.get(
            "rank",
            operation.get(
                "indices", operation.get("value", operation.get("sigma", operation.get("bits", "")))
            ),
        )
    )
    if op in ("set", "gain"):
        suffix += (" × " if op == "gain" else " ← ") + str(operation["value"])
    if operation.get("position") is not None:
        suffix += " @" + str(operation["position"])
    if op == "noise":
        suffix += f" · 种子 {operation['seed']}"
    return f"{operation['layer']}  ·  {OP_NAMES.get(op, op)} {suffix}"


def form(parent=None):
    l = QFormLayout(parent)
    l.setContentsMargins(0, 0, 0, 0)
    l.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    l.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    l.setHorizontalSpacing(12)
    l.setVerticalSpacing(9)
    return l


def put_field(f, title_, widget):
    f.addRow(label(title_, SUB, 12), widget)


class Editor(QWidget):
    apply = Signal(object)

    def __init__(self):
        super().__init__()
        l = box(True, (0, 9, 3, 0), 10, self)
        self.kind = combo(list(OPS.items()))
        l.addWidget(self.kind)
        self.form = f = form()
        self.indices = QLineEdit("0")
        self.select = QLineEdit()
        self.select.setPlaceholderText("可选，行,列")
        self.ix = spin(0, 1000000, 0)
        self.iy = spin(0, 1000000, 0)
        self.value = spin(-100000, 100000, 0.0, 0.01, 7)
        self.sigma = spin(0, 1e4, 0.01, 0.005, 5)
        self.seed = spin(0, 2**31 - 1, 2026)
        self.bits = combo(
            [
                (2, "INT2  ·  对称"),
                (3, "INT3  ·  对称"),
                (4, "INT4  ·  对称"),
                (6, "INT6  ·  对称"),
                (8, "INT8  ·  对称"),
                (16, "INT16  ·  对称"),
                ("fp16", "FP16"),
                ("bf16", "BF16"),
            ],
            8,
        )
        for text, w in [
            ("单元编号", self.indices),
            ("空间位置", self.select),
            ("行", self.ix),
            ("列", self.iy),
            ("新数值", self.value),
            ("σ", self.sigma),
            ("随机种子", self.seed),
            ("精度", self.bits),
        ]:
            put_field(f, text, w)
        l.addLayout(f)
        self.help = hint("")
        l.addWidget(self.help)
        self.button = btn("添加干预", "plus", "soft")
        l.addWidget(self.button)
        l.addStretch()
        self.kind.currentIndexChanged.connect(self.sync)
        self.button.clicked.connect(self.submit)
        self.sync()

    def sync(self):
        op = self.kind.currentData()
        unit = op in ("mask", "delete", "set", "gain", "patch")
        visible = [
            unit,
            unit and op != "delete",
            op in ("weight", "bias"),
            op == "weight",
            op in ("weight", "bias", "scale", "set", "gain"),
            op == "noise",
            op == "noise",
            op == "quant",
        ]
        for i, show in enumerate(visible):
            self.form.setRowVisible(i, show)
        notes = {
            "weight": "行是输出单元，列是输入单元。卷积层将输入通道与核坐标展平。编号从 0 开始。",
            "noise": "对每个权重加入独立零均值高斯噪声。记录标准差和种子，重复评估使用相同噪声。",
            "quant": "舍入后转回原精度。用于评估预测变化，文件大小和实际推理精度不变。",
            "delete": "移除权重行或通道、偏置与后继连接。支持顺序全连接、卷积与池化。残差或共享层请用屏蔽。",
            "patch": "将干净输入的对应激活值填回扰动后的同一位置。清空空间位置可回填整个通道。",
            "bias": "单元编号从 0 开始。偏置和权重的修改独立记录。",
            "scale": "将矩阵乘以给定系数，偏置保持原值。",
        }
        self.help.setText(
            notes.get(op, "编号从 0 开始。逗号可多选，范围写作 0-7。留空空间位置会作用于整个通道。")
        )
        self.form.labelForField(self.value).setText("乘数" if op in ("scale", "gain") else "新数值")
        if op in ("scale", "gain"):
            self.value.setValue(0.5)

    def submit(self):
        try:
            k = self.kind.currentData()
            op = {"kind": k}
            if k in ("delete", "mask", "set", "gain", "patch"):
                ix = number_list(self.indices.text())
                if not ix:
                    raise ValueError("请选择至少一个单元。")
                op["indices"] = ix
                if k != "delete" and self.select.text().strip():
                    a, b = map(int, self.select.text().replace("，", ",").split(","))
                    op["position"] = [a, b]
            if k in ("weight", "bias", "scale", "set", "gain"):
                op["value"] = self.value.value()
            if k in ("weight", "bias"):
                op.update(row=self.ix.value(), col=self.iy.value())
            if k == "noise":
                op.update(sigma=self.sigma.value(), seed=self.seed.value())
            if k == "quant":
                op["bits"] = self.bits.currentData()
            self.apply.emit(op)
        except ValueError as exc:
            QMessageBox.warning(self, "请检查输入", str(exc))

    def set_cell(self, i, j, value):
        self.kind.setCurrentIndex(self.kind.findData("weight"))
        self.ix.setValue(i)
        self.iy.setValue(j)
        self.value.setValue(value)
        self.value.setFocus()
        self.value.selectAll()


class InputEditor(QWidget):
    apply = Signal(object)

    def __init__(self):
        super().__init__()
        l = box(True, (0, 9, 3, 0), 9, self)
        self.sample_id = spin(0, 10**7, 0)
        self.feature = spin(0, 10**7, 0)
        self.delta = spin(-10000, 10000, 0.0, 0.01, 6)
        self.radius = spin(0, 10000, 0.0, 0.05, 5)
        self.seed = spin(0, 2**31 - 1, 823)
        self.top = spin(-1, 10000, -1)
        self.other = spin(-1, 10000, -1)
        f = form()
        for t, w in [
            ("数据行号", self.sample_id),
            ("输入坐标", self.feature),
            ("坐标增量", self.delta),
            ("随机半径", self.radius),
            ("随机种子", self.seed),
            ("目标类", self.top),
            ("参照类", self.other),
        ]:
            put_field(f, t, w)
        self.top.setSpecialValueText("自动 · 最高")
        self.other.setSpecialValueText("自动 · 次高")
        self.do = btn("应用到样本", "target", "soft")
        self.clear = btn("重置", "reset", "ghost")
        l.addLayout(f)
        self.keep = QCheckBox("保留已选扰动")
        self.keep.setToolTip("保持同一数据行，继续在已选扰动上修改坐标或求导目标。")
        self.keep.hide()
        l.addWidget(self.keep)
        l.addLayout(row(self.do, self.clear))
        l.addWidget(
            hint("只改变当前样本。图像按通道、行、列展开，编号从 0 开始。梯度目标为两类原始分数之差。")
        )
        l.addStretch()
        self.do.clicked.connect(self.submit)
        self.clear.clicked.connect(self.reset)

    def reset(self):
        self.delta.setValue(0.0)
        self.radius.setValue(0.0)
        self.top.setValue(-1)
        self.other.setValue(-1)
        self.apply.emit({"row": self.sample_id.value()})

    def submit(self):
        self.apply.emit(
            {
                "row": self.sample_id.value(),
                "delta": {str(self.feature.value()): self.delta.value()},
                "random_radius": self.radius.value(),
                "seed": self.seed.value(),
                "target": self.top.value(),
                "ref": self.other.value(),
            }
        )

    def configure(self, data):
        self.sample_id.setMaximum(data["n"] - 1)
        self.feature.setMaximum(math.prod(data["shape"]) - 1)
        self.top.setMaximum(len(data["classes"]) - 1)
        self.other.setMaximum(len(data["classes"]) - 1)


class InterventionDeck(QFrame):
    rankChanged = Signal(int, bool)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.setMinimumWidth(288)
        self.setMaximumWidth(440)
        l = box(True, (14, 12, 14, 13), 8, self)
        self.selected = label("—", TEAL, 14, True, True)
        self.undo = btn("", "undo", "ghost", "撤销上一次干预  Ctrl+Z")
        self.reset = btn("", "reset", "ghost", "还原基准与输入")
        l.addLayout(row(title("干预控制"), self.selected, None, self.undo, self.reset, gap=5))
        tabs = self.tabs = QTabWidget()
        tabs.tabBar().setExpanding(True)
        tabs.setDocumentMode(True)
        l.addWidget(tabs, 1)
        self.rankpage = QWidget()
        r = box(True, (1, 7, 3, 0), 6, self.rankpage)
        self.log = QCheckBox("对数")
        self.log.setToolTip("显示相对最大奇异值的 log₁₀ 尺度，下限为 10⁻⁶")
        r.addLayout(row(label("奇异值谱", TEXT, 13, True), None, self.log))
        self.spectrum = Bars()
        self.spectrum.placeholder = "此层无二维权重"
        self.spectrum.setMaximumHeight(188)
        r.addWidget(self.spectrum, 2)
        self.k = spin(0, 64, 64)
        self.k.setFixedWidth(73)
        self.maximum = label("/ 64", SUB, 13, True, True)
        r.addLayout(row(label("保留项数  k", TEXT, 13, True), None, self.k, self.maximum))
        self.slide = QSlider(Qt.Orientation.Horizontal)
        self.slide.setMinimumHeight(23)
        self.slide.setTracking(True)
        r.addWidget(self.slide)
        self.quick = []
        quick = row(gap=5)
        for i in range(4):
            b = btn("—")
            b.setCheckable(True)
            b.clicked.connect(lambda _, j=i: self.set_rank(self.preset[j]))
            self.quick.append(b)
            quick.addWidget(b)
        r.addLayout(quick)
        r.addSpacing(4)
        r.addWidget(separator())
        self.stats = []
        for t, tip in [
            ("数值秩", "σ 大于最大奇异值 × max(m,n) × 机器精度的项数"),
            (
                "谱能量比",
                "干预后与基准的奇异值平方和之比。仅截断时等于前 k 项能量占比，放大时可能超过 100%。",
            ),
            ("稠密权重", "当前原始权重矩阵行数 × 列数，不含偏置"),
            (
                "双因子估算",
                "按数值秩存储两个因子的参数量 r × (行数 + 列数)，不含偏置。拖动时按目标 k 预估。",
            ),
            ("相对重建误差", "‖W′ − W‖F / ‖W‖F，形状不同则不比较"),
            ("全网实际参数", "基准与当前预览的实际参数个数。稠密存储的 SVD 截断保留原始参数个数。"),
        ]:
            desc = label(t, SUB, 12)
            desc.setToolTip(tip)
            val = label("—", TEAL if len(self.stats) == 1 else TEXT, 13, True, True)
            val.setToolTip(tip)
            self.stats.append(val)
            r.addLayout(row(desc, None, val))
        self.project = btn("按已知数据平面投影", "layer", "soft")
        r.addWidget(self.project)
        self.project.hide()
        self.scan = btn("扫描多组秩", "chart", "ghost")
        r.addWidget(self.scan)
        r.addStretch(1)
        self.editor = Editor()
        self.input = InputEditor()
        tabs.addTab(scroller(self.rankpage), "降秩")
        tabs.addTab(scroller(self.editor), "参数干预")
        tabs.addTab(scroller(self.input), "输入")
        self.stack_list = combo([])
        self.stack_list.setSizeAdjustPolicy(
            self.stack_list.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.stack_list.setMinimumContentsLength(10)
        self.stack_list.setToolTip("当前有序干预记录。选择条目可定位相应层。")
        self.stack_info = btn("", "info", "ghost", "查看本次干预参数、测量定义与原始数据")
        l.addWidget(separator())
        l.addLayout(row(self.stack_list, self.stack_info, gap=3))
        self.probe = btn("扰动设置", "settings", "ghost")
        self.probe_value = label("", SUB, 12, False, True)
        l.addLayout(row(self.probe, None, self.probe_value))
        self.save = btn("保存对照", "save")
        self.fork = btn("创建分支", "branch", "soft")
        l.addLayout(row(self.save, self.fork, gap=6))
        self.log.toggled.connect(self._log)
        self.k.valueChanged.connect(self.set_rank)
        self.slide.valueChanged.connect(self._slide)
        self.slide.sliderReleased.connect(lambda: self.rankChanged.emit(self.slide.value(), False))
        self.spectrum.selected.connect(self.set_rank)
        self.preset = [4, 8, 16, 32]
        self.layer = None
        self.working = None
        self.stats0 = None

    def _log(self, b):
        self.spectrum.log = b
        self.spectrum.update()

    def _slide(self, k):
        self.set_rank(k, self.slide.isSliderDown())

    def set_rank(self, k, preview=False):
        self._display(k)
        self.rankChanged.emit(k, preview)

    def _display(self, k):
        with QSignalBlocker(self.slide), QSignalBlocker(self.k):
            self.slide.setValue(int(k))
            self.k.setValue(int(k))
        self.spectrum.k = k
        self.spectrum.update()
        for b, v in zip(self.quick, self.preset):
            b.setChecked(v == k)
        if self.stats0:
            s = self.stats0
            ev = s["energy"]
            self.stats[1].setText(pct(float(ev[k - 1]) if 0 < k <= len(ev) else 0.0))
            self.stats[3].setText(f"{k * sum(s['shape']):,}")

    def select(self, entry, ops):
        self.layer = entry
        self.stats0 = None
        self.selected.setText(entry["name"][:18])
        self.selected.setToolTip(entry["name"])
        self.spectrum.set(None, None, 0)
        w = entry["matrix"]
        maximum = min(w) if w else 0
        self.maximum.setText(f"/ {maximum}")
        self.preset = [max(1, round(maximum * i)) for i in (0.0625, 0.125, 0.25, 0.5)]
        if maximum <= 8:
            self.preset = [0, 1, max(2, maximum // 2), maximum]
        seen = set()
        for b, v in zip(self.quick, self.preset):
            b.setVisible(v not in seen and v <= maximum)
            seen.add(v)
            b.setText(str(v))
            b.setEnabled(bool(w) and 0 <= v <= maximum)
        for x in (self.k, self.slide):
            with QSignalBlocker(x):
                x.setRange(0, maximum)
            x.setEnabled(bool(w))
        for x in self.stats:
            x.setText("—")
        self.scan.setEnabled(bool(w))
        self.project.hide()
        self._display(self._current(ops))
        if not w and self.tabs.currentIndex() == 0:
            self.tabs.setCurrentIndex(1)

    def _current(self, ops):
        k = min(self.layer["matrix"]) if self.layer["matrix"] else 0
        for op in ops:
            if op["layer"] == self.layer["name"] and op["kind"] == "rank":
                k = int(op["rank"])
        return k

    def update_ops(self, ops):
        with QSignalBlocker(self.stack_list):
            self.stack_list.clear()
            if not ops:
                self.stack_list.addItem("基准快照  ·  无干预")
            for j, op in enumerate(ops):
                self.stack_list.addItem(f"{j + 1}   {operation_name(op)}", op["layer"])
            self.stack_list.setCurrentIndex(max(0, len(ops) - 1))
        self.undo.setEnabled(bool(ops))

    def set_result(self, r):
        if r["layer"] != self.layer["name"]:
            return
        base, after = r["base"], r["edit"]
        opt = r["request"].get("sample", {})
        self.input.sample_id.setValue(r["trace"]["row"])
        draw = opt.get("draw")
        carried = bool(draw or opt.get("plane_delta") is not None)
        self.input.keep.setVisible(carried)
        self.input.keep.setChecked(carried)
        self.input.keep.setText(f"保留已选扰动方向 {draw['index'] + 1}" if draw else "保留图中拖动的位移")
        self.input.top.setValue(opt.get("target", -1))
        self.input.other.setValue(opt.get("ref", -1))
        self.input.radius.setValue(opt.get("random_radius", 0.0))
        if opt.get("delta"):
            feature, value = next(iter(opt["delta"].items()))
            self.input.feature.setValue(int(feature))
            self.input.delta.setValue(value)
        else:
            self.input.delta.setValue(0.0)
        if opt.get("seed") is not None:
            self.input.seed.setValue(opt["seed"])
        s = self.stats0 = base["stats"]
        self.project.setVisible(r["can_project"] and s.get("shape", [0, 0])[1] > 2)
        m = r["metrics"]["params"]
        self.probe_value.setText(f"ε {m['epsilon']:.3g}  × {m['directions']}")
        if not s:
            return
        k = self._current(r["operations"])
        self.spectrum.set(s["singular"], after["stats"]["singular"], k)
        self._display(k)
        self.stats[0].setText(f"{s['rank']} → {after['stats']['rank']}")
        self.stats[1].setText(
            pct((after["stats"]["frobenius"] / s["frobenius"]) ** 2) if s["frobenius"] else "—"
        )
        self.stats[3].setText(f"{after['stats']['rank'] * sum(after['stats']['shape']):,}")
        actual = r["parameters"]
        self.stats[5].setText(f"{r.get('base_parameters', actual):,} → {actual:,}")
        self.stats[2].setText(f"{s['size']:,}")
        if base["w"].shape == after["w"].shape and s["frobenius"] > 0:
            import numpy as np

            self.stats[4].setText(pct(np.linalg.norm(base["w"] - after["w"]) / s["frobenius"]))
        else:
            self.stats[4].setText("—")
