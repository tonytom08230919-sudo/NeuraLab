"""A single measured unit, its weighted inputs, and an exact symmetric decomposition of Δz."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Signal
from PySide6.QtGui import QPainterPath
from PySide6.QtWidgets import QWidget

from neuralab.pathways import available, decompose

from .dialogs import RawDialog
from .plots import AL, AR, EMPTY, LEFT, NONE, Canvas, color, line, pen, rounded, text
from .theme import (
    BLUE,
    BORDER,
    INNER,
    ORANGE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    combo,
    label,
    num,
    row,
    separator,
    spin,
)


def signed(v):
    return f"{v:+.4g}" if v else "0"


def ix_text(coords):
    return ",".join(map(str, coords))


def tint(v):
    return BLUE if v < 0 else ORANGE if v > 0 else QUIET


class InputLinks(Canvas):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.result = None
        self.focus = 0
        self.rows = []
        self.setMinimumHeight(261)
        self.export_title = "单元通路"
        self.setToolTip("点选行查看该连接的两次输入、权重及贡献分解。曲线宽度随所选量的绝对值线性增加。")

    def display(self, result, key, title, focus):
        self.result = result
        self.focus = focus
        self.rows = []
        if result:
            b = result["b"]
            self.values = b["contribution"] if key == "current" else result[key]
            self.order = np.argsort(-np.abs(self.values), kind="stable")
            self.title = title
            self.export_title = f"{result['layer']} · 单元 {result['unit']} · {title}"
        self.update()

    def draw(self, p, r):
        if not self.result:
            return super().draw(p, r)
        info = self.result
        a, b = info["a"], info["b"]
        n = len(self.order)
        height, width = r.height(), r.width()
        compact = width < 760
        right = min(width - 194, width * 0.736) if compact else width * 0.717
        left = right * (0.73 if compact else 0.69)
        count = min(14, n, max(2, int((height - 80) / 32)))
        visible = self.order[:count].copy()
        if self.focus not in visible:
            visible[-1] = self.focus
        top = 36
        dy = min(47, (height - 78) / count)
        top += (height - 78 - dy * count) / 2
        center = top + count * dy / 2
        mx = float(abs(self.values).max()) or 1
        self.rows = []
        # Keep the display legible with narrow dock layouts.
        headers = [
            (0.03, 0.3, "输入坐标", AL),
            (0.29, 0.20, "输入 a′", AR),
            (0.5, 0.20, "权重 w′", AR),
            (0.70, 0.26, self.title, AR),
        ]
        if compact:
            headers = [
                (0.025, 0.35, "输入坐标", AL),
                (0.38, 0.27, "权重 w′", AR),
                (0.66, 0.31, self.title, AR),
            ]
        for x, w, name, align in headers:
            text(p, QRectF(x * left, 1, w * left, 24), name, SUB, 12, align)
        text(p, QRectF(left + 2, 1, right - left - 6, 24), f"显示 {count}/{n} 项", QUIET, 11)
        p.setPen(pen(BORDER))
        line(p, 0, 30, right - 20, 30)
        for row_no, j in enumerate(visible):
            y = top + dy * (row_no + 0.5)
            region = QRectF(1, y - dy / 2 + 1, left, dy - 2)
            self.rows.append((region, int(j)))
            v = self.values[j]
            selected = j == self.focus
            ink = tint(v)
            accent = selected or bool(self.mouse and region.contains(self.mouse))
            fill = color(TEAL, 24) if selected else color(BORDER, 180) if accent else color(INNER, 235)
            rounded(p, region, fill, color(TEAL, 145) if selected else None, 5)
            source = ix_text(b["coordinates"][j]) if b["valid"][j] else "补零"
            terms = [source, num(b["input"][j]), num(b["weight"][j]), signed(v)]
            if compact:
                terms.pop(1)
            for k, ((x, w, _, align), item) in enumerate(zip(headers, terms)):
                fg = (
                    ink if k == len(terms) - 1 else TEAL if k == 0 and selected else TEXT if k == 0 else SUB
                )
                text(
                    p,
                    QRectF(x * left, y - 11, w * left, 22),
                    item,
                    fg,
                    12 if compact else 13,
                    align,
                    True,
                    k == len(terms) - 1,
                )
            start = left + 5
            stop = right - 2
            path = QPainterPath(QPointF(start, y))
            path.cubicTo(
                start + (stop - start) * 0.46, y, start + (stop - start) * 0.62, center, stop, center
            )
            p.setBrush(EMPTY)
            p.setPen(pen(ink, 0.65 + 4.8 * abs(v) / mx, 243 if accent else 132))
            p.drawPath(path)
            p.setPen(NONE)
            p.setBrush(color(ink, 240))
            p.drawEllipse(QPointF(start, y), 3.6, 3.6)

        tail = self.values.sum() - self.values[visible].sum()
        text(
            p,
            QRectF(3, height - 33, right - 4, 24),
            f"其余 {n - count} 项合计 {signed(tail)}     ·     蓝色为负，橙色为正",
            SUB,
            12,
            AL,
        )
        total_h = min(height - 16, 338)
        frame = QRectF(right, center - total_h / 2, width - right - 1, total_h)
        rounded(p, frame, INNER, BORDER, 10)
        p.setPen(pen(TEAL, 2))
        p.setBrush(color(INNER))
        p.drawEllipse(QPointF(right, center), 5, 5)
        x, w = right + 12, width - right - 24
        y = frame.top() + 10
        line_h = (total_h - 18) / 9
        name = f"{info['layer'][:14]}   ·   #{info['unit']}"
        if info["position"]:
            name += "   [" + ix_text(info["position"]) + "]"
        text(p, QRectF(x, y, w, line_h), name, TEAL, 13, AL, True, True)
        y += line_h
        text(p, QRectF(x, y, w, line_h), "线性输出变化 Δz", SUB, 12, AL)
        y += line_h
        text(p, QRectF(x, y, w, line_h), signed(info["delta_z"]), TEXT, 21, AL, True, True)
        y += line_h
        for name, v in [
            ("权重项", info["by_weight"].sum()),
            ("输入项", info["by_input"].sum()),
            ("偏置项", info["delta_bias"]),
        ]:
            text(p, QRectF(x, y, w, line_h), name, SUB, 12, AL)
            text(p, QRectF(x, y, w, line_h), signed(v), tint(v), 13, AR, True)
            y += line_h
        p.setPen(pen(BORDER))
        line(p, x, y, x + w, y)
        y += 2
        for name, key in (("z", "z"), ("h", "activation"), ("∂m/∂h", "gradient")):
            digit = 3 if w < 214 else 4
            text(p, QRectF(x, y, w, line_h), name, QUIET, 12, AL)
            text(
                p,
                QRectF(x, y, w, line_h),
                f"{num(a[key], digit)} → {num(b[key], digit)}",
                TEXT,
                11 if w < 214 else 12,
                AR,
                True,
            )
            y += line_h

    def mousePressEvent(self, event):
        if event.button() == LEFT:
            for region, j in self.rows:
                if region.contains(event.position()):
                    self.picked.emit(j)
                    return


class PathwayTab(QWidget):
    edit = Signal(int, int, float)
    source = Signal(str)
    recompute = Signal()

    def __init__(self):
        super().__init__()
        self.data = self.result = self.location = self.pending = None
        layout = box(True, (0, 9, 0, 0), 7, self)
        self.head = label("", TEAL, 13, True, True)
        self.unit = spin(0, 0, 0)
        self.target = label("输出单元", SUB)
        self.row_coord = spin(0, 0, 0)
        self.column_coord = spin(0, 0, 0)
        self.place = label("行 / 列", SUB, 12)
        self.comparison = combo(
            [("full", "基准 → 干预后"), ("input", "基准 → 仅输入扰动"), ("edit", "仅输入扰动 → 干预后")]
        )
        self.raw = btn("数值", "grid")
        self.recheck = btn("按当前条件重测", "reset", "soft")
        layout.addLayout(
            row(
                self.head,
                self.target,
                self.unit,
                self.place,
                self.row_coord,
                self.column_coord,
                None,
                self.comparison,
                self.raw,
            )
        )
        self.order = combo(
            [
                ("delta", "贡献变化"),
                ("current", "当前贡献"),
                ("by_weight", "权重项"),
                ("by_input", "输入项"),
            ]
        )
        self.note = label("", SUB, 12, wrap=True)
        desc = row(label("按绝对值排序", SUB, 12), self.order, 7, self.note, self.recheck)
        desc.setStretch(3, 1)
        layout.addLayout(desc)
        self.plot = InputLinks()
        layout.addWidget(self.plot, 1)
        self.totals = label("", SUB, 12, wrap=True)
        layout.addWidget(self.totals)
        layout.addWidget(separator())
        self.col = spin(0, 0, 0)
        self.show_cell = btn("定位权重", "target", "soft")
        self.up = btn("追溯来源", "back")
        self.detail = label("", TEXT, 13, False, True, True)
        self.parts = label("", SUB, 12, wrap=True)
        bottom = row(label("权重列", SUB), self.col, self.detail, self.up, self.show_cell)
        bottom.setStretch(2, 1)
        layout.addLayout(bottom)
        layout.addWidget(self.parts)
        for selector in (self.unit, self.column_coord, self.row_coord):
            selector.valueChanged.connect(lambda _: self.update_value(True))
        self.order.currentIndexChanged.connect(lambda _: self.update_value(True))
        self.comparison.currentIndexChanged.connect(self.configure)
        self.col.valueChanged.connect(self.show_column)
        self.plot.picked.connect(self.col.setValue)
        self.up.clicked.connect(self.jump)
        self.raw.clicked.connect(self.show_raw)
        self.show_cell.clicked.connect(self.select_cell)
        self.recheck.clicked.connect(self.recompute)

    def set_result(self, data):
        self.data = data
        self.configure()

    def configure(self, *_):
        data = self.data
        if not data:
            return
        self.head.setText(data["layer"][:16])
        self.recheck.setVisible("affine" not in data["trace"]["base"])
        try:
            shape = available(data, self.comparison.currentData())
        except ValueError as e:
            self.failed(str(e))
            return
        spatial = len(shape) == 3
        self.target.setText("输出通道" if spatial else "输出单元")
        for w in (self.place, self.column_coord, self.row_coord):
            w.setVisible(spatial)
        here = (data["run"], data["layer"], tuple(shape))
        defaults = [0, shape[1] // 2, shape[2] // 2] if spatial else [0]
        moved = self.location != here
        if self.pending and self.pending[0] == data["layer"]:
            defaults = self.pending[1]
            moved = True
        self.pending = None
        for i, selector in enumerate((self.unit, self.row_coord, self.column_coord)[: len(shape)]):
            with QSignalBlocker(selector):
                selector.setMaximum(shape[i] - 1)
                if moved:
                    selector.setValue(int(defaults[i]) if i < len(defaults) else 0)
        self.location = here
        self.update_value(moved, spatial)

    def failed(self, reason):
        self.result = None
        self.plot.placeholder = reason
        self.plot.display(None, "", "", 0)
        self.note.setText("选择全连接或二维卷积查看一条线性通路。")
        self.totals.clear()
        self.parts.clear()
        self.detail.clear()
        self.enable(False)

    def enable(self, enabled):
        for w in (
            self.unit,
            self.row_coord,
            self.column_coord,
            self.order,
            self.col,
            self.show_cell,
            self.up,
            self.raw,
        ):
            w.setEnabled(enabled)

    def update_value(self, reset=False, spatial=None):
        if not self.data:
            return
        if spatial is None:
            spatial = not self.place.isHidden()
        pos = (self.row_coord.value(), self.column_coord.value()) if spatial else ()
        try:
            result = decompose(self.data, self.comparison.currentData(), self.unit.value(), pos)
        except ValueError as e:
            self.failed(str(e))
            return
        self.result = result
        self.enable(True)
        a, b = result["a"], result["b"]
        title = "当前贡献 c′ = w′a′" if self.order.currentData() == "current" else "Δc = w′a′ − wa"
        tag = "双因子合并" if a["factored"] or b["factored"] else b["nonlinearity"]
        self.note.setText(
            f"样本 {str(result['sample_id'])[:20]}   ·   {title}   ·   {tag}   ·   m = z[{result['target']}] − z[{result['ref']}]"
        )
        diff = max(abs(a["residual"]), abs(b["residual"]), abs(result["residual"]))
        self.totals.setText(
            f"全量求和   Δz = Σ(Δw·ā + w̄·Δa) + Δb     ·     重建 {num(result['reconstructed'], 6)}     ·     "
            f"最大绝对偏差 {num(diff, 4)}     ·     h 为激活及干预后实测值"
        )
        self.totals.setToolTip(
            "用保存的权重和输入在 FP64 下重新求和。偏差取两次线性输出及其差值相对实测的最大绝对差。"
            "因子合并、卷积内部精度和浮点舍入都可能产生残差。"
        )
        order = self.order.currentData()
        values = b["contribution"] if order == "current" else result[order]
        with QSignalBlocker(self.col):
            self.col.setMaximum(len(values) - 1)
            if reset:
                self.col.setValue(int(np.argmax(abs(values))))
        self.plot.display(result, order, self.order.currentText(), self.col.value())
        self.show_column(self.col.value())

    def show_column(self, j):
        r = self.result
        if not r:
            return
        a, b = r["a"], r["b"]
        self.plot.focus = j
        self.plot.update()
        self.detail.setText(
            f"a  {num(a['input'][j])} → {num(b['input'][j])}     w  {num(a['weight'][j])} → {num(b['weight'][j])}"
        )
        src = b["source"]
        tag = f"{src or '层输入'} [{ix_text(b['coordinates'][j])}]" if b["valid"][j] else "零填充"
        self.parts.setText(
            f"{tag}     ·     Δc {signed(r['delta'][j])}   =   权重项 {signed(r['by_weight'][j])}   +   输入项 {signed(r['by_input'][j])}     ·     横线代表前后均值"
        )
        self.up.setEnabled(bool(b["valid"][j] and src and src != "input"))
        w = self.data["edit"]["w"]
        self.show_cell.setEnabled(
            w is not None
            and w.shape == self.data["base"]["w"].shape
            and self.comparison.currentData() != "input"
        )

    def jump(self):
        if self.result:
            b = self.result["b"]
            self.pending = (b["source"], b["coordinates"][self.col.value()])
            self.source.emit(b["source"])

    def select_cell(self):
        if self.result:
            j = self.col.value()
            self.edit.emit(self.unit.value(), j, float(self.result["b"]["weight"][j]))

    def show_raw(self):
        if self.result:
            RawDialog(self, self.result, "单元通路与贡献分解", "delta").exec()
