"""Inspect one measured perturbation direction at every radius of a paired scan."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QDialog, QHeaderView

from neuralab.crossings import pair_mask, selected_rates

from .plots import Curve
from .response import event_at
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
    pct,
    populate,
    row,
    separator,
    spin,
    table,
    title,
)

FILTERS = [
    ("all", "全部配对方向"),
    ("earlier", "两侧翻转 · 所选更早"),
    ("later", "两侧翻转 · 所选更晚"),
    ("same", "两侧翻转 · 同一半径"),
    ("only_edit", "仅所选模型翻转"),
    ("only_base", "仅基准模型翻转"),
    ("neither", "两侧均未测到翻转"),
    ("returned", "所选模型曾翻转后恢复"),
]


def _state(predictions, clean, first, i):
    if i == first:
        return "首次翻转", ORANGE
    if predictions[i] == clean:
        return ("回到原类", TEAL) if 0 <= first < i else ("保持", SUB)
    if i and predictions[i - 1] == clean:
        return "再次翻转", ORANGE
    return "仍偏离原类", ORANGE


class DirectionDialog(QDialog):
    def __init__(self, parent, observation, cell, mode="delta_flip"):
        super().__init__(parent)
        self.finished.connect(self.deleteLater)
        self.obs = r = observation
        self.chosen = None
        self.i, j = cell
        self.b = r["base_index"]
        self.d = r["noisy_pred"].shape[-1]
        self.setWindowTitle("方向轨迹 · 首次翻转与恢复")
        self.resize(1010, 758)
        layout = box(parent=self, margins=18, gap=10)
        self.rank = combo(
            [(idx, "基准" if idx == self.b else f"k = {k}") for idx, k in enumerate(r["ranks"])], j
        )
        self.rank.setFixedWidth(102)
        self.group = combo(FILTERS)
        self.group.setMinimumWidth(196)
        self.agree = QCheckBox("仅起始预测相同")
        self.agree.setToolTip("只保留两模型在原始输入上预测同一类别的样本。")
        self.scope = label("", TEAL, 12, True)
        layout.addLayout(row(title("方向轨迹"), 5, self.rank, self.group, self.agree, None, self.scope))
        panel, inner = card(12, 8, False)
        layout.addWidget(panel, 4)
        self.curve = Curve()
        self.curve.discrete = True
        self.curve.setMinimumSize(420, 166)
        inner.addWidget(self.curve, 1)
        inner.addWidget(separator(True))
        options = box(gap=8)
        self.view_mode = combo(
            [
                ("both", "所选模型 · 当前与累计"),
                ("cumulative", "累计翻转率 · 模型对照"),
                ("point", "当前翻转率 · 模型对照"),
            ]
        )
        self.view_mode.setFixedWidth(224)
        options.addWidget(self.view_mode)
        self.at = label("", SUB, 12)
        self.a = label("", TEAL, 14, True)
        self.c = label("", BLUE, 14, True)
        self.recovered = label("", ORANGE, 12)
        for line in (self.at, self.a, self.c, self.recovered):
            options.addWidget(line)
        options.addStretch()
        self.export = btn("导出曲线", "export", "ghost")
        options.addLayout(row(self.export, None))
        inner.addLayout(options)
        self.sample = label("", TEXT, 13, True)
        self.sample.setMinimumWidth(160)
        self.prev = btn("", "back", "soft", "上一条配对方向")
        self.next = btn("", "arrow", "soft", "下一条配对方向")
        self.position = spin(1, 1, 1)
        self.position.setAccessibleName("配对方向序号")
        self.position.setFixedWidth(99)
        self.count = label("", SUB, 12)
        layout.addLayout(row(self.sample, None, self.prev, self.position, self.count, self.next))
        self.baseline = label("", BLUE, 12, True)
        self.edited = label("", TEAL, 12, True)
        layout.addLayout(row(self.baseline, 12, self.edited, None))
        self.table = table(["设定 ε", "实际 ‖δ‖₂", "基准预测", "基准状态", "所选预测", "所选状态"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(133)
        layout.addWidget(self.table, 5)
        layout.addWidget(
            hint(
                "每条轨迹固定样本与随机方向。翻转相对各自的起始预测，恢复表示回到该类别。"
                "图中比例以当前筛选的配对方向为分母。折线只连接实测点，未测到翻转无法证明区间内稳定。"
            )
        )
        self.trace = btn("追踪所选半径", "target", "primary")
        close = btn("关闭")
        for button in (self.prev, self.next, self.export, close, self.trace):
            button.setAutoDefault(False)
        layout.addLayout(
            row(
                label(
                    f"{r['layer']}   /   STEP {r['step']:,}    ·    种子 {r['probe']['seed']}    ·    方向编号从 0 开始",
                    QUIET,
                    12,
                ),
                None,
                close,
                self.trace,
            )
        )
        self.rank.currentIndexChanged.connect(self.refresh)
        self.group.currentIndexChanged.connect(self.refresh)
        self.agree.toggled.connect(self.refresh)
        self.view_mode.currentIndexChanged.connect(self.plot)
        self.position.valueChanged.connect(self.show_pair)
        self.prev.clicked.connect(self.position.stepDown)
        self.next.clicked.connect(self.position.stepUp)
        self.table.currentCellChanged.connect(self.select)
        self.table.cellDoubleClicked.connect(self.choose)
        self.curve.selected.connect(self.focus_radius)
        self.export.clicked.connect(lambda: self.curve.export())
        self.trace.clicked.connect(self.choose)
        close.clicked.connect(self.reject)
        row_idx, direction = event_at(r, self.i, j, mode)
        self.refresh(prefer=row_idx * self.d + (direction or 0))

    def refresh(self, *_, prefer=None):
        r = self.obs
        self.j = self.rank.currentData()
        mask = pair_mask(r, self.j, self.group.currentData(), self.agree.isChecked())
        if prefer is None and hasattr(self, "pairs") and len(self.pairs):
            prefer = self.pairs[self.position.value() - 1]
        self.pairs = np.flatnonzero(mask)
        count = len(self.pairs)
        self.scope.setText(f"{np.count_nonzero(mask.any(axis=1)):,} 个样本   ·   {count:,} 对方向")
        self.count.setText(f"/ {count:,}")
        pos = np.searchsorted(self.pairs, prefer) if prefer is not None else 0
        if not count or pos == count or self.pairs[pos] != prefer:
            pos = 0
        with QSignalBlocker(self.position):
            self.position.setRange(1, max(1, count))
            self.position.setValue(int(pos) + 1)
        for control in (self.trace, self.export, self.position, self.view_mode):
            control.setEnabled(bool(count))
        if not count:
            self.table.setRowCount(0)
            self.curve.set([])
            self.curve.placeholder = "没有匹配方向，请调整筛选条件"
            self.prev.setEnabled(False)
            self.next.setEnabled(False)
            for w in (self.at, self.a, self.c, self.recovered, self.baseline, self.edited):
                w.clear()
            self.sample.setText("无匹配方向")
            return
        self.now, self.ever = selected_rates(r, self.j, mask)
        self.ref_now, self.ref_ever = selected_rates(r, self.b, mask)
        self.plot()
        self.show_pair()

    def plot(self, *_):
        if not len(self.pairs):
            return
        metric = self.view_mode.currentData()
        rank = self.rank.currentText()
        x = self.obs["radii"]
        if metric == "both":
            self.lines = [(rank + " 累计", x, self.ever, TEAL), (rank + " 当前", x, self.now, BLUE)]
        else:
            y, y0 = (self.ever, self.ref_ever) if metric == "cumulative" else (self.now, self.ref_now)
            self.lines = [(rank, x, y, TEAL), ("基准", x, y0, BLUE)]
        upper = min(1.0, max(0.005, max(line[2].max() for line in self.lines) * 1.08))
        name = {"both": "翻转率", "point": "当前翻转率", "cumulative": "累计翻转率"}[metric]
        self.curve.set(
            self.lines,
            "设定半径 ε",
            f"{name}  /  {len(self.pairs):,} 对方向",
            yr=(0.0, upper),
            percent=True,
            cursor=x[self.i],
        )
        self.curve.export_title = f"方向轨迹_{self.obs['layer']}_k{self.obs['ranks'][self.j]}_{name}"
        self.select(self.i)

    def focus_radius(self, value):
        if len(self.pairs):
            self.table.selectRow(int(np.argmin(np.abs(np.asarray(self.obs["radii"]) - value))))

    def show_pair(self, *_):
        r, j, b = self.obs, self.j, self.b
        pos = self.position.value()
        self.prev.setEnabled(pos > 1)
        self.next.setEnabled(pos < len(self.pairs))
        idx, d = self.pair = divmod(int(self.pairs[pos - 1]), self.d)
        sid = str(r["ids"][idx])
        self.sample.setToolTip(sid)
        short = sid if len(sid) <= 26 else sid[:23] + "…"
        self.sample.setText(
            f"样本行 {r['rows'][idx]}    ·    ID {short}    ·    标签 {r['labels'][idx]}    ·    方向 {d}"
        )
        columns = []
        for model, caption, widget in (
            (b, "基准", self.baseline),
            (j, self.rank.currentText(), self.edited),
        ):
            clean = int(r["clean_pred"][model, idx])
            first = int(r["first_flip_index"][model, idx, d])
            info = f"首次测得 ε = {r['radii'][first]:g}" if first >= 0 else "网格内未测到翻转"
            widget.setText(f"{caption}    起始类 {clean}    /    {info}")
            predictions = r["noisy_pred"][:, model, idx, d]
            columns.append(
                [(int(value), *_state(predictions, clean, first, t)) for t, value in enumerate(predictions)]
            )
        left, right = columns
        with QSignalBlocker(self.table):
            populate(
                self.table,
                [
                    [f"{e:.9g}", f"{r['actual_radii'][t, idx, d]:.8g}", *left[t][:2], *right[t][:2]]
                    for t, e in enumerate(r["radii"])
                ],
                {2: BLUE, 4: TEAL},
            )
            for t in range(len(left)):
                self.table.item(t, 3).setForeground(QColor(left[t][2]))
                self.table.item(t, 5).setForeground(QColor(right[t][2]))
            self.table.selectRow(self.i)
        self.select(self.i)

    def select(self, i, *_):
        if i < 0 or not len(self.pairs):
            return
        self.i = int(i)
        radius = self.obs["radii"][i]
        self.curve.playhead = radius
        self.curve.update()
        self.at.setText(f"设定半径 ε = {radius:g}")
        for series, widget in zip(self.lines, (self.a, self.c), strict=True):
            widget.setText(f"{series[0]}    {pct(series[2][i])}")
        n = round((self.ever[i] - self.now[i]) * len(self.pairs))
        self.recovered.setText(f"所选已恢复   {n:,} / {len(self.pairs):,}")

    def choose(self, *_):
        if len(self.pairs):
            self.chosen = self.i, self.j, *self.pair
            self.accept()
