"""Audit a PCA neighborhood instead of inferring proximity from the screen projection."""

import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QDialog

from neuralab.neighbors import local_spectrum, neighborhood

from .dialogs import RawDialog
from .plots import Curve
from .theme import (
    BLUE,
    ORANGE,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    combo,
    label,
    num,
    pct,
    populate,
    row,
    separator,
    spin,
    table,
)


class NeighborDialog(QDialog):
    def __init__(self, parent, result, point, record):
        super().__init__(parent)
        self.finished.connect(self.deleteLater)
        self.observation = result
        self.record = record
        self.chosen = None
        self.setWindowTitle("局部邻域 · 投影核验")
        self.resize(1010, 740)
        n = len(result["rows"])
        tags = [(0, "基准表示")]
        methods = [("pc2", "前两主轴"), ("pc3", "前三主轴")]
        if result["views"] == 2:
            tags.append((1, "对照表示"))
            methods.append(("other", "另一端原空间"))
        self.index = point % n
        self.view = combo(tags, point // n)
        self.compare = combo(methods)
        self.k = spin(1, min(n - 1, 128), min(n - 1, 15))
        self.k.setToolTip("邻居不包含锚点本身。原空间使用保存的特征向量，按欧氏距离从小到大排列。")
        self.raw = btn("原始数据", "grid")
        self.context = label("", TEAL, 14, True)
        l = box(True, 16, 8, self)
        l.addLayout(
            row(self.context, None, self.view, label("近邻 k", SUB), self.k, self.compare, self.raw)
        )
        self.info = label("", SUB, 12, wrap=True)
        l.addWidget(self.info)
        self.curve = Curve()
        self.curve.discrete = True
        self.curve.setMinimumHeight(190)
        l.addWidget(self.curve, 3)
        self.numbers = label("", TEXT, 13, True, wrap=True)
        l.addWidget(self.numbers)
        self.list = table(["样本编号", "类别", "原空间距离", "对照距离", "原名次", "对照名次", "近邻关系"])
        self.list.setMinimumHeight(160)
        l.addWidget(self.list, 4)
        self.caption = label("", SUB, 12, wrap=True)
        l.addWidget(self.caption)
        l.addWidget(separator())
        self.use = btn("以所选样本为中心", "target")
        self.back = btn("追踪所选样本", "arrow", "soft")
        close = btn("关闭")
        l.addLayout(row(self.use, self.back, None, close))
        self.view.currentIndexChanged.connect(self.compute)
        self.compare.currentIndexChanged.connect(self.redraw)
        self.k.valueChanged.connect(self.redraw)
        self.curve.selected.connect(lambda x: self.k.setValue(round(x)))
        self.raw.clicked.connect(self.raw_values)
        self.list.cellDoubleClicked.connect(lambda *_: self.recenter())
        self.use.clicked.connect(self.recenter)
        self.back.clicked.connect(self.trace)
        close.clicked.connect(self.reject)
        self.compute()

    def compute(self, *_):
        r = self.observation
        self.case = neighborhood(r, self.index + len(r["rows"]) * self.view.currentData())
        with QSignalBlocker(self.k):
            self.k.setMaximum(self.case["max_k"])
        self.redraw()

    def redraw(self, *_):
        r = self.observation
        c = self.case
        j = self.index
        self.context.setText(
            f"{r['layer'][:14]}   ·   #{str(c['ids'][j])[:24]}   ·   类别 {c['labels'][j]}"
        )
        self.info.setText(
            f"候选 {len(c['rows']) - 1:,} 个样本   ·   特征 {r['raw_dim']:,} 维   ·   按实际坐标计算距离，旋转和缩放不影响数值。并列时按原始行号排序。"
        )
        k = self.k.value()
        self.spectrum = local_spectrum(r, c, k)
        tag = self.compare.currentData()
        other = c[tag]
        ref = c["original"]
        steps = np.arange(1, c["max_k"] + 1)
        datasets = [("前两主轴", "pc2", BLUE), ("前三主轴", "pc3", TEAL), ("另一端原空间", "other", ORANGE)]
        self.curve.set(
            [
                (name, steps, c[key]["overlap"][: len(steps)], ink)
                for name, key, ink in datasets
                if key in c
            ],
            "近邻数量 k",
            "近邻保留率",
            yr=(0, 1),
            percent=True,
            cursor=k,
        )
        counts = [
            f"{name}  {round(c[key]['overlap'][k - 1] * k)}/{k}" for name, key, _ in datasets if key in c
        ]
        self.numbers.setText(
            "     ·     ".join(counts)
            + f"     ·     原空间半径 {num(self.spectrum['radius'])}     ·     同类 {pct(self.spectrum['same_class'], 1)}     ·     局部参与率 {num(self.spectrum['participation_ratio'])}"
        )
        a = ref["rank"]
        b = other["rank"]
        inside = np.where((a > 0) & ((a <= k) | (b <= k)))[0]
        self.indices = inside[np.argsort(a[inside])]
        data = []
        for i in self.indices:
            data.append(
                (
                    str(c["ids"][i]),
                    str(c["labels"][i]),
                    num(ref["distance"][i], 6),
                    num(other["distance"][i], 6),
                    int(a[i]),
                    int(b[i]),
                    "移入" if a[i] > k else "移出" if b[i] > k else "保留",
                )
            )
        populate(self.list, data, {0: TEAL, 4: BLUE})
        self.list.selectRow(0)
        self.caption.setText(
            f"表中列出原空间与「{self.compare.currentText()}」前 k 名的并集。局部参与率 (Σλ)² / Σλ² 用锚点和原空间近邻的中心化协方差谱计算，随邻域尺度而变。\n双击表格可更换锚点。追踪将返回当前工作台模型的同一数据行。"
        )

    def recenter(self):
        i = self.list.currentRow()
        if i >= 0:
            self.index = int(self.indices[i])
            self.compute()

    def trace(self):
        i = self.list.currentRow()
        if i >= 0:
            self.chosen = int(self.case["rows"][self.indices[i]])
            self.accept()

    def raw_values(self):
        RawDialog(
            self,
            {
                **self.case,
                "record_id": self.record,
                "local": self.spectrum,
                "comparison": self.compare.currentData(),
            },
            "邻域距离、顺序和局部谱",
            self.compare.currentData() + ".rank",
        ).exec()
