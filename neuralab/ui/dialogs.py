"""Raw, addressable arrays and controls for matched experimental conditions."""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QAbstractTableModel, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTableView,
    QTabWidget,
    QWidget,
)

from neuralab.config import SPLITS

from .controls import form, put_field
from .theme import (
    QUIET,
    SUB,
    TEAL,
    box,
    btn,
    combo,
    font,
    hint,
    label,
    populate,
    row,
    spin,
    table,
    title,
)


def accepted(d):
    return d.exec() == QDialog.DialogCode.Accepted


def footer(dialog, l, action):
    ok = btn(action, None, "primary")
    cancel = btn("取消")
    ok.setDefault(True)
    ok.clicked.connect(dialog.accept)
    cancel.clicked.connect(dialog.reject)
    l.addLayout(row(None, cancel, ok))
    return ok


def message(parent, caption, desc, details="", error=False):
    q = QMessageBox(parent)
    q.setWindowTitle(caption)
    q.setTextFormat(Qt.TextFormat.PlainText)
    q.setText(desc[:800])
    if details:
        q.setDetailedText(details)
    q.setIcon(QMessageBox.Icon.Warning if error else QMessageBox.Icon.Information)
    q.exec()
    q.deleteLater()


class ProbeDialog(QDialog):
    def __init__(self, parent, cfg, data):
        super().__init__(parent)
        self.setWindowTitle("输入扰动与评估范围")
        self.resize(486, 440)
        l = box(True, 22, 12, self)
        l.addWidget(title("配对评估"))
        l.addWidget(
            hint("同一个样本在基准与干预后使用相同的扰动。调参请使用验证集，确定方案后再评估测试集。")
        )
        f = form()
        self.split = combo(list(SPLITS.items()), cfg["split"])
        self.limit = spin(0, 10**7, int(cfg.get("max_samples", 0)))
        self.limit.setSpecialValueText("全部样本")
        self.eps = spin(0, 100, cfg["epsilon"], 0.01, 5)
        self.dirs = spin(1, 512, cfg["directions"])
        self.seed = spin(0, 2**31 - 1, cfg["seed"])
        spaces = [("all", "全空间 · 球面均匀")]
        if data["has_plane"]:
            spaces.append(("tangent", "已知平面内"))
            if data["shape"][0] > 2:
                spaces.append(("normal", "已知平面的正交补"))
        self.space = combo(spaces, cfg["space"])
        self.jac = QCheckBox("精确计算每个样本的概率雅可比范数")
        self.jac.setChecked(cfg.get("jacobian", False))
        for name, w in [
            ("数据划分", self.split),
            ("样本上限", self.limit),
            ("L₂ 半径 ε", self.eps),
            ("每样本方向数", self.dirs),
            ("方向分布", self.space),
            ("扰动种子", self.seed),
        ]:
            put_field(f, name, w)
        l.addLayout(f)
        l.addWidget(self.jac)
        l.addWidget(
            hint(
                "有输入边界时按声明范围裁剪，实际扰动长度逐项记录。雅可比计算假设样本间独立，随类别数增加会更耗时。"
            )
        )
        footer(self, l, "重新评估")

    def values(self):
        return {
            "split": self.split.currentData(),
            "max_samples": self.limit.value(),
            "epsilon": self.eps.value(),
            "directions": self.dirs.value(),
            "seed": self.seed.value(),
            "space": self.space.currentData(),
            "jacobian": self.jac.isChecked(),
        }


class ForkDialog(QDialog):
    def __init__(self, parent, state, layer, ops, rank):
        super().__init__(parent)
        self.setWindowTitle("从快照创建实验分支")
        self.resize(510, 410)
        self.src = state
        self.ops = ops
        self.layer = layer
        t = state["run"]["config"]["train"]
        l = box(True, 22, 13, self)
        l.addWidget(title(f"分支起点   ·   第 {state['step']:,} 步"))
        l.addWidget(
            hint(
                f"来源   {state['run']['name']}   /   {state['run']['id']}\n父实验与已有训练历史保持不变。"
            )
        )
        self.name = QLineEdit()
        self.name.setPlaceholderText("留空则按来源和条件生成名称")
        choices = [("edit", "保留当前参数干预"), ("A", "A   原模型对照")]
        if layer["matrix"]:
            choices.append(("B", "B   从基准截断 · 无约束续训"))
            if state["model"]["graph"] and layer["type"] in ("dense", "conv"):
                choices.append(("C", "C   从基准分解 · 双因子续训"))
        self.mode = combo(choices, "edit" if ops else "A")
        bound = min(layer["matrix"]) if layer["matrix"] else 1
        self.rank = spin(1, bound, min(max(rank, 1), bound))
        self.steps = spin(1, 1000000, 100, 25)
        self.lr = spin(0.00000001, 10, t["lr"], 0.001, 8)
        self.train_now = QCheckBox("创建后立即续训")
        self.form = f = form()
        for k, w in [
            ("名称", self.name),
            ("实验条件", self.mode),
            (f"{layer['name']} 的目标秩", self.rank),
            ("学习率", self.lr),
            ("续训步数", self.steps),
        ]:
            put_field(f, k, w)
        l.addLayout(f)
        self.mode.currentIndexChanged.connect(self._sync)
        self._sync()
        l.addWidget(self.train_now)
        l.addWidget(
            hint(
                "新分支从第 0 步记录，共用初始化规则、批次顺序与学习率，重置优化器。A/B/C 从基准独立创建。若只需恢复原训练，请使用“继续训练”。"
            )
        )
        footer(self, l, "创建分支")

    def _sync(self):
        self.form.setRowVisible(2, self.mode.currentData() in ("B", "C"))

    def values(self):
        return {
            "mode": self.mode.currentData(),
            "operations": self.ops,
            "layer": self.layer["name"],
            "rank": self.rank.value(),
            "name": self.name.text().strip(),
            "training": {"lr": self.lr.value(), "steps": self.steps.value()},
        }


class ArrayModel(QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.start = 0
        self.array = np.empty((0, 0))

    def set(self, a, start=0):
        self.beginResetModel()
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a[:, None]
        elif a.ndim > 2:
            a = a.reshape(len(a), -1)
        self.start = start
        self.array = a
        self.endResetModel()

    def rowCount(self, parent=None):
        return len(self.array)

    def columnCount(self, parent=None):
        return min(512, max(0, self.array.shape[1] - self.start))

    def headerData(self, i, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole:
            return str(i + self.start if orientation == Qt.Orientation.Horizontal else i)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return str(self.array[index.row(), index.column() + self.start])


MATH = """指标约定

基准是在指定训练步、未进行本次干预的模型。干预按记录顺序执行，所有分类分数均指 softmax 之前的 logits。

准确率    mean 𝟙[argmax z(x) = y]
交叉熵    mean −ln p(y|x)
扰动翻转率    先按方向再按样本取平均，比较同一模型在 x 与 x+δ 的预测类别
扰动后准确率    以真实标签为参照，图像先裁剪到有效像素范围
局部敏感度    概率对输入的雅可比矩阵 Frobenius 范数，坐标为模型输入
分数差 m    z[目标] − z[参照]，三次前向使用相同类别顺序
激活梯度    ∂m/∂h，每层使用实际前向张量，未连接的梯度为空
回填恢复比    (m干预 − m扰动) / (m原始 − m扰动)，原差极小时留空

奇异值分解    W = U diag(σ) Vᵀ，截断保留前 k 个非负奇异值
谱能量    Σ前k σ² / Σ全部 σ²
数值秩    计数 σᵢ > σ₁ · max(m,n) · eps(dtype)
稳定秩    Σσ² / σ₁²
谱熵秩    exp(−Σ q ln q)，q = σ / Σσ
双因子参数量    k(m+n)，仅计权重。按稠密格式保存截断矩阵不会缩小形状
交互量    I(a,b) = mₐ + mᵦ − mₐᵦ − m原。对角线显示单次消融下降量

PCA    用拟合样本的均值和主轴作线性投影。方差占比由样本协方差特征值归一化
参与率    (Σ λ)² / Σ λ²，反映线性方差集中度
局部有效维度    Σ μ/(μ+λ)，μ 为平均交叉熵的广义高斯–牛顿矩阵特征值
高维切片    仅展示选定平面内固定类别对的分数差，投影点可能位于切片外
"""


class RawDialog(QDialog):
    def __init__(self, parent, value, caption="原始数据与数学定义", prefer=None):
        super().__init__(parent)
        self.finished.connect(self.deleteLater)
        self.setWindowTitle(caption)
        self.resize(1000, 715)
        self.arrays = {}

        def parse(v, k=""):
            if isinstance(v, np.ndarray):
                self.arrays[k] = v
                return {"array": k, "shape": list(v.shape), "dtype": str(v.dtype)}
            if isinstance(v, dict):
                return {key: parse(a, f"{k}.{key}" if k else str(key)) for key, a in v.items()}
            if isinstance(v, (list, tuple)):
                return [parse(item, f"{k}[{i}]") for i, item in enumerate(v)]
            if isinstance(v, np.generic):
                return v.item()
            return v

        meta = parse(value)
        l = box(True, 16, 10, self)
        tabs = QTabWidget()
        l.addWidget(tabs, 1)
        if self.arrays:
            page = QWidget()
            layout = box(True, (0, 8, 0, 0), 8, page)
            self.names = combo([(s, s) for s in sorted(self.arrays)])
            self.start = spin(0, 0, 0)
            self.desc = label("", SUB, 12)
            names = row(self.names, label("起始列", QUIET, 12), self.start)
            names.setStretch(0, 1)
            layout.addLayout(names)
            self.table = QTableView()
            self.model = ArrayModel(self)
            self.table.setModel(self.model)
            self.table.setFont(font(13, False, True))
            self.table.setAlternatingRowColors(True)
            self.table.horizontalHeader().setDefaultSectionSize(125)
            self.table.verticalHeader().setDefaultSectionSize(26)
            self.table.setShowGrid(False)
            layout.addWidget(self.table, 1)
            csv = btn("另存 CSV", "export")
            npy = btn("另存 NPY", "save")
            layout.addLayout(row(self.desc, None, csv, npy))
            csv.clicked.connect(lambda: self._save("csv"))
            npy.clicked.connect(lambda: self._save("npy"))
            tabs.addTab(page, f"数值数组  ·  {len(self.arrays)}")
            self.names.currentIndexChanged.connect(self._change)
            self.start.valueChanged.connect(self._view)
            if prefer in self.arrays:
                self.names.setCurrentIndex(self.names.findData(prefer))
            self._change()
            QShortcut(QKeySequence.StandardKey.Copy, self.table, activated=self._copy)
        for name, body in [
            ("记录与参数", json.dumps(meta, ensure_ascii=False, indent=2, default=str)),
            ("数学定义", MATH),
        ]:
            view = QPlainTextEdit()
            view.setFont(font(14, False, name == "记录与参数"))
            view.setReadOnly(True)
            view.setPlainText(body)
            tabs.addTab(view, name)
        close = btn("关闭")
        close.clicked.connect(self.accept)
        l.addLayout(
            row(hint("数组使用从 0 开始的索引。高阶张量保留首轴，其余轴按原顺序展开。"), None, close)
        )

    def _change(self):
        x = self.arrays[self.names.currentData()]
        self.start.setValue(0)
        self.start.setMaximum(max(0, int(np.prod(x.shape[1:])) - 1))
        self.desc.setText(f"{x.dtype}    ·    {' × '.join(map(str, x.shape))}    ·    {x.nbytes:,} B")
        self._view()

    def _view(self):
        self.model.set(self.arrays[self.names.currentData()], self.start.value())

    def _copy(self):
        indexes = self.table.selectedIndexes()
        rows = {}
        for ix in sorted(indexes, key=lambda i: (i.row(), i.column())):
            rows.setdefault(ix.row(), []).append(self.model.data(ix))
        QApplication.clipboard().setText("\n".join("\t".join(row) for row in rows.values()))

    def _save(self, fmt):
        key = self.names.currentData()
        name = key.replace("/", "_").replace("\\", "_").replace(":", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "保存数组", name + "." + fmt, f"{fmt.upper()} (*.{fmt})"
        )
        if path:
            if fmt == "npy":
                np.save(path, self.arrays[key], allow_pickle=False)
            else:
                import csv

                with open(path, "w", encoding="utf-8-sig", newline="") as f:
                    csv.writer(f).writerows(self.model.array)


class SensitivityDialog(QDialog):
    """View the empirical distribution and the fixed original-correct subgroup."""

    def __init__(self, parent, metrics):
        from .plots import Curve

        super().__init__(parent)
        self.finished.connect(self.deleteLater)
        self.setWindowTitle("输入扰动敏感度")
        self.resize(850, 685)
        self.values = metrics
        l = box(True, 18, 10, self)
        self.metric_name = combo(
            [
                ("flip", "样本翻转率"),
                ("prob_change", "概率向量的 L₂ 变化"),
                ("radius", "实际扰动半径"),
                ("noisy_correct", "扰动后正确率"),
            ]
        )
        if "jacobian" in metrics["clean"]:
            self.metric_name.addItem("概率雅可比 ‖J‖F", "jacobian")
        self.correct = QCheckBox("仅原模型答对的样本")
        self.correct.setEnabled("originally_correct" in metrics)
        l.addLayout(row(title("逐样本配对分布"), None, self.correct, self.metric_name))
        self.scope = label("", SUB, 12, wrap=True)
        l.addWidget(self.scope)
        self.chart = Curve()
        l.addWidget(self.chart, 1)
        self.stats = table(["模型", "样本数", "均值", "中位数", "P90", "P99", "最大值"])
        self.stats.setFixedHeight(103)
        self.stats.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        l.addWidget(self.stats)
        self.desc = hint("")
        l.addWidget(self.desc)
        settings = btn("评估设置", "settings", "soft")
        raw = btn("逐样本数据", "grid")
        export = btn("导出图表", "export")
        close = btn("关闭")
        l.addLayout(row(settings, raw, export, None, close))
        settings.clicked.connect(self.accept)
        raw.clicked.connect(
            lambda: RawDialog(self, self.values, "输入扰动原始数据", "modified.flip").exec()
        )
        export.clicked.connect(self.chart.export)
        close.clicked.connect(self.reject)
        self.correct.toggled.connect(self.draw)
        self.metric_name.currentIndexChanged.connect(self.draw)
        self.draw()

    def draw(self, *_):
        from .theme import BLUE, num, pct

        m = self.values
        opt = m["params"]
        name = self.metric_name.currentData()
        take = m["clean"]["correct"] if self.correct.isChecked() else slice(None)
        rows = []
        series = []
        fmt = pct if name in ("flip", "noisy_correct") else lambda v: num(v, 6)
        for label_, source, tint in [("基准", "clean", BLUE), ("干预后", "modified", TEAL)]:
            arr = m[source][name][take].astype("float64")
            order = np.sort(arr)
            values = np.r_[arr.mean(), np.quantile(arr, [0.5, 0.9, 0.99, 1.0])]
            rows.append([label_, len(arr), *map(fmt, values)])
            # Plot an exact right-continuous empirical CDF, including repeated observations.
            x, counts = np.unique(order, return_counts=True)
            y = counts.cumsum() / len(order)
            series.append((label_, np.repeat(x, 2), np.column_stack((np.r_[0.0, y[:-1]], y)).ravel(), tint))
        self.chart.set(series, self.metric_name.currentText(), "累计样本比例", yr=(0.0, 1.0), percent=True)
        populate(self.stats, rows, {0: TEAL, 2: BLUE})
        space = {"all": "全空间", "tangent": "平面内", "normal": "平面正交补"}[opt["space"]]
        self.scope.setText(
            f"{SPLITS[opt['split']]}   ·   {space}    ·   ε = {opt['epsilon']}    ·   "
            f"{opt['directions']} 个方向    ·   种子 {opt['seed']}    ·   实际平均 L₂ {num(m['base']['radius'], 6)}"
        )
        text = (
            "每条曲线给出指标不超过横坐标的样本占比。有限扰动先对每个样本的方向取均值，图像裁剪到有效范围。"
        )
        if "jacobian" not in m["clean"]:
            text += "在评估设置中可开启精确的概率雅可比测量。"
        else:
            text += "概率雅可比是 softmax 输出对预处理后输入求导的 Frobenius 范数。"
        self.desc.setText(text)
