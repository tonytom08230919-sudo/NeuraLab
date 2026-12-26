"""Local research instruments: controls, provenance and interactive views."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QLineEdit, QSizePolicy, QStackedWidget, QWidget

from neuralab.crossings import with_crossings

from .dialogs import RawDialog, message
from .directions import DirectionDialog
from .fields import SpaceView
from .neighbors import NeighborDialog
from .plots import Curve
from .response import MODES, ResponseMap, event_at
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
    combo,
    hint,
    label,
    num,
    number_list,
    pct,
    row,
    separator,
    spin,
)

METHOD_NAMES = {
    "pca": "隐藏表示 · PCA",
    "rank": "秩扫描与压缩",
    "trajectory": "参数轨迹",
    "interpolate": "模型插值",
    "surface": "损失景观",
    "effective": "局部有效维度",
    "response": "秩 × 扰动半径",
}
CAPTIONS = {
    "pca": "在基准样本上拟合主轴，按相同坐标显示干预前后表示。拖动旋转，滚轮缩放，点选查看邻近样本。",
    "rank": "每个秩均从当前训练步的基准独立截断。按验证集表现筛选候选，再到测试集复核。",
    "trajectory": "取训练历史中的实际参数，双因子先合并。同一坐标系中连接时间点，点选可返回对应训练步。",
    "interpolate": "沿 (1−t)θ当前 + tθ目标 逐点计算。浮点缓冲区线性插值，离散缓冲区选近端。可对齐顺序 MLP 的单元排列。",
    "surface": "在当前参数附近取两个固定随机正交方向。坐标 α、β 乘以参数向量范数。颜色表示交叉熵，缓冲区保持固定。",
    "effective": "按分类交叉熵的广义高斯–牛顿谱计算。对照不同 λ 与样本规模。使用列压缩时报告多次近似之间的波动。",
    "response": "列为独立截断的保留项数 k，末列为原模型。行是 L₂ 半径，自动加入零点。所有格子共用样本、方向与偏置。点击或用方向键选择。",
}


class Research(QFrame):
    request = Signal(str, object)
    chosen = Signal(int)
    open_point = Signal(str, int)
    rank_picked = Signal(int)
    event_picked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.result = None
        self.data = None
        self.record = None
        self.entry = None
        self.current_point = None
        l = box(True, 14, 8, self)
        self.method = combo(list(METHOD_NAMES.items()))
        self.method.setMinimumWidth(168)
        self.limit = spin(1, 4000, 256, 16)
        self.limit.setMaximumWidth(90)
        self.run = btn("计算", "play", "primary")
        self.raw = btn("原始数据", "grid")
        self.export = btn("", "export", "ghost", "导出当前图表")
        self.fit = btn("", "fit", "ghost", "复位三维视角")
        l.addLayout(
            row(
                self.method, None, label("样本上限", QUIET, 12), self.limit, self.run, self.raw, self.export
            )
        )
        self.pages = QStackedWidget()
        self.pages.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.pages.setFixedHeight(39)
        l.addWidget(self.pages)
        self.pool = QCheckBox("特征图空间均值")
        self.pool.setChecked(True)
        self.inputs = QCheckBox("改看输入")
        self.reference = combo([(None, "当前干预")])
        self.reference.setMaximumWidth(190)
        self.reference.setMinimumWidth(108)
        self.reference.setToolTip("跨步或跨模型比较时，用第二个快照替代当前临时干预")
        self.ref_step = spin(0, 10**7, 0)
        self.ref_step.setMaximumWidth(82)
        self.ref_step.setToolTip("第二个快照的训练步")
        self.ref_step.hide()
        self.reference.currentIndexChanged.connect(self.pca_endpoint)
        self.bases = combo([(None, "拟合主轴")])
        self.bases.setMaximumWidth(158)
        self.bases.setToolTip("选择同一实验的历史 PCA 记录后复用投影基与中心")
        self._line(self.inputs, self.pool, None, self.reference, self.ref_step, self.bases)
        self.rankset = QLineEdit("1,2,4,8,16,32,64")
        self.tol = spin(0, 100, 1.0, 0.25, 2)
        self._line(
            label("秩列表", SUB, 12),
            self.rankset,
            label("允许下降", SUB, 12),
            self.tol,
            label("pp", QUIET, 12),
        )
        self.points = spin(2, 256, 25)
        self.compare = combo([(None, "仅当前模型")])
        self._line(label("每条轨迹点数", SUB, 12), self.points, label("其他分支", SUB, 12), self.compare)
        self.other = combo([])
        self.other_step = spin(0, 10**7, 0)
        self.align = QCheckBox("单元对齐")
        self._line(label("目标", SUB, 12), self.other, label("步", SUB, 12), self.other_step, self.align)
        self.extent = spin(0.001, 3.0, 0.35, 0.05, 3)
        self.grid = spin(3, 51, 17, 2)
        self.seed = spin(0, 2**31 - 1, 17)
        self._line(
            label("半宽", SUB, 12),
            self.extent,
            label("网格", SUB, 12),
            self.grid,
            label("方向种子", SUB, 12),
            self.seed,
            None,
        )
        self.local = QCheckBox("仅当前层")
        self.merged = QCheckBox("合并双因子")
        self.merged.setChecked(True)
        self.sketch = spin(0, 4096, 0, 64)
        self.sketch.setSpecialValueText("精确谱")
        self._line(self.local, self.merged, None, label("近似列数", SUB, 12), self.sketch)
        self.grid_ranks = QLineEdit()
        self.radii = QLineEdit()
        self._line(label("秩 k", SUB, 12), self.grid_ranks, label("半径 ε", SUB, 12), self.radii)
        self.help = hint("")
        self.help.setMinimumHeight(32)
        l.addWidget(self.help)
        l.addWidget(separator())
        self.context = label("", TEAL, 12, True, False, True)
        self.context.setMinimumWidth(160)
        self.context.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.flat = QCheckBox("二维")
        self.mode = combo([("loss", "损失")])
        self.mode.setMaximumWidth(156)
        cap = row(self.context, self.mode, self.flat, self.fit)
        cap.setStretch(0, 1)
        l.addLayout(cap)
        self.stack = QStackedWidget()
        self.space = SpaceView()
        self.space.placeholder = "设置范围后点击计算"
        self.chart = Curve()
        self.chart.placeholder = "设置范围后点击计算"
        self.stack.addWidget(self.space)
        self.stack.addWidget(self.chart)
        self.response = ResponseMap()
        self.response.selected.connect(self.pick_response)
        self.stack.addWidget(self.response)
        l.addWidget(self.stack, 1)
        self.readout = label("", TEXT, 13, False, False, True)
        self.readout.setMinimumHeight(35)
        l.addWidget(self.readout)
        self.detail = label("", SUB, 12, False, False, True)
        self.detail.setMinimumHeight(32)
        l.addWidget(self.detail)
        self.next = btn("查看所选位置", "arrow", "soft")
        self.badge = label("", QUIET, 11)
        self.neighbors = btn("局部邻域", "nodes")
        self.neighbors.clicked.connect(self.local_geometry)
        self.directions = btn("方向轨迹", "chart", tip="沿同一方向查看首次翻转、恢复和每个半径的预测")
        self.directions.clicked.connect(self.inspect_direction)
        l.addLayout(row(self.badge, None, self.neighbors, self.directions, self.next))
        self.run.clicked.connect(self.compute)
        self.method.currentIndexChanged.connect(self.change_method)
        self.other.currentIndexChanged.connect(self._endpoint)
        self.flat.toggled.connect(self._rotate)
        self.fit.clicked.connect(self.space.reset)
        self.chart.selected.connect(self._point)
        self.space.selected.connect(self._point)
        self.mode.currentIndexChanged.connect(self.plot)
        self.next.clicked.connect(self.jump)
        self.raw.clicked.connect(self.raw_data)
        self.export.clicked.connect(lambda: self.stack.currentWidget().export())
        self.tol.valueChanged.connect(self.plot)
        self.change_method()

    def _line(self, *items):
        page = QWidget()
        page.setLayout(row(*items))
        self.pages.addWidget(page)

    def set_state(self, s, layer):
        self.data = s
        old = self.other.currentData()
        with QSignalBlocker(self.other), QSignalBlocker(self.compare), QSignalBlocker(self.reference):
            self.reference.clear()
            self.reference.addItem("当前干预", None)
            self.other.clear()
            self.compare.clear()
            self.other.setMinimumContentsLength(8)
            self.compare.setMinimumContentsLength(8)
            self.compare.addItem("仅当前模型", None)
            for r in sorted(s["runs"], key=lambda run: (run["id"] != s["run"]["id"], bool(run["study"]))):
                if r["dataset"] != s["run"]["dataset"]:
                    continue
                current = r["id"] == s["run"]["id"]
                name = ("当前实验" if current else r["name"][:19]) + "  / " + r["id"][:5]
                self.other.addItem(name, r["id"])
                self.reference.addItem(name, r["id"])
                if not current:
                    self.compare.addItem(name, r["id"])
            self.other.setCurrentIndex(max(0, self.other.findData(old or s["run"]["id"])))
        self._endpoint()
        self.pca_endpoint()
        self.update_bases(s["observations"])
        unit = s["run"]["config"]["probe"]["epsilon"] or 0.1
        self.radii.setText(", ".join(f"{unit * f:.5g}" for f in (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)))
        self.set_layer(layer)
        self.clear()

    def set_layer(self, layer):
        if self.entry is not None and self.entry["name"] != layer["name"]:
            self.clear()
        if layer["matrix"]:
            k = min(layer["matrix"])
            levels = [2**i for i in range(k.bit_length()) if 2**i < k] + [k]
            self.rankset.setText(", ".join(map(str, levels)))
            self.grid_ranks.setText(", ".join(map(str, sorted({*levels, min(k, 3)}))))
        else:
            self.grid_ranks.clear()
        self.entry = layer

    def set_source(self, probe, ops, sample):
        if self.result and (
            probe != getattr(self, "probe", None)
            or ops != getattr(self, "operations", None)
            or sample != getattr(self, "sample", None)
        ):
            self.clear()
        self.probe, self.operations, self.sample = probe, ops, sample

    def update_bases(self, observations):
        previous = self.bases.currentData()
        with QSignalBlocker(self.bases):
            self.bases.clear()
            self.bases.addItem("拟合主轴", None)
            for item in observations:
                if item["kind"] == "pca":
                    self.bases.addItem(
                        f"{item['params']['layer']} · {item['step']} / {item['id'][:5]}", item["id"]
                    )
            self.bases.setCurrentIndex(max(0, self.bases.findData(previous)))

    def pca_endpoint(self, *_):
        rid = self.reference.currentData()
        self.ref_step.setVisible(bool(rid))
        if self.data and rid:
            entry = next((r for r in self.data["runs"] if r["id"] == rid), None)
            if entry:
                self.ref_step.setMaximum(entry["head"])
                self.ref_step.setValue(0 if rid == self.data["run"]["id"] else entry["head"])

    def _rotate(self, toggle):
        self.space.flat = toggle
        self.space.update()

    def _endpoint(self):
        if self.data and self.other.currentData():
            record = next((r for r in self.data["runs"] if r["id"] == self.other.currentData()), None)
            if record:
                self.other_step.setMaximum(record["head"])
                self.other_step.setValue(0 if record["id"] == self.data["run"]["id"] else record["head"])

    def change_method(self, *args):
        index = self.method.currentIndex()
        self.pages.setCurrentIndex(index)
        key = self.method.currentData()
        self.help.setText(CAPTIONS[key])
        self.limit.setEnabled(key != "trajectory")
        self.limit.setValue(32 if key == "effective" else 256)
        self.clear()

    def clear(self):
        self.result = None
        self.record = None
        self.current_point = None
        self.context.setText("等待计算")
        self.detail.clear()
        self.badge.clear()
        self.readout.clear()
        self.next.hide()
        self.neighbors.hide()
        self.directions.hide()
        self.raw.setEnabled(False)
        self.export.setEnabled(False)
        self.space.set(None)
        self.chart.set([])
        self.response.set(None)
        is_spatial = self.method.currentData() in ("pca", "surface", "trajectory")
        self.stack.setCurrentIndex(
            2 if self.method.currentData() == "response" else (0 if is_spatial else 1)
        )
        self.mode.setVisible(not is_spatial)
        self.flat.setVisible(is_spatial)
        self.fit.setVisible(is_spatial)

    def compute(self):
        if not self.data or not hasattr(self, "probe"):
            return
        key = self.method.currentData()
        params = {"probe": {**self.probe, "max_samples": self.limit.value()}, "sample_row": self.sample}
        layer = self.entry["name"]
        if key == "pca":
            params.update(
                layer="input" if self.inputs.isChecked() else layer,
                pool=self.pool.isChecked(),
                operations=self.operations,
            )
            if self.reference.currentData():
                params.update(
                    other=self.reference.currentData(), other_step=self.ref_step.value(), operations=[]
                )
            if self.bases.currentData():
                params["basis_id"] = self.bases.currentData()
        elif key == "response":
            try:
                levels = number_list(self.grid_ranks.text())
                radii = [float(x) for x in self.radii.text().replace("，", " ").replace(",", " ").split()]
                if not self.entry["matrix"] or not levels or not radii:
                    raise ValueError("请选中权重层，填写秩和半径。")
            except ValueError as exc:
                message(self, "请检查扫描范围", str(exc), error=True)
                return
            params.update(layer=layer, ranks=levels, radii=radii)
        elif key == "rank":
            try:
                levels = number_list(self.rankset.text())
                if not self.entry["matrix"] or not levels:
                    raise ValueError("请指定带权重矩阵的层和有效秩列表。")
            except ValueError as exc:
                message(self, "请检查扫描范围", str(exc), error=True)
                return
            params.update(layer=layer, ranks=levels, tolerance_pp=self.tol.value())
        elif key == "trajectory":
            rid = self.compare.currentData()
            params.update(points=self.points.value(), runs=[rid] if rid else [])
        elif key == "interpolate":
            params.update(
                other=self.other.currentData(),
                other_step=self.other_step.value(),
                align=self.align.isChecked(),
            )
        elif key == "surface":
            params.update(n=self.grid.value(), extent=self.extent.value(), seed=self.seed.value())
        elif key == "effective":
            params.update(
                layer=layer if self.local.isChecked() else None,
                merged=self.merged.isChecked(),
                sketch=self.sketch.value(),
                operations=self.operations,
            )
        self.request.emit(key, params)

    def set_result(self, r, oid):
        k = r["kind"]
        if k == "response":
            r = with_crossings(r)
        self.method.setCurrentIndex(self.method.findData(k))
        self.clear()
        self.result = r
        self.record = oid
        req = r.get("request", {})
        if k == "pca":
            self.pool.setChecked(req.get("pool", True))
            self.inputs.setChecked(r.get("layer") == "input")
            self.reference.setCurrentIndex(max(0, self.reference.findData(req.get("other"))))
            self.ref_step.setValue(req.get("other_step", 0))
            self.bases.setCurrentIndex(max(0, self.bases.findData(req.get("basis_id"))))
        elif k == "response":
            self.grid_ranks.setText(", ".join(map(str, r["ranks"])))
            self.radii.setText(", ".join(f"{e:g}" for e in r["radii"]))
        elif k == "rank":
            self.rankset.setText(", ".join(map(str, req.get("ranks", [d["rank"] for d in r["rows"]]))))
            with QSignalBlocker(self.tol):
                self.tol.setValue(req.get("tolerance_pp", 1.0))
        elif k == "trajectory":
            self.points.setValue(req.get("points", 25))
            self.compare.setCurrentIndex(
                max(0, self.compare.findData(next(iter(req.get("runs", [])), None)))
            )
        elif k == "interpolate":
            self.other.setCurrentIndex(max(0, self.other.findData(r["other"])))
            self.other_step.setValue(r["other_step"])
            self.align.setChecked(req.get("align", False))
        elif k == "surface":
            self.grid.setValue(len(r["axis"]))
            self.extent.setValue(r["axis"][-1])
            self.seed.setValue(req.get("seed", 17))
        elif k == "effective":
            self.local.setChecked(bool(r.get("layer")))
            self.merged.setChecked(r["merged"])
            self.sketch.setValue(r["sketch"])
        if "probe" in r or "params" in r:
            self.limit.setValue(r.get("probe", r.get("params", {})).get("max_samples", 256) or 4000)
        self.raw.setEnabled(True)
        self.export.setEnabled(True)
        split = r.get("probe", r.get("params", {})).get("split", "")
        n = len(r.get("data_rows", r.get("rows", r.get("points", []))))
        names = {"val": "验证集", "test": "测试集", "train": "训练集"}
        desc = f"  ·  {names.get(split, split)} n={n}" if split else ""
        self.context.setText(f"{r.get('layer') or '模型'}   /   STEP {r['step']:,}{desc}")
        self.badge.setText(f"记录 {oid[:8]}    ·    {r['elapsed']:.2f} s    ·    右键导出图表")
        self.neighbors.setVisible(k == "pca" and len(r["rows"]) > 1)
        self.directions.setVisible(k == "response")
        if k in ("trajectory", "pca", "surface"):
            self.space.set(r)
            if k == "surface":
                self.readout.setText(
                    f"交叉熵范围   {num(r['loss'].min(), 5)} – {num(r['loss'].max(), 5)}    ·    "
                    f"{len(r['axis'])} × {len(r['axis'])} 个实测点"
                )
                self._point(len(r["axis"]) ** 2 // 2)
            else:
                var = r["var"][:3]
                self.readout.setText(
                    "前三个主成分的方差占比    "
                    + "   /   ".join(pct(v, 1) for v in var)
                    + f"     合计 {pct(var.sum(), 1)}    ·    参与率 {num(r['pr'])}"
                )
                self.detail.setText(
                    (
                        "实心为基准，空心为干预后。线段连接同一个样本。"
                        if r["views"] > 1
                        else "同一颜色对应同一真实类别。点选样本可查看原空间邻近点。"
                    )
                    if k == "pca"
                    else "同色折线表示同一实验分支，选中点可重放该步。"
                )
                if k == "pca":
                    target = r.get("target")
                    if target:
                        self.detail.setText(
                            f"空心为比较快照 {target['run'][:7]} / STEP {target['step']}。线段连接同一样本。"
                        )
                    if r.get("retained"):
                        self.detail.setText(
                            self.detail.text()
                            + "   三轴保留 "
                            + " / ".join(pct(a, 1) for a in r["retained"])
                        )
        else:
            modes = {
                "rank": [
                    ("acc", "准确率"),
                    ("flip", "翻转率"),
                    ("loss", "交叉熵"),
                    ("noisy_acc", "扰动后准确率"),
                    ("energy", "保留能量"),
                    ("prob_change", "概率变化"),
                    ("storage", "参数量估算"),
                    ("gap", "训练与评估差值"),
                    ("train_acc", "训练集准确率"),
                ],
                "interpolate": [("loss", "交叉熵"), ("acc", "准确率")],
                "effective": [("curve", "d_eff(λ)"), ("spectrum", "特征值谱")],
                "response": list(MODES.items()),
            }[k]
            with QSignalBlocker(self.mode):
                if k == "rank":
                    if r.get("costs"):
                        modes.extend(
                            [
                                ("measured_weights", "实际参数数"),
                                ("weight_bytes", "权重字节"),
                                ("file_bytes", "文件字节"),
                                ("latency_ms", "批推理 ms"),
                            ]
                        )
                    if "jacobian" in r["rows"][0]:
                        modes.append(("jacobian", "平均 ‖J‖F"))
                self.mode.clear()
                for key, text in modes:
                    self.mode.addItem(text, key)
            self.plot()

    def plot(self, *_):
        r = self.result
        if not r:
            return
        kind = r["kind"]
        key = self.mode.currentData()
        self.chart.discrete = True
        if kind == "response":
            self.response.set(r, key)
            self.pick_response(*self.response.cell)
        elif kind == "rank":
            rows = r["rows"]
            ranks = [x["rank"] for x in rows]
            self.chart.set(
                [("扫描值", ranks, [x.get(key) for x in rows], TEAL)],
                "保留项数 k",
                self.mode.currentText(),
                percent=key in ("acc", "flip", "energy", "noisy_acc", "gap", "train_acc"),
            )
            ok = [a for a in rows if a["acc"] >= r["base"]["acc"] - self.tol.value() / 100]
            if ok:
                best = min(ok, key=lambda a: a["storage"])
                self.readout.setText(
                    f"允许准确率下降 {self.tol.value():g} pp   ·   已测达标方案最少 {best['storage']:,} 个参数"
                    f" / {r['count']:,}   ·   k = {best['rank']}"
                )
            else:
                self.readout.setText("当前扫描没有达标的秩。")
            self.detail.setText("参数量按稠密和双因子较小者估算。点击采样点查看指标并应用到工作台。")
            if any(row.get("fallback") for row in rows):
                self.detail.setText(
                    "部分双因子分解未通过输出等价核验，相关档位按稠密模型计时。点选采样点查看。"
                )
            if key in ("measured_weights", "weight_bytes", "file_bytes", "latency_ms"):
                c = r["baseline_cost"]
                self.detail.setText(
                    f"基准 {c['weights']:,} 个参数   ·   批量 {c['batch']}    ·   {c['device']}    ·   "
                    f"中位时延 {num(c['latency_ms'], 5)} ms，预热 {c['warmup']} 次，测量 {c['repeats']} 次。"
                )
        elif kind == "interpolate":
            rows = r["points"]
            ts = [a["t"] for a in rows]
            series = [("对齐" if r["alignments"] else "原排列", ts, [a[key] for a in rows], TEAL)]
            if r["alignments"]:
                series.append(("原排列", ts, [a["raw_" + key] for a in rows], ORANGE))
            self.chart.discrete = False
            self.chart.set(series, "插值系数 t", self.mode.currentText(), percent=key == "acc")
            self.readout.setText(
                f"目标 {r['other'][:8]}   ·   第 {r['other_step']} 步     "
                f"端点损失 {num(rows[0]['loss'])} → {num(rows[-1]['loss'])}"
                + (f"   ·   对齐偏差 {r['alignment_error']:.3g}" if r["alignments"] else "")
            )
            self._point(0.5)
        elif kind == "effective":
            self.chart.discrete = False
            x = np.log10(r["lambda"])
            if key == "curve":
                lines = [("有效维度", x, r["effective"], TEAL)]
                if r["sketch"]:
                    for i, y in enumerate(r["curves"]):
                        lines.insert(0, ("", x, y, BLUE if i % 2 == 0 else PURPLE))
                self.chart.set(lines, "log₁₀ λ", "d_eff")
            else:
                self.chart.set(
                    [
                        (
                            "谱",
                            np.arange(r["eigenvalues"].shape[1]) + 1,
                            np.log10(r["eigenvalues"].mean(0).clip(min=1.0e-15)),
                            BLUE,
                        )
                    ],
                    "特征值序号",
                    "log₁₀ μ · 绘图下限 −15",
                )
            self.readout.setText(
                f"参数 {r['parameters']:,}   ·   样本秩上限 {r['bound']:,}    ·    "
                + (f"CountSketch {r['sketch']} 列 × {r['repeats']} 次" if r["sketch"] else "精确 Gram 谱")
            )
            self._point(-3 if key == "curve" else 1)

    def _point(self, value):
        r = self.result
        if not r:
            return
        key = r["kind"]
        self.current_point = value
        if key == "rank":
            data = min(r["rows"], key=lambda row: abs(row["rank"] - value))
            self.current_point = data["rank"]
            self.detail.setText(
                f"k = {data['rank']}    ·    {pct(data['acc'])} 准确率   ·    翻转 {pct(data['flip'])}"
                f"   ·    保留能量 {pct(data['energy'])}"
            )
            if "layout" in data:
                self.detail.setText(
                    self.detail.text()
                    + "   ·   "
                    + ("双因子" if data["layout"] == "factors" else "稠密")
                    + f"  {data['measured_weights']:,} 个参数   ·   {num(data['latency_ms'], 4)} ms"
                )
                if data.get("fallback"):
                    self.detail.setText(self.detail.text() + "\n" + data["fallback"])
            self.next.setText("预览此秩")
            self.next.show()
        elif key == "pca":
            i = int(value)
            dist = np.linalg.norm(r["features"][: len(r["rows"])] - r["features"][i], axis=1)
            j = i % len(r["rows"])
            dist[j] = np.inf
            idx = int(dist.argmin())
            self.detail.setText(
                f"#{str(r['ids'][j])[:18]}   ·   类别 {r['labels'][j]}   ·   "
                f"原空间最近的其他基准样本 #{str(r['ids'][idx])[:18]}   ·   距离 {num(dist[idx])}"
            )
            self.next.setText("追踪此样本")
            self.next.show()
        elif key == "trajectory":
            point = r["points"][int(value)]
            self.detail.setText(
                f"{point['name']}   ·   第 {point['step']} 步   ·   距起点 {num(r['distance'][int(value)])}"
            )
            self.next.setText("打开此步")
            self.next.show()
        elif key in ("surface", "interpolate"):
            if key == "surface":
                i = int(value)
                a, b = divmod(i, len(r["axis"]))
                detail = f"α {num(r['axis'][b])}   β {num(r['axis'][a])}   损失 {num(r['loss'][a, b], 5)}"
            else:
                i = int(np.argmin([abs(x["t"] - value) for x in r["points"]]))
                detail = f"t {r['points'][i]['t']:.3f}    损失 {num(r['points'][i]['loss'], 5)}"
            z = r["logits"][i]
            p = np.exp(z - z.max())
            self.detail.setText(
                f"{detail}    ·    行 {r['sample']} 预测 {z.argmax()}   ({pct(1 / p.sum())})"
            )
        elif key == "effective":
            if self.mode.currentData() == "curve":
                i = int(np.abs(np.log10(r["lambda"]) - value).argmin())
                self.detail.setText(
                    f"λ = {r['lambda'][i]:.4g}     d_eff = {num(r['effective'][i], 6)}"
                    + (
                        f"   ·   近似标准差 {num(r['spread'][i])}，不代表对真值的误差"
                        if r["sketch"]
                        else ""
                    )
                )
            else:
                i = int(np.clip(round(value) - 1, 0, r["eigenvalues"].shape[1] - 1))
                self.detail.setText(f"μ[{i + 1}]  =   {r['eigenvalues'][:, i].mean():.7g}")

    def pick_response(self, i, j):
        r = self.result
        if not r or r["kind"] != "response":
            return
        self.current_point = (i, j)
        s = r["summary"]
        n = int(len(r["rows"]) * r["probe"]["directions"])
        plus, minus = round(s["gained"][i, j] * n), round(s["lost"][i, j] * n)
        k = "基准" if j == r["base_index"] else f"k = {r['ranks'][j]}"
        self.readout.setText(
            f"{k}    ·    ε {r['radii'][i]:g}   /   实际均值 {num(r['actual_radii'][i].mean())}    ·    准确率 {pct(r['clean_acc'][j])}    ·    扰动后 {pct(s['noisy_acc'][i, j])}"
        )
        self.detail.setText(
            f"翻转率 {pct(s['flip'][i, -1])} → {pct(s['flip'][i, j])}   ·   {s['delta_flip'][i, j] * 100:+.3f} pp    ·    新增 {plus}   消失 {minus}   /   {n:,} 次扰动"
        )
        mode = self.mode.currentData()
        if mode in ("ever_flip", "delta_ever_flip", "returned", "first_flip"):
            self.detail.setText(
                f"累计翻转 {pct(s['ever_flip'][i, -1])} → {pct(s['ever_flip'][i, j])}   ·   "
                f"{s['delta_ever_flip'][i, j] * 100:+.3f} pp    ·    本格首次 {round(s['first_flip'][i, j] * n):,}   "
                f"已恢复 {round(s['returned'][i, j] * n):,}   /   {n:,} 对方向"
            )
        _, direction = event_at(r, i, j, mode)
        self.next.setText("追踪配对事件" if direction is not None else "预览此条件")
        self.next.show()

    def local_geometry(self):
        r = self.result
        if not r or r["kind"] != "pca":
            return
        point = self.current_point
        if point is None:
            matches = np.flatnonzero(r["rows"] == getattr(self, "sample", None))
            point = int(matches[0]) if len(matches) else 0
        dialog = NeighborDialog(self, r, int(point), self.record)
        if dialog.exec() and dialog.chosen is not None:
            self.chosen.emit(dialog.chosen)

    def inspect_direction(self):
        if not self.result or self.result["kind"] != "response" or self.current_point is None:
            return
        dialog = DirectionDialog(self, self.result, self.current_point, self.mode.currentData())
        if dialog.exec() and dialog.chosen is not None:
            i, j, idx, direction = dialog.chosen
            self.response.cell = (i, j)
            self.response.update()
            self.pick_response(i, j)
            self._emit_direction(i, j, idx, direction)

    def _emit_direction(self, i, j, idx, direction):
        r = self.result
        expected = None
        if direction is not None:
            expected = {
                "observation": self.record,
                "state": r.get("state"),
                "operations": []
                if j == r["base_index"]
                else [{"kind": "rank", "layer": r["layer"], "rank": r["ranks"][j]}],
                "clean": int(r["clean_pred"][r["base_index"], idx]),
                "perturbed": int(r["noisy_pred"][i, r["base_index"], idx, direction]),
                "edit": int(r["noisy_pred"][i, j, idx, direction]),
                "radius": float(r["actual_radii"][i, idx, direction]),
            }
        self.event_picked.emit(
            {
                "origin": [r["run"], r["step"]],
                "layer": r["layer"],
                "rank": r["ranks"][j],
                "probe": {**r["probe"], "epsilon": r["radii"][i]},
                "row": int(r["rows"][idx]),
                "direction": direction,
                "expected": expected,
            }
        )

    def jump(self):
        r = self.result
        if not r or self.current_point is None:
            return
        if r["kind"] == "response":
            i, j = self.current_point
            row, direction = event_at(r, i, j, self.mode.currentData())
            self._emit_direction(i, j, row, direction)
            return
        i = int(self.current_point)
        if r["kind"] == "trajectory":
            p = r["points"][i]
            self.open_point.emit(p["run"], p["step"])
        elif r["kind"] == "pca":
            self.chosen.emit(int(r["rows"][i % len(r["rows"])]))
        elif r["kind"] == "rank":
            self.rank_picked.emit(i)

    def raw_data(self):
        if self.result:
            RawDialog(self, self.result, "研究数据与计算定义").exec()
