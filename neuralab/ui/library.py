"""Run lineage, saved observations and persistent study / attempt records."""

from __future__ import annotations

import math
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
    QWidget,
)

from neuralab.config import DATASETS, SPLITS
from neuralab.stats import paired_interval

from .controls import form, operation_name, put_field
from .dialogs import RawDialog, footer, message
from .plots import Curve
from .research import METHOD_NAMES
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
    scroller,
    separator,
    spin,
    table,
)

STATUS = {
    "active": "训练中",
    "running": "运行中",
    "paused": "已暂停",
    "pending": "待运行",
    "done": "完成",
    "partial": "部分完成",
    "blocked": "前置失败",
    "failed": "失败",
    "interrupted": "已中断",
}


def clock(ts):
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S")


def condition(record):
    """Summarize the saved request without inferring missing values."""
    p = record["params"]
    sample, probe = p.get("sample") or {}, p.get("probe") or {}
    parts = [operation_name(op) for op in p.get("operations", [])]
    if p.get("ranks"):
        parts.append("k = " + ", ".join(map(str, p["ranks"])))
    if p.get("radii"):
        parts.append("ε = " + ", ".join(f"{x:g}" for x in p["radii"]))
    if p.get("other"):
        parts.append(f"对照 {p['other'][:6]} / {p.get('other_step', '末步')}")
    if p.get("units"):
        parts.append(f"{len(p['units'])} 个单元")
    if p.get("target") is not None and p.get("ref") is not None:
        parts.append(f"z[{p['target']}] − z[{p['ref']}]")
    index = sample.get("row", p.get("row", p.get("sample_row")))
    if index is not None:
        parts.append(f"行 {index}")
    if sample.get("draw"):
        parts.append(f"方向 {int(sample['draw']['index']) + 1}")
    if sample.get("delta"):
        parts.append(f"Δx {sample['delta']}")
    if sample.get("random_radius"):
        parts.append(f"半径 {sample['random_radius']}")
    if probe.get("split") in SPLITS:
        parts.append(SPLITS[probe["split"]])
    if "epsilon" in probe and "directions" in probe:
        parts.append(f"ε {probe['epsilon']:.4g} × {probe['directions']}")
    if probe.get("max_samples"):
        parts.append(f"上限 {probe['max_samples']:,}")
    return "  ·  ".join(parts) or "基准快照"


class StudyDialog(QDialog):
    def __init__(self, parent, state, layer, probe, operations=None, trace=None):
        super().__init__(parent)
        self.finished.connect(self.deleteLater)
        self.state = state
        self.layer = layer
        self.probe = probe
        self.operations = operations or []
        trace = trace or {}
        self.setWindowTitle("批量实验设计")
        self.resize(665, 710)
        l = box(True, 18, 9, self)
        self.kind = combo(
            [
                ("ranks", "降秩与续训   ·   A / B / C 分支对照"),
                ("edits", "重复当前干预   ·   续训前后与原模型配对"),
                ("interactions", "神经元交互   ·   验证集筛选与测试集复核"),
                ("subspace", "随机子空间   ·   不同自由度从头训练"),
            ]
        )
        self.title_ = QLineEdit()
        self.question = QPlainTextEdit()
        self.question.setPlaceholderText("研究假设、主要指标、控制条件与排除规则…")
        self.question.setFixedHeight(60)
        self.seeds = QLineEdit("1,2,3,4,5")
        self.data_seeds = QLineEdit()
        self.data_seeds.setPlaceholderText("留空固定当前数据。逐次重采样可填 101-105，与训练种子一一对应")
        self.levels = QLineEdit()
        self.bases = QLineEdit("13,27,41")
        self.pre = spin(1, 1_000_000, min(5000, state["step"] or 200), 50)
        self.after = spin(1, 1_000_000, 100, 25)
        self.every = spin(1, 1_000_000, 25)
        self.limit = spin(0, 1_000_000, probe.get("max_samples", 0))
        self.limit.setSpecialValueText("该划分全部样本")
        self.threshold = spin(0, 1, 0.95, 0.01, 4)
        self.top = spin(1, 2000, 5)
        self.control_seed = spin(0, 2**31 - 1, 349)
        self.units = QLineEdit("0-" + str(min(64, layer["shape"][0]) - 1))
        maximum = len(state["data"]["classes"]) - 1
        self.target = spin(0, maximum, trace.get("target", 1))
        self.ref = spin(0, maximum, trace.get("ref", 0))
        self.tf32 = QCheckBox("允许 cuDNN 使用 TF32（可能影响等价核验）")
        panel = QWidget()
        f = self.form = form(panel)
        for k, w in [
            ("实验类型", self.kind),
            ("标题", self.title_),
            ("研究记录", self.question),
            ("训练种子", self.seeds),
            ("数据种子", self.data_seeds),
            ("目标秩", self.levels),
            ("方向种子", self.bases),
            ("基准训练步数", self.pre),
            ("每分支续训步数", self.after),
            ("达标准确率", self.threshold),
            ("评估样本上限", self.limit),
            ("续训测量间隔", self.every),
            ("候选单元", self.units),
            ("每组配对数", self.top),
            ("随机对照种子", self.control_seed),
            ("目标类别", self.target),
            ("参照类别", self.ref),
            ("卷积精度", self.tf32),
        ]:
            put_field(f, k, w)
        f.setRowVisible(self.data_seeds, state["data"]["kind"] in ("moons", "spirals", "rings", "plane"))
        f.setRowVisible(
            self.tf32,
            not state["model"]["graph"] or any(a["type"] == "conv" for a in state["model"]["layers"]),
        )
        l.addWidget(scroller(panel), 1)
        self.note = hint("")
        self.control = label("", TEAL, 13, True, wrap=True)
        l.addWidget(separator())
        l.addWidget(self.control)
        l.addWidget(self.note)
        self.kind.currentIndexChanged.connect(self.update_options)
        for field in [self.levels, self.seeds, self.bases, self.units]:
            field.textChanged.connect(self.estimate)
        self.update_options()
        footer(self, l, "预览计划")

    def update_options(self):
        key = self.kind.currentData()
        rank = key == "ranks"
        basis = key == "subspace"
        repeat = key in ("ranks", "edits")
        for field, on in [
            (self.levels, rank or basis),
            (self.bases, basis),
            (self.after, repeat),
            (self.every, repeat),
            (self.threshold, basis),
        ]:
            self.form.setRowVisible(field, on)
        for field in (self.units, self.top, self.control_seed, self.target, self.ref):
            self.form.setRowVisible(field, key == "interactions")
        self.form.labelForField(self.levels).setText("目标秩" if rank else "子空间维度")
        bound = min(self.layer["matrix"]) if self.layer["matrix"] else 0
        dims = [d for d in (8, 32, 128, 256) if d <= self.state["model"]["trainable"]]
        self.levels.setText(
            ",".join(str(x) for x in [1, 2, 4, 8, 16] if x <= bound)
            if rank
            else ",".join(map(str, dims or [1]))
        )
        descriptions = {
            "ranks": (
                "降秩与敏感度",
                "各秩共享原模型续训 A。B 截断后无约束，C 双因子限秩。三者重置优化器并使用相同批次。",
            ),
            "subspace": (
                "从头训练的自由度",
                "每个训练种子复用相同初始点。同一方向种子使用正交基的前 d 列。每个训练种子另有一次全参数基准。",
            ),
            "interactions": (
                "交互量在预留样本上的稳定性",
                "每个模型按验证集平均 |I| 选出前 k 对，余下配对中随机取 k 对。测试集只用于复核，差值按独立训练汇总。",
            ),
            "edits": (
                "干预的可重复性",
                "沿用工作台上的参数干预顺序。A 保留原模型，E 应用干预。两组重置优化器，比较续训前后的配对差。",
            ),
        }
        name, explanation = descriptions[key]
        self.title_.setText(name)
        t = self.state["run"]["config"]["train"]
        self.note.setText(
            f"复用当前结构，从头训练。组内共享样本。{t['optimizer']} · lr {t['lr']:.4g} · 批量 {t['batch']} · "
            f"ε {self.probe['epsilon']} × {self.probe['directions']}\n" + explanation
        )
        self.estimate()

    def estimate(self):
        try:
            n = len(number_list(self.seeds.text()))
            key = self.kind.currentData()
            if key == "ranks":
                k = len(number_list(self.levels.text()))
                text = f"{self.layer['name']}    ·    {n} 个训练起点 + {n * (1 + 2 * k)} 个续训任务    ·    {n * k} 组配对"
            elif key == "edits":
                text = f"{len(self.operations)} 项干预   ·   {n} 个训练起点 + {2 * n} 个续训任务"
            elif key == "interactions":
                k = len(number_list(self.units.text())) or self.layer["shape"][0]
                text = f"{self.layer['name']}    ·    {n} 次训练   ·   每次在两个划分各扫描 {k} 个单元、{math.comb(k, 2):,} 个配对"
            else:
                k = len(number_list(self.levels.text()))
                q = len(number_list(self.bases.text()))
                text = f"{n} 次全参数训练 + {n * q * k} 次子空间训练   ·   {q} 个方向种子"
            self.control.setText(text)
        except ValueError:
            self.control.setText("请检查数值序列。")

    def accept(self):
        try:
            key = self.kind.currentData()
            self.params = {
                "title": self.title_.text(),
                "hypothesis": self.question.toPlainText(),
                "kind": key,
                "layer": self.layer["name"],
                "seeds": number_list(self.seeds.text(), unique=True),
                "data_seeds": number_list(self.data_seeds.text(), unique=True),
                "train_steps": self.pre.value(),
                "train": {"cudnn_tf32": self.tf32.isChecked()},
                "extra_steps": self.after.value(),
                "measure_every": self.every.value(),
                "probe": {**self.probe, "max_samples": self.limit.value()},
            }
            if key in ("ranks", "subspace"):
                self.params.update(levels=number_list(self.levels.text()))
            if key == "subspace":
                self.params.update(
                    basis_seeds=number_list(self.bases.text(), unique=True),
                    threshold=self.threshold.value(),
                )
            if key == "edits":
                if not self.operations:
                    raise ValueError("请先在工作台设置要复验的干预。")
                self.params.update(operations=self.operations)
            if key == "interactions":
                self.params.update(
                    units=number_list(self.units.text()),
                    top=self.top.value(),
                    control_seed=self.control_seed.value(),
                    target=self.target.value(),
                    ref=self.ref.value(),
                )
        except ValueError as e:
            message(self, "请检查参数", str(e))
            return
        super().accept()


class Runs(QWidget):
    opened = Signal(str, object)
    selected = Signal(object)
    note = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.state = None
        self.records = []
        self.visible_records = []
        self.observations = []
        self.drafts = {}
        l = box(True, (0, 10, 0, 0), 10, self)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("按名称、编号、数据集查找实验")
        self.include = QCheckBox("显示批量任务")
        self.open_btn = btn("加载选中实验", "folder", "soft")
        self.replay = btn("打开记录", "clock")
        self.raw = btn("实验配置", "file")
        self.annotate = btn("保存笔记", "save")
        l.addLayout(row(self.filter, self.include, self.raw, self.open_btn))
        self.runs = table(
            [
                "实验名称",
                "数据集",
                "步数",
                "验证准确率",
                "验证损失",
                "种子",
                "状态",
                "实验 ID",
                "父快照",
                "更新时间",
            ]
        )
        self.runs.setMinimumHeight(140)
        self.runs.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.runs.setColumnWidth(0, 224)
        self.runs.cellDoubleClicked.connect(lambda *_: self.open_row())
        l.addWidget(self.runs, 4)
        split = QSplitter(Qt.Orientation.Horizontal)
        recap, cl = card(12, 7, name="inner")
        self.caption = label("当前实验", TEAL, 13, True, wrap=True)
        cl.addWidget(self.caption)
        self.name = QLineEdit()
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("记录研究假设、观察到的现象和复验条件…")
        cl.addWidget(self.name)
        cl.addWidget(self.notes, 1)
        self.snapshots = combo([])
        self.jump = btn("打开快照", "clock")
        cl.addLayout(row(self.snapshots, self.jump))
        cl.addWidget(self.annotate)
        obs, ol = card(12, 7, name="inner")
        self.obs = table(["保存时间", "类型", "训练步", "层", "测量条件", "记录 ID"])
        self.obs.horizontalHeader().setStretchLastSection(False)
        self.obs.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.obs.setMinimumHeight(120)
        self.obs.cellDoubleClicked.connect(lambda *_: self.open_obs())
        ol.addLayout(row(label("当前实验的测量记录", TEXT, 14, True), None, self.replay))
        ol.addWidget(self.obs, 1)
        ol.addWidget(hint("单击选择，双击重开。测量绑定保存时的训练步、输入与参数。"))
        split.addWidget(recap)
        split.addWidget(obs)
        split.setSizes([440, 700])
        split.setChildrenCollapsible(False)
        l.addWidget(split, 5)
        self.filter.textChanged.connect(self.redraw)
        self.include.toggled.connect(self.redraw)
        self.open_btn.clicked.connect(self.open_row)
        self.replay.clicked.connect(self.open_obs)
        self.jump.clicked.connect(self.open_step)
        self.raw.clicked.connect(self.show_config)
        self.annotate.clicked.connect(
            lambda: self.note.emit(self.name.text().strip(), self.notes.toPlainText())
        )

    def show_config(self):
        if self.state:
            RawDialog(
                self,
                {
                    "实验": self.state["run"],
                    "快照": self.state["snapshots"],
                    "重放": self.state["verify"],
                    "模型": self.state["model"],
                    "数据": self.state["data"],
                    "历史": self.state["history"],
                },
                "实验记录",
            ).exec()

    def open_step(self):
        if self.state and self.snapshots.currentIndex() >= 0:
            self.opened.emit(self.state["run"]["id"], self.snapshots.currentData())

    def open_row(self):
        i = self.runs.currentRow()
        if 0 <= i < len(self.visible_records):
            self.opened.emit(self.visible_records[i]["id"], None)

    def open_obs(self):
        i = self.obs.currentRow()
        if 0 <= i < len(self.observations):
            self.selected.emit(self.observations[i])

    def set_state(self, s):
        if self.state:
            last = self.state["run"]
            draft = (self.name.text(), self.notes.toPlainText())
            if draft != (last["name"], last["note"]):
                self.drafts[last["id"]] = draft
        self.state = s
        current = s["run"]
        self.caption.setText(f"当前实验   ·   {current['id']}    /   STEP {s['step']}")
        existing = (current["name"], current["note"])
        name, note = self.drafts.pop(current["id"], existing)
        self.name.setText(name)
        self.notes.setPlainText(note)
        self.snapshots.clear()
        for ck in reversed(s["snapshots"]):
            desc = {
                "initial": "初始",
                "end": "结束",
                "pause": "暂停",
                "auto": "自动",
                "manual": "手动",
                "export": "导出",
            }
            self.snapshots.addItem(
                f"{ck['step']} 步  ·  {desc.get(ck['reason'], ck['reason'])}  ·  {ck['size'] / 1024:.1f} KiB",
                ck["step"],
            )
        self.refresh(s)

    def refresh(self, d):
        if "runs" in d:
            self.records = d["runs"]
            self.redraw()
        if "observations" in d:
            self.observations = d["observations"]
            names = {**METHOD_NAMES, "ablate": "单元消融", "inspect": "干预对照"}
            populate(
                self.obs,
                [
                    (
                        clock(r["created"]),
                        names.get(r["kind"], r["kind"]),
                        r["step"],
                        r["params"].get("layer") or "全模型",
                        condition(r),
                        r["id"],
                    )
                    for r in self.observations
                ],
                {1: TEAL},
            )
            for i in range(self.obs.rowCount()):
                item = self.obs.item(i, 4)
                item.setToolTip(item.text())
            if self.observations:
                self.obs.selectRow(0)

    def redraw(self, *_):
        query = self.filter.text().strip().casefold()
        self.visible_records = [
            r
            for r in self.records
            if (self.include.isChecked() or not r["study"])
            and query in (r["name"] + " " + r["id"] + " " + DATASETS[r["kind"]]).casefold()
        ]
        populate(
            self.runs,
            [
                (
                    r["name"],
                    DATASETS[r["kind"]],
                    r["head"],
                    pct(r["v_acc"]),
                    num(r["v_loss"]),
                    r["seed"],
                    STATUS.get(r["status"], r["status"]),
                    r["id"],
                    (r["parent"][:8] + " @" + str(r["parent_step"])) if r["parent"] else "—",
                    clock(r["updated"]),
                )
                for r in self.visible_records
            ],
            {0: TEAL, 3: BLUE},
        )
        if self.visible_records:
            current = self.state["run"]["id"] if self.state else ""
            self.runs.selectRow(
                next((j for j, v in enumerate(self.visible_records) if v["id"] == current), 0)
            )


class Studies(QWidget):
    design = Signal()
    repeat = Signal(str)
    execute = Signal(str)
    fetch = Signal(str)
    export = Signal(str)
    open_run = Signal(str, object)
    detail = Signal(object)

    def __init__(self):
        super().__init__()
        self.current = None
        l = box(True, (0, 9, 0, 0), 8, self)
        self.plans = combo([])
        self.plans.setMinimumWidth(235)
        self.run = btn("继续 / 重试", "play", "soft")
        self.recheck = btn(
            "按原条件复验",
            "reset",
            "soft",
            "原数据、种子与配置，另建计划重训。核对状态与测量数组，不计为新的独立重复。",
        )
        self.new = btn("新建批量实验", "plus", "primary")
        self.raw = btn("完整记录", "grid")
        self.out = btn("导出结果", "export")
        self.info = label("选择已保存的计划，或使用当前模型和数据来设计对照。", SUB, 13, wrap=True)
        l.addLayout(row(self.plans, None, self.run, self.recheck, self.raw, self.out, self.new))
        l.addWidget(self.info)
        self.task = table(
            [
                "分支",
                "种子",
                "秩 / 维度",
                "方向种子",
                "状态",
                "起点准确率",
                "最终准确率",
                "扰动翻转",
                "实测秩",
                "尝试",
                "数据种子",
                "复验",
                "运行 ID",
            ]
        )
        self.task.setMinimumHeight(155)
        l.addWidget(self.task, 1)
        self.open = btn("加载任务", "folder")
        self.file = combo([])
        self.file.setMinimumWidth(125)
        self.inspector = btn("逐样本数据", "grid")
        self.inspector.clicked.connect(self.show_detail)
        self.details = label("—", QUIET, 12, wrap=True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        task_info = row(self.details, self.file, self.inspector, self.open)
        task_info.setStretch(0, 1)
        l.addLayout(task_info)
        l.addWidget(separator())
        self.kind = combo(
            [("acc", "准确率"), ("flip", "翻转率"), ("loss", "交叉熵"), ("noisy_acc", "扰动后准确率")]
        )
        self.comparison = label("配对差值", TEAL, 13, True)
        self.stage = combo([("end", "续训结束"), ("start", "续训前"), ("curve", "所选任务轨迹")])
        self.complete = QCheckBox("仅完整种子")
        self.complete.setToolTip("只纳入所有目标秩的 A / B / C 都完成的训练种子")
        self.interval = QCheckBox("95% 区间")
        self.interval.setToolTip(
            "按配对训练种子有放回抽样 20,000 次，取均值的 2.5% 和 97.5% 分位数。\nPCG64 种子 61123。仅描述单个对照，重复很少时仅供探索。"
        )
        l.addLayout(row(self.comparison, None, self.complete, self.interval, self.stage, self.kind))
        self.plot = Curve()
        self.plot.discrete = True
        self.plot.setMinimumHeight(130)
        self.summary = table(["秩", "配对数", "B−A 均值", "B−A 标准差", "C−A 均值", "C−A 标准差"])
        self.summary.setMinimumWidth(395)
        foot = row(self.plot, self.summary, gap=12)
        foot.setStretch(0, 6)
        foot.setStretch(1, 5)
        l.addLayout(foot, 1)
        self.new.clicked.connect(self.design)
        self.recheck.clicked.connect(lambda: self.repeat.emit(self.current["id"]) if self.current else None)
        self.run.clicked.connect(lambda: self.execute.emit(self.current["id"]) if self.current else None)
        self.out.clicked.connect(lambda: self.export.emit(self.current["id"]) if self.current else None)
        self.open.clicked.connect(self.open_selected)
        self.task.cellDoubleClicked.connect(lambda *_: self.open_selected())
        self.task.currentCellChanged.connect(self.show_attempt)
        self.plans.activated.connect(lambda _: self.fetch.emit(self.plans.currentData()))
        self.raw.clicked.connect(
            lambda: RawDialog(self, self.current, "批量实验记录").exec() if self.current else None
        )
        self.kind.currentIndexChanged.connect(self.draw)
        self.stage.currentIndexChanged.connect(self.draw)
        self.complete.toggled.connect(self.draw)
        self.interval.toggled.connect(self.draw)
        self._enabled(False)

    def _enabled(self, yes):
        for w in (
            self.open,
            self.out,
            self.raw,
            self.run,
            self.recheck,
            self.kind,
            self.stage,
            self.complete,
            self.interval,
            self.inspector,
            self.file,
        ):
            w.setEnabled(yes)

    def refresh(self, studies):
        previous = self.plans.currentData()
        self.plans.clear()
        for study in studies:
            self.plans.addItem(
                study["title"]
                + "   /   "
                + study["id"][:6]
                + "   ·   "
                + STATUS.get(study["status"], study["status"]),
                study["id"],
            )
        self.plans.setCurrentIndex(max(0, self.plans.findData(previous)))

    def ensure(self):
        if self.plans.currentData() and (
            not self.current or self.current["id"] != self.plans.currentData()
        ):
            self.fetch.emit(self.plans.currentData())

    def show_attempt(self, i, *_):
        if not self.current or i < 0 or i >= len(self.current["tasks"]):
            return
        task = self.current["tasks"][i]
        self.file.clear()
        names = {
            "start": "起点样本",
            "end": "终点样本",
            "scan_val": "验证集配对",
            "scan_test": "测试集配对",
        }
        for k in task.get("artifacts", {}):
            self.file.addItem(names.get(k, k), k)
        self.inspector.setEnabled(self.file.count() > 0)
        self.open.setEnabled(task["status"] in ("done", "paused"))
        last = task["attempts"][-1] if task["attempts"] else {}
        err = last.get("error")
        comparison = task.get("comparison") or {}
        self.details.setText(
            err[:250]
            if err
            else f"任务 {task['id']}    ·    {task['steps']} 步    ·    "
            f"分支起点最大偏差 {num(task.get('pair_error'))}"
            + (
                f"    ·    {comparison['first']}"
                if comparison.get("first")
                else f"    ·    已核 {comparison['checked_states']} 个状态、{comparison['checked_arrays']} 份数组"
                if comparison
                else ""
            )
        )
        self.details.setToolTip(str(task["attempts"]))
        if self.stage.currentData() == "curve" and self.current.get("kind") == "ranks":
            self.draw()

    def show_detail(self):
        i = self.task.currentRow()
        if self.current and 0 <= i < len(self.current["tasks"]) and self.file.currentData():
            self.detail.emit(
                {
                    "id": self.current["id"],
                    "task": self.current["tasks"][i]["id"],
                    "label": self.file.currentData(),
                }
            )

    def open_selected(self):
        i = self.task.currentRow()
        if self.current and i >= 0:
            task = self.current["tasks"][i]
            if task["status"] in ("done", "paused"):
                self.open_run.emit(task["run"], None)

    def set_result(self, study):
        self.current = study
        self._enabled(True)
        self.run.setEnabled(study["status"] != "done")
        self.run.setVisible(study["status"] != "done")
        self.recheck.setVisible(study["status"] == "done")
        self.task.setColumnHidden(11, not study.get("reproduction_of"))
        self.plans.setCurrentIndex(self.plans.findData(study["id"]))
        source = DATASETS[study["config"]["data"]["kind"]]
        if study.get("data_seeds"):
            source += " · 逐次重采样"
        source += " · " + (
            "验证集筛选 / 测试集复核"
            if study["kind"] == "interactions"
            else SPLITS[study["probe"]["split"]]
        )
        if study.get("reproduction_of"):
            c = study.get("comparison", {})
            source += f" · 复验 {study['reproduction_of'][:8]}   |   一致 {c.get('match', 0)}/{len(study['tasks'])}   差异 {c.get('different', 0)}   缺证 {c.get('unavailable', 0)}"
        self.info.setText(
            f"{source}   ·   {study.get('layer') or '全模型'}   ·   {study['parent'][:8]}    /    "
            + (study.get("diagnostic") or study.get("hypothesis", "")[:160] or study["title"])
        )
        records = []
        for t in study["tasks"]:
            a, b = t.get("start", {}), t.get("end", {})
            records.append(
                (
                    t["mode"],
                    t["seed"],
                    t["level"] or "—",
                    t["basis"] if t["basis"] is not None else "—",
                    STATUS.get(t["status"], t["status"]),
                    pct(a.get("acc")),
                    pct(b.get("acc")),
                    pct(b.get("flip")),
                    b.get("rank", "—"),
                    len(t["attempts"]),
                    t.get("data_seed", study["config"]["data"].get("seed", "—")),
                    {"match": "一致", "different": "有差异", "unavailable": "无法核对"}.get(
                        t.get("comparison", {}).get("status"), "—"
                    ),
                    t["run"],
                )
            )
        populate(self.task, records, {0: TEAL, 6: BLUE})
        self.task.selectRow(0)
        self.kind.setVisible(study["kind"] in ("ranks", "edits"))
        self.stage.setVisible(study["kind"] == "ranks")
        self.complete.setVisible(study["kind"] == "ranks")
        self.interval.setVisible(study["kind"] == "ranks")
        if self.task.currentRow() >= 0:
            self.show_attempt(self.task.currentRow())
        self.draw()

    def draw(self, *_):
        if not self.current:
            return
        s = self.current.get("summary", {})
        if not s:
            self.plot.set([])
            self.summary.setRowCount(0)
            self.comparison.setText("尚未完成任务")
            return
        desc = f"完成 {s['success']}/{s['total']}    ·    {s['attempts']} 次尝试    ·    {s['failures']} 次失败"
        levels = s["levels"]
        xs = [d["level"] for d in levels]
        self.plot.legend = True
        key = self.current["kind"]
        self.interval.setEnabled(key == "ranks" and self.stage.currentData() != "curve")
        if key == "ranks" and self.stage.currentData() == "curve":
            i = self.task.currentRow()
            if not 0 <= i < len(self.current["tasks"]):
                self.plot.set([])
                return
            t = self.current["tasks"][i]
            k = t["level"] or self.current["levels"][0]
            tag = self.kind.currentData()
            records = [
                a
                for a in self.current["tasks"]
                if a["seed"] == t["seed"]
                and a["mode"] in ("A", "B", "C")
                and (a["level"] == k or a["mode"] == "A")
            ]
            self.comparison.setText(
                f"种子 {t['seed']}   ·   目标秩 {k}   ·   A 原模型 / B 无约束 / C 双因子"
            )
            self.complete.setEnabled(False)
            headers = ["分支", "续训步", "实际秩", "准确率", "翻转率", "损失"]
            series = []
            rows = []
            for task in records:
                mode = task["mode"]
                traj = task.get("trajectory", [])
                series.append(
                    (
                        mode,
                        [v["step"] for v in traj],
                        [v[tag] for v in traj],
                        {"A": ORANGE, "B": BLUE, "C": TEAL}[mode],
                    )
                )
                rows.extend(
                    (mode, v["step"], v["rank"], pct(v["acc"]), pct(v["flip"]), num(v["loss"]))
                    for v in traj
                )
            self.plot.set(series, "续训步", "实际测量值", percent=tag != "loss")
        elif key == "ranks":
            import numpy as np

            tag = self.kind.currentData()
            self.complete.setEnabled(True)
            selected = s["complete_seeds"] if self.complete.isChecked() else self.current["seeds"]
            self.comparison.setText(
                desc + f"    ·    完整对照 {s['matched']}/{s['expected']}    ·    种子 {len(selected)}"
            )
            bound = self.interval.isChecked()
            detail = "95% 区间" if bound else "标准差"
            headers = ["秩", "配对数", "B−A 均值", detail, "C−A 均值", detail]
            series = []
            summaries = []
            display = []
            scale = 1 if tag == "loss" else 100

            def fmt(value):
                if value is None:
                    return "—"
                return num(value, 5) if tag == "loss" else f"{value:.3f}"

            def spread(observed):
                if len(observed) < 2:
                    return "—"
                if bound:
                    lo, hi = paired_interval(tuple(observed))
                    return f"[{fmt(lo)}, {fmt(hi)}]"
                return fmt(float(np.std(observed, ddof=1)))

            for mode, col in (("B", BLUE), ("C", TEAL)):
                field = mode + ("_before_" if self.stage.currentData() == "start" else "_") + tag
                entries = [
                    {v["seed"]: v[field] * scale for v in level["differences"] if v["seed"] in selected}
                    for level in levels
                ]
                for seed in selected:
                    # Empty names are faint individual trajectories, hidden from the legend.
                    series.append(("", xs, [a.get(seed) for a in entries], col))
                values = [list(a.values()) for a in entries]
                means = [float(np.mean(a)) if a else None for a in values]
                summaries.append((mode + " − A", xs, means, col))
                display.append([(fmt(m), spread(a)) for m, a in zip(means, values)])
            self.plot.set(
                series + summaries,
                "目标秩 k",
                "配对差值 · nat" if tag == "loss" else "配对差值 · 百分点",
            )
            rows = [
                (d["level"], len(entries[i]), *display[0][i], *display[1][i]) for i, d in enumerate(levels)
            ]
        elif key == "edits":
            tag = self.kind.currentData()
            stat = s["contrast"]["end_" + tag]
            fmt = num if tag == "loss" else lambda v: pct(v, 3)
            self.comparison.setText(
                desc + f"   ·   E − A 续训后均值 {fmt(stat['mean'])}    n = {stat['n']}"
            )
            headers = ["种子", "起点差值", "续训后差值", "准确率差", "翻转率差", "损失差"]
            self.plot.set(
                [
                    ("起点", xs, [v["start_" + tag] for v in levels], ORANGE),
                    ("续训后", xs, [v["end_" + tag] for v in levels], TEAL),
                ],
                "训练种子",
                "E − A",
                percent=tag != "loss",
            )
            rows = [
                (
                    v["level"],
                    fmt(v["start_" + tag]),
                    fmt(v["end_" + tag]),
                    pct(v["end_acc"]),
                    pct(v["end_flip"]),
                    num(v["end_loss"]),
                )
                for v in levels
            ]
        elif key == "interactions":
            stat = s["contrast"]
            self.comparison.setText(
                desc + f"   ·   测试集平均 |I| 配对差 {num(stat['mean'], 6)}   ·   n = {stat['n']}"
            )
            headers = ["种子", "筛选组", "随机组", "配对差", "每组配对", "候选范围"]
            self.plot.set(
                [
                    ("筛选组", xs, [v["held_selected"] for v in levels], TEAL),
                    ("随机组", xs, [v["held_random"] for v in levels], ORANGE),
                ],
                "训练种子",
                "测试集平均 |I|",
            )
            rows = [
                (
                    v["level"],
                    num(v["held_selected"], 6),
                    num(v["held_random"], 6),
                    num(v["difference"], 6),
                    self.current["interaction"]["top"],
                    self.current["interaction"]["pairs"],
                )
                for v in levels
            ]
        else:
            self.comparison.setText(
                desc
                + f"    ·    目标 {pct(self.current['threshold'], 1)}    ·    全参数 {pct(s['full']['mean'])}"
            )
            headers = ["维度", "任务数", "完整种子", "均值", "标准差", "达标率"]
            self.plot.set(
                [
                    ("准确率", xs, [d["accuracy"]["mean"] for d in levels], BLUE),
                    ("达标率", xs, [d["success_rate"]["mean"] for d in levels], TEAL),
                ],
                "随机子空间维度",
                "按初始化汇总",
                percent=True,
            )
            rows = [
                (
                    d["level"],
                    d["trials"],
                    d["seeds"],
                    pct(d["accuracy"]["mean"]),
                    pct(d["accuracy"]["sd"]),
                    pct(d["success_rate"]["mean"]),
                )
                for d in levels
            ]
        self.summary.setHorizontalHeaderLabels(headers)
        populate(self.summary, rows, {0: TEAL})


class Library(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        l = box(True, 14, 9, self)
        self.tabs = QTabWidget()
        l.addWidget(self.tabs)
        self.runs = Runs()
        self.studies = Studies()
        self.tabs.addTab(self.runs, "实验档案")
        self.tabs.addTab(self.studies, "批量实验")
        self.tabs.currentChanged.connect(lambda i: self.studies.ensure() if i == 1 else None)

    def set_state(self, s):
        self.runs.set_state(s)
        self.studies.refresh(s["studies"])

    def refresh(self, s):
        self.runs.refresh(s)
        if "studies" in s:
            self.studies.refresh(s["studies"])
