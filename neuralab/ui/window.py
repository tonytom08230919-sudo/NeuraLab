"""Desktop controller. Linked views share one (run, step, input, edits) selection."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QSettings, QSignalBlocker, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QWidget,
)

from neuralab import __version__
from neuralab.config import DATA_ROOT, ROOT, default_config, guide_path, json_text, lab_root

from .anatomy import Anatomy
from .bridge import Bridge
from .controls import InterventionDeck
from .create import CreateDialog
from .dialogs import ForkDialog, ProbeDialog, RawDialog, SensitivityDialog, accepted, message
from .library import Library, StudyDialog
from .research import Research
from .theme import (
    ORANGE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    card,
    combo,
    icon,
    label,
    num,
    row,
)
from .workbench import DecisionCard, LayerRail, Metrics, Timeline

TASK = {
    "inspect": "计算配对指标",
    "bootstrap": "加载实验",
    "train": "训练中",
    "snapshot": "写入快照",
    "analysis": "执行分析",
    "create": "创建模型",
    "open": "复原训练状态",
    "study_run": "执行批量计划",
    "export": "导出数据",
    "preview_config": "核对输入与前向输出",
    "fork": "创建独立分支",
    "study_export": "导出统计结果",
    "save_view": "保存对照",
    "export_weights": "导出权重",
    "library_backup": "打包和校验实验库",
    "library_restore": "还原并核对实验库",
}

NAV = [("scope", "工作台"), ("nodes", "网络解剖"), ("cube", "几何分析"), ("flask", "实验档案")]


class Window(QMainWindow):
    def __init__(self, *, auto_start=True, settings_file=None):
        super().__init__()
        self.setWindowTitle("NeuraLab   ·   神经网络实验室")
        self.setWindowIcon(icon("logo", TEAL, 48))
        self.setMinimumSize(1150, 685)
        self.settings = QSettings(
            str(settings_file or lab_root() / "workbench.ini"), QSettings.Format.IniFormat
        )
        self.state = self.result = self.env = None
        self.layer = None
        self.probe = default_config()["probe"]
        self.operations = []
        self.sample = {}
        self.version = 0
        self.running = ""
        self.record_id = None
        self.current_analysis = None
        self.fault = None
        self.is_closing = False
        self.floating = {}
        self.committed_view = self.live_result = None
        self.worker = Bridge(self)
        self.worker.ready.connect(self.on_ready)
        self.worker.busy.connect(self.on_busy)
        self.worker.progress.connect(self.on_progress)
        self.worker.error.connect(self.error)
        self.worker.message.connect(self.status)
        self.worker.died.connect(lambda: self.reconnect.show())
        self.preview_timer = QTimer(self, interval=12, singleShot=True)
        self.preview_timer.timeout.connect(lambda: self.request_view(preview=True))
        self.full_timer = QTimer(self, interval=16, singleShot=True)
        self.full_timer.timeout.connect(self.request_view)
        self._assemble()
        self._connect()
        self._hotkeys()
        self.nav(0)
        self.on_busy(True, "boot")
        self.status("启动本机计算进程…")
        self.resize(1560, 865)
        if self.settings.contains("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        if self.settings.contains("splitter"):
            self.splitter.restoreState(self.settings.value("splitter"))
        for key, panel in (("rail", self.rail), ("deck", self.deck)):
            panel.setVisible(self.settings.value(key + "/visible", True, type=bool))
            if self.settings.value(key + "/detached", False, type=bool):
                QTimer.singleShot(0, lambda p=panel: self.toggle_float(p))
        if auto_start:
            QTimer.singleShot(0, self.worker.start)

    def _assemble(self):
        wrapper = QWidget()
        self.setCentralWidget(wrapper)
        root = box(True, 0, 0, wrapper)
        top, bar = card((17, 0, 16, 0), 9, False, "top")
        top.setFixedHeight(61)
        self.logo = QLabel()
        self.logo.setPixmap(icon("logo", TEAL, 35, 1.55).pixmap(35, 35))
        bar.addWidget(self.logo)
        bar.addWidget(label("NeuraLab", TEXT, 21, True))
        bar.addSpacing(13)
        self.nav_group = QButtonGroup(self)
        self.nav_btn = []
        for i, (glyph, caption) in enumerate(NAV):
            b = btn(caption, glyph, "nav")
            b.setCheckable(True)
            b.setFixedHeight(60)
            b.setIconSize(QSize(18, 18))
            b.setObjectName("nav")
            self.nav_group.addButton(b, i)
            self.nav_btn.append(b)
            bar.addWidget(b)
        bar.addStretch(1)
        self.runs = combo([])
        self.runs.setMinimumContentsLength(11)
        self.runs.setSizeAdjustPolicy(self.runs.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.runs.setMinimumWidth(155)
        self.runs.setMaximumWidth(295)
        self.runs.setToolTip("打开本机实验")
        bar.addWidget(self.runs, 1)
        self.export_btn = btn("导出", "export")
        self.create_btn = btn("新建实验", "plus", "primary")
        self.menu_btn = btn("", "settings", "ghost", "界面布局、快捷键和说明")
        bar.addWidget(self.export_btn)
        bar.addWidget(self.create_btn)
        bar.addWidget(self.menu_btn)
        root.addWidget(top)
        self.view_stack = QStackedWidget()
        self.view_stack.setContentsMargins(12, 11, 12, 2)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(10)
        self.splitter.setChildrenCollapsible(False)
        self.rail = LayerRail()
        self.deck = InterventionDeck()
        self.pages = QStackedWidget()
        self.work = QWidget()
        center = box(True, 0, 10, self.work)
        self.metrics = Metrics()
        self.decision = DecisionCard()
        self.time = Timeline()
        center.addWidget(self.metrics)
        center.addWidget(self.decision, 1)
        center.addWidget(self.time)
        self.anatomy = Anatomy()
        self.research = Research()
        self.library = Library()
        for page in [self.work, self.anatomy, self.research]:
            self.pages.addWidget(page)
        self.loading, waiting = card(18, 12)
        self.wait_text = label("正在启动本机计算进程…", SUB, 15, True)
        self.wait_button = btn("重新评估", "reset", "soft")
        self.wait_button.clicked.connect(lambda: self.request_view())
        self.wait_button.hide()
        waiting.addStretch()
        waiting.addWidget(self.wait_text, 0, Qt.AlignmentFlag.AlignCenter)
        waiting.addWidget(self.wait_button, 0, Qt.AlignmentFlag.AlignCenter)
        waiting.addStretch()
        self.pages.addWidget(self.loading)
        for w in [self.rail, self.pages, self.deck]:
            self.splitter.addWidget(w)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([229, 900, 315])
        self.view_stack.addWidget(self.splitter)
        self.view_stack.addWidget(self.library)
        root.addWidget(self.view_stack, 1)
        self.indicator = label("●", TEAL, 12)
        self.device = label("正在检测设备", SUB, 12)
        self.where = label("本机实验库", QUIET, 12)
        self.where.setToolTip(str(lab_root()))
        self.message = label("—", SUB, 12)
        self.message.setObjectName("status")
        self.message.setMinimumWidth(70)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress = QProgressBar()
        self.progress.setFixedSize(106, 5)
        self.progress.setTextVisible(False)
        self.abort = btn("停止", "pause", "ghost")
        self.reconnect = btn("重启进程", "reset", "ghost")
        self.reconnect.hide()
        self.explain = btn("详情", "info", "ghost")
        self.explain.hide()
        self.here = label("", QUIET, 11, False, True)
        foot = row(
            self.indicator,
            self.device,
            8,
            self.where,
            11,
            self.message,
            self.progress,
            self.explain,
            self.abort,
            self.reconnect,
            10,
            self.here,
            gap=6,
            margins=(17, 0, 14, 0),
        )
        foot.setStretch(5, 1)
        footer = QWidget()
        footer.setFixedHeight(34)
        footer.setLayout(foot)
        root.addWidget(footer)

    def _connect(self):
        self.nav_group.idClicked.connect(self.nav)
        self.abort.clicked.connect(self.cancel)
        self.reconnect.clicked.connect(self.worker.start)
        self.explain.clicked.connect(self.show_error)
        self.runs.activated.connect(lambda i: self.open(self.runs.itemData(i)))
        self.export_btn.clicked.connect(self.show_export)
        self.create_btn.clicked.connect(lambda: self.new_experiment(False))
        self.menu_btn.clicked.connect(self.menu)
        self.rail.changed.connect(self.select_layer)
        self.rail.configure.clicked.connect(lambda: self.new_experiment(True))
        self.rail.data_btn.clicked.connect(self.show_data)
        self.rail.split.activated.connect(self.switch_split)
        t = self.time
        t.seek.connect(self.seek)
        t.snap.clicked.connect(lambda: self.worker.send("snapshot", self.guard(), self.sync_record))
        t.once.clicked.connect(lambda: self.train(1))
        t.play.clicked.connect(
            lambda: self.cancel() if self.running == "train" else self.train(t.amount.value())
        )
        t.branch.clicked.connect(self.fork)
        t.info.clicked.connect(self.replay_info)
        d = self.decision
        d.plane.chosen.connect(self.select_sample)
        d.plane.dragged.connect(self.drag_sample)
        d.prev.clicked.connect(lambda: self.next_sample(-1))
        d.next.clicked.connect(lambda: self.next_sample(1))
        d.group.activated.connect(lambda _: self.next_sample(0))
        d.sensitivity.clicked.connect(self.show_sensitivity)
        d.trace.clicked.connect(lambda: self.nav(1, 1))
        for hm in d.views[:2]:
            hm.selected.connect(self.pixel)
        ctrl = self.deck
        ctrl.rankChanged.connect(self.change_rank)
        ctrl.project.clicked.connect(lambda: self.add_op({"kind": "project"}))
        ctrl.scan.clicked.connect(self.open_scan)
        ctrl.undo.clicked.connect(self.undo)
        ctrl.reset.clicked.connect(self.reset)
        ctrl.editor.apply.connect(self.add_op)
        ctrl.input.apply.connect(self.input_change)
        ctrl.probe.clicked.connect(self.probe_settings)
        ctrl.save.clicked.connect(self.save_view)
        ctrl.stack_info.clicked.connect(self.raw)
        ctrl.stack_list.activated.connect(lambda i: self.select_layer(ctrl.stack_list.itemData(i)))
        ctrl.fork.clicked.connect(self.fork)
        a = self.anatomy
        a.tensors.edit.connect(self.edit_weight)
        a.tensors.unit.connect(self.select_unit)
        a.trace.selected.connect(self.select_layer)
        a.links.edit.connect(self.edit_weight)
        a.links.source.connect(self.trace_source)
        a.links.recompute.connect(self.request_view)
        a.scan.start.connect(lambda req: self.analysis("ablate", req))
        a.scan.mask_requested.connect(self.apply_scanned_mask)
        g = self.research
        g.request.connect(self.analysis)
        g.chosen.connect(self.open_sample)
        g.open_point.connect(self.open)
        g.rank_picked.connect(self.apply_rank)
        g.event_picked.connect(self.apply_event)
        events = self.library.runs
        events.opened.connect(self.open)
        events.selected.connect(self.load_observation)
        events.note.connect(self.add_note)
        studies = self.library.studies
        studies.design.connect(self.new_study)
        studies.execute.connect(self.start_study)
        studies.repeat.connect(lambda sid: self.worker.send("study_repeat", {"id": sid}, self.review_plan))
        studies.fetch.connect(lambda sid: self.worker.send("study_get", {"id": sid}, studies.set_result))
        studies.export.connect(self.export_study)
        studies.open_run.connect(self.open)
        studies.detail.connect(
            lambda args: self.worker.send(
                "study_detail",
                args,
                lambda result: RawDialog(self, result, "任务明细 · " + args["label"]).exec(),
            )
        )

    def _hotkeys(self):
        self.shortcuts_map = {
            "Ctrl+N": lambda: self.new_experiment(False),
            "Ctrl+S": self.save_view,
            "Ctrl+Z": self.undo,
            "Ctrl+R": self.reset,
            "Ctrl+E": self.show_export,
            "F1": self.help,
            "F5": lambda: self.train(self.time.amount.value()),
            "F6": lambda: self.train(1),
            "Ctrl+K": self.raw,
            "Ctrl+1": lambda: self.nav(0),
            "Ctrl+2": lambda: self.nav(1),
            "Ctrl+3": lambda: self.nav(2),
            "Ctrl+4": lambda: self.nav(3),
        }
        for key, cb in self.shortcuts_map.items():
            QShortcut(QKeySequence(key), self, activated=cb)

    def nav(self, i, sub=None):
        self.nav_btn[i].setChecked(True)
        for idx, b in enumerate(self.nav_btn):
            b.setIcon(icon(NAV[idx][0], TEAL if idx == i else SUB))
        self.view_stack.setCurrentIndex(int(i == 3))
        if (
            i == 1
            and self.result is not None
            and self.result["layer"] == self.layer["name"]
            and self.anatomy.tensors.data is not self.result
        ):
            self.anatomy.set_result(self.result, self.layer)
        if i != 3:
            ready = self.result is not None and self.result["layer"] == self.layer["name"]
            self.pages.setCurrentIndex(i if ready else 3)
            if i == 1 and sub is not None:
                self.anatomy.tabs.setCurrentIndex(sub)
        elif sub is not None:
            self.library.tabs.setCurrentIndex(sub)
        if i == 3 and self.library.tabs.currentIndex() == 1:
            self.library.studies.ensure()

    def on_ready(self, info):
        self.env = info["env"]
        self.device.setText(self.env["gpu"] or "CPU")
        self.reconnect.hide()
        self.refresh(info)
        rid = self.settings.value("last", "")
        self.worker.send("bootstrap", {"run": rid}, self.set_state, on_error=self.boot_failed)

    def boot_failed(self, err):
        self.wait_text.setText("没有载入实验。可从顶部选择其他实验或新建模型。")
        self.error(err, "如加载自定义模型，请先检查源码。你也可以从顶部选择其他实验。")
        self.create_btn.setEnabled(True)

    def on_busy(self, busy, key):
        self.running = key if busy else ""
        moving = busy and key == "train"
        editing = self.worker.online and (
            not busy or key in ("inspect", "trace", "study_get", "list", "save_view")
        )
        active = self.state is not None
        ok = editing and active
        self.rail.setEnabled(ok)
        self.deck.setEnabled(ok)
        self.create_btn.setEnabled(editing and self.worker.online)
        self.runs.setEnabled(editing)
        self.export_btn.setEnabled(ok)
        self.research.run.setEnabled(ok and self.result is not None and key != "inspect")
        self.anatomy.scan.run.setEnabled(ok and self.result is not None and key != "inspect")
        self.library.setEnabled(ok)
        t = self.time
        can_train = (
            ok
            and self.state["step"] == self.state["head"]
            and self.state["verify"]["kind"] != "failed"
            and not self.state["run"]["config"].get("study")
        )
        for w in (t.goto, t.snap, t.end, t.slider, t.branch, t.plot, self.decision):
            w.setEnabled(ok)
        if active and self.state["verify"]["kind"] == "failed":
            for item in (t.snap, t.branch, self.deck.fork):
                item.setEnabled(False)
        elif active:
            self.deck.fork.setEnabled(ok)
        t.play.setEnabled(can_train or moving)
        t.once.setEnabled(can_train)
        t.play.setText("暂停训练" if moving else "继续训练")
        t.play.setIcon(icon("pause" if moving else "play", "#09261f", 17))
        t.play.setToolTip("回到最新步或从此处创建新分支" if not can_train and not moving else "F5")
        self.abort.setVisible(
            busy
            and key
            in (
                "analysis",
                "train",
                "study_run",
                "inspect",
                "bootstrap",
                "library_backup",
                "library_restore",
            )
        )
        self.progress.setVisible(busy)
        if busy:
            self.progress.setRange(0, 0)
            if key in TASK:
                self.status(TASK[key] + "…", clear_error=False)

    def on_progress(self, ev, data):
        if ev == "live":
            self.live_result = data
            self.here.setText(f"{data['run'][:8]}   /   STEP {data['step']:,}")
            if self.nav_group.checkedId() == 0:
                self.pages.setCurrentIndex(0)
            self.metrics.set_result(data["metrics"])
            self.decision.set_result(data)
            self.rail.set_trace(data["trace"])
            self.deck.set_result(data)
            return
        if ev == "steps":
            self.time.live(data["records"])
        if data.get("total"):
            p = data["done"] / data["total"]
            self.progress.setRange(0, 1000)
            self.progress.setValue(round(p * 1000))
            self.status(
                f"{TASK.get(self.running, '计算')}    {p:.1%}    ·    {data['done']:.0f} / {data['total']:,}",
                clear_error=False,
            )

    def cancel(self):
        self.worker.cancel()
        self.status("正在停止，保留已完成的训练记录…")

    def status(self, msg, *, bad=False, clear_error=True):
        self.message.setText(str(msg).replace("\n", "  "))
        self.message.setToolTip(str(msg))
        self.message.setStyleSheet(f"color:{ORANGE if bad else SUB};")
        if clear_error:
            self.explain.hide()
            self.fault = None

    def error(self, msg, trace=""):
        self.fault = (str(msg), str(trace))
        self.status(msg, bad=True, clear_error=False)
        self.explain.show()
        log = lab_root() / "logs" / "desktop.log"
        log.parent.mkdir(exist_ok=True, parents=True)
        with log.open("a", encoding="utf8") as fp:
            fp.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}   {msg}\n{trace}\n")

    def show_error(self):
        if self.fault:
            message(self, "操作未完成", *self.fault, error=True)

    def guard(self):
        return {"expect": [self.state["run"]["id"], self.state["step"]]} if self.state else {}

    def refresh(self, listing):
        if "observations" in listing and self.state is not None:
            self.state["observations"] = listing["observations"]
            self.research.update_bases(listing["observations"])
        if "runs" in listing:
            rid = self.state["run"]["id"] if self.state else None
            with QSignalBlocker(self.runs):
                self.runs.clear()
                for r in listing["runs"]:
                    if not r["study"] or r["id"] == rid:
                        self.runs.addItem(r["name"] + "   ·   " + r["id"][:5], r["id"])
                self.runs.setCurrentIndex(max(0, self.runs.findData(rid)))
        self.library.refresh(listing)

    def set_state(self, s, *, after=None, preserve=False):
        same = self.state is not None and s["run"]["id"] == self.state["run"]["id"]
        self.preview_timer.stop()
        self.full_timer.stop()
        self.version += 1
        self.state = s
        self.result = None
        self.committed_view = self.live_result = None
        self.wait_text.setText(f"正在载入第 {s['step']:,} 步的测量…")
        self.wait_button.hide()
        self.pages.setCurrentWidget(self.loading)
        self.current_analysis = None
        self.record_id = None
        self.operations = []
        self.sample = self.sample if same and preserve else {}
        run = s["run"]
        if not same:
            self.decision.group.setCurrentIndex(0)
            self.probe = copy.deepcopy(run["config"]["probe"])
            self.time.amount.setValue(
                max(1, run["config"]["train"]["steps"] - s["step"])
                if s["step"] < run["config"]["train"]["steps"]
                else 100
            )
        self.settings.setValue("last", run["id"])
        self.refresh(s)
        self.library.set_state(s)
        self.device.setText(
            (run["env"]["gpu"].replace("NVIDIA GeForce ", "") + "   ·   CUDA " + str(run["env"]["cuda"]))
            if str(s["device"]).startswith("cuda")
            else "CPU"
        )
        self.here.setText(f"{run['id'][:8]}   /   STEP {s['step']:,}")
        self.device.setToolTip(
            "矩阵乘法 FP32  ·  cuDNN 卷积 " + ("允许 TF32" if run["env"].get("cudnn_tf32") else "FP32")
        )
        self.rail.split.setCurrentIndex(self.rail.split.findData(self.probe["split"]))
        layers = s["model"]["layers"]
        main = max(layers, key=lambda l: min(l["matrix"] or [0]))
        old = self.layer["name"] if self.layer and same else ""
        self.layer = next((x for x in layers if x["name"] == old), main)
        self.rail.set_state(s, self.layer["name"])
        self.deck.input.configure(s["data"])
        self.deck.select(self.layer, self.operations)
        self.deck.update_ops(self.operations)
        self.deck.tabs.setCurrentIndex(0 if self.layer["matrix"] else 1)
        self.time.set_state(s)
        self.research.set_state(s, self.layer)
        if after:
            after()
        else:
            self.request_view()

    def sync_record(self, s):
        self.state = s
        self.library.set_state(s)
        self.refresh(s)
        self.time.set_state(s)
        self.status("已保存在本机实验库")

    def _request(self, preview=False):
        return {
            "layer": self.layer["name"],
            "operations": copy.deepcopy(self.operations),
            "probe": dict(self.probe),
            "sample": copy.deepcopy(self.sample),
            "preview": bool(preview),
        }

    def request_view(self, preview=False):
        if self.state is None or self.is_closing:
            return
        self.preview_timer.stop()
        self.full_timer.stop()
        self.version += 1
        rev = self.version
        request = self._request(preview)
        if self.result is None or self.result["layer"] != self.layer["name"]:
            self.wait_text.setText(f"正在计算 {self.layer['name']} 层的配对指标…")
            self.wait_button.hide()
            self.pages.setCurrentWidget(self.loading)

        def receive(data):
            if rev == self.version:
                self.render_observation(data)

        def rollback():
            if rev != self.version:
                return
            previous = self.committed_view or self.result
            if previous and [previous["run"], previous["step"]] == self.guard()["expect"]:
                req = previous["request"]
                self.operations = copy.deepcopy(req.get("operations", []))
                self.sample = copy.deepcopy(req.get("sample", {})) or {"row": previous["trace"]["row"]}
                self.probe = dict(req.get("probe", self.probe))
                self.rail.split.setCurrentIndex(self.rail.split.findData(self.probe["split"]))
                self.rail.set_split_count(self.state)
                self.set_layer_ui(req["layer"])
                self.render_observation(previous)
            else:
                self.wait_text.setText("尚未取得测量结果。可调整扰动设置后再试。")
                self.wait_button.show()

        def failed(err):
            if rev != self.version:
                return
            rollback()
            self.error(err, "该次干预未应用。可调整参数后重新计算。")

        self.worker.send(
            "inspect",
            {"request": request, **self.guard()},
            receive,
            group="inspect",
            on_error=failed,
            on_cancel=rollback,
        )

    def render_observation(self, res):
        if (
            not self.state
            or [res["run"], res["step"]] != self.guard()["expect"]
            or res["layer"] != self.layer["name"]
        ):
            return
        self.result = res
        if not res["preview"]:
            self.committed_view = res
        if self.pages.currentWidget() is self.loading:
            self.pages.setCurrentIndex(min(self.nav_group.checkedId(), 2))
        trace = res["trace"]
        self.sample.setdefault("row", trace["row"])
        self.metrics.set_result(res["metrics"])
        self.decision.set_result(res)
        self.rail.set_trace(trace)
        if not self.state["model"]["graph"]:
            latest = self.rail.entry(res["layer"])
            if latest and latest["shape"] != self.layer["shape"]:
                self.layer = latest
                self.deck.layer = latest
                self.research.entry = latest
        self.deck.set_result(res)
        self.deck.update_ops(self.operations)
        if self.pages.currentWidget() is self.anatomy:
            self.anatomy.set_result(res, self.layer)
        self.research.set_source(dict(self.probe), copy.deepcopy(self.operations), trace["row"])
        m = res["metrics"]
        if self.state["verify"]["kind"] == "failed":
            self.error("此训练步的重放校验失败，已禁用续训与分支。", json_text(self.state["verify"], True))
        elif trace.get("event_check", {}).get("matched") is False:
            self.status(
                "单样本复算与扫描记录不一致，请在原始数据中核对 trace.event_check。可能存在批次精度差异或随机操作。",
                bad=True,
            )
        else:
            desc = (
                "快速预览"
                if res["preview"]
                else ("完整评估" if res["total"] == m["base"]["n"] else "子集评估")
            )
            self.status(
                f"{desc}   ·   {m['base']['n']:,} 个样本    /    {m['changed']:,} 个改判"
                f"    ·    Δx = {num(trace['input_delta'])}    ·    {len(self.operations)} 项干预"
                + ("    ·    方向复核通过" if trace.get("event_check", {}).get("matched") else "")
            )

    def set_layer_ui(self, name):
        entry = self.rail.entry(name)
        if not entry:
            return False
        self.layer = entry
        self.rail.net.selected = name
        self.rail.net.update()
        self.deck.select(entry, self.operations)
        self.research.set_layer(entry)
        return True

    def select_layer(self, name):
        if self.state and name and self.set_layer_ui(name):
            if self.layer["matrix"] and self.deck.tabs.currentIndex() == 1:
                self.deck.tabs.setCurrentIndex(0)
            self.request_view()

    def change_rank(self, k, preview):
        if not self.state or not self.layer["matrix"] or self.running in ("train", "open"):
            return
        name = self.layer["name"]
        if (
            self.operations
            and self.operations[-1]["kind"] == "rank"
            and self.operations[-1]["layer"] == name
        ):
            self.operations.pop()
        if k < min(self.layer["matrix"]):
            self.operations.append({"kind": "rank", "layer": name, "rank": int(k)})
        self.deck.update_ops(self.operations)
        self.version += 1
        self.full_timer.stop()
        if preview:
            if not self.preview_timer.isActive():
                self.preview_timer.start()
        else:
            self.preview_timer.stop()
            self.full_timer.start()

    def add_op(self, op):
        if not self.state:
            return
        self.operations.append({"layer": self.layer["name"], **op})
        self.deck.update_ops(self.operations)
        self.request_view()

    def undo(self):
        if self.operations:
            self.operations.pop()
            self.deck.update_ops(self.operations)
            self.request_view()

    def reset(self):
        if not self.state:
            return
        self.operations.clear()
        self.sample = {"row": self.sample["row"]} if "row" in self.sample else {}
        self.deck.select(self.layer, self.operations)
        self.deck.update_ops([])
        self.deck.input.delta.setValue(0.0)
        self.deck.input.radius.setValue(0.0)
        self.deck.input.top.setValue(-1)
        self.deck.input.other.setValue(-1)
        self.request_view()

    def select_sample(self, index):
        self.sample = {
            "row": int(index),
            **{k: self.sample[k] for k in ("target", "ref") if k in self.sample},
        }
        self.deck.input.delta.setValue(0.0)
        self.deck.input.radius.setValue(0.0)
        self.request_view()

    def drag_sample(self, index, a, b):
        self.sample = {
            "row": int(index),
            "plane_delta": [a, b],
            **{k: self.sample[k] for k in ("target", "ref") if k in self.sample},
        }
        self.request_view()

    def open_sample(self, index):
        self.nav(1, 1)
        self.select_sample(index)

    def next_sample(self, delta):
        if self.result is None:
            return
        key = self.decision.group.currentData()
        m = self.result["metrics"]
        rows = m["rows"]
        direction = None
        if key == "all":
            indices = np.arange(len(rows))
        elif key == "changed":
            indices = np.flatnonzero(m["clean"]["pred"] != m["modified"]["pred"])
        elif key == "wrong":
            indices = np.flatnonzero(~m["modified"]["correct"])
        else:
            indices, direction = np.nonzero(m[key]["flips"])
        if not len(indices):
            self.status("当前分组没有符合条件的样本，可调整扰动半径或干预。")
            return
        match = rows[indices] == self.sample.get("row", -1)
        if direction is not None:
            match &= direction == self.sample.get("draw", {}).get("index", -1)
        anchors = np.flatnonzero(match)
        i = (int(anchors[0]) + delta) % len(indices) if len(anchors) and delta else 0
        row = int(rows[indices[i]])
        if direction is None:
            self.select_sample(row)
        else:
            self.sample = {
                "row": row,
                "draw": {"params": dict(m["params"]), "index": int(direction[i])},
                **{k: self.sample[k] for k in ("target", "ref") if k in self.sample},
            }
            self.request_view()

    def show_sensitivity(self):
        if self.result is not None:
            dlg = SensitivityDialog(self, self.result["metrics"])
            if accepted(dlg):
                self.probe_settings()

    def input_change(self, sample):
        if (
            "target" in sample
            and self.deck.input.keep.isChecked()
            and sample["row"] == self.sample.get("row")
        ):
            for part in ("draw", "plane_delta"):
                if part in self.sample:
                    sample[part] = copy.deepcopy(self.sample[part])
        self.sample = sample
        self.request_view()

    def pixel(self, i, j):
        shape = self.state["data"]["shape"]
        if len(shape) != 3:
            return
        self.deck.tabs.setCurrentIndex(2)
        channel = max(0, self.decision.channel.currentData() or 0)
        self.deck.input.feature.setValue(int((channel * shape[-2] + i) * shape[-1] + j))
        self.deck.input.delta.setFocus()
        self.deck.input.delta.selectAll()

    def switch_split(self, *_):
        self.decision.group.setCurrentIndex(0)
        self.probe["split"] = self.rail.split.currentData()
        self.sample = {}
        self.rail.set_split_count(self.state)
        self.request_view()

    def probe_settings(self):
        if not self.state:
            return
        dlg = ProbeDialog(self, self.probe, self.state["data"])
        dlg.finished.connect(dlg.deleteLater)
        if accepted(dlg):
            selected = dlg.values()
            if selected["split"] != self.probe["split"]:
                self.sample = {}
            self.sample.pop("draw", None)
            self.decision.group.setCurrentIndex(0)
            self.probe = selected
            self.rail.split.setCurrentIndex(self.rail.split.findData(selected["split"]))
            self.rail.set_split_count(self.state)
            self.request_view()

    def trace_source(self, name):
        entry = self.rail.entry(name)
        if entry and not entry["matrix"]:
            self.anatomy.tabs.setCurrentIndex(0)
            self.anatomy.tensors.var.setCurrentIndex(1)
        self.select_layer(name)

    def edit_weight(self, i, j, value):
        self.deck.tabs.setCurrentIndex(1)
        self.deck.editor.set_cell(i, j, value)

    def select_unit(self, unit):
        self.deck.tabs.setCurrentIndex(1)
        self.deck.editor.kind.setCurrentIndex(0)
        self.deck.editor.indices.setText(str(unit))

    def raw(self):
        measured = self.live_result if self.running == "train" else self.result
        if measured:
            RawDialog(self, measured, prefer="metrics.modified.prob").exec()

    def replay_info(self):
        if self.state:
            s = self.state
            RawDialog(
                self,
                {
                    "训练步": s["step"],
                    "复原依据": s["verify"],
                    "快照记录": s["snapshots"],
                    "参数更新历史": s["history"],
                    "运行环境": s["run"]["env"],
                },
                "重放与校验",
            ).exec()

    def show_data(self):
        if self.state:
            self.worker.send(
                "dataset", self.guard(), lambda r: RawDialog(self, r, "样本、标签与数据划分", "x").exec()
            )

    def save_view(self):
        if not self.state or self.running in ("open", "train", "study_run"):
            return

        def saved(r):
            self.refresh(r)
            self.record_id = r["id"]
            self.status("已保存干预对照   ·   " + r["id"] + "   ·   可在实验档案中重开")

        self.worker.send("save_view", {"request": self._request(), **self.guard()}, saved)

    def new_experiment(self, duplicate=False):
        if not self.worker.online or self.running in ("train", "study_run"):
            return
        cfg = self.state["run"]["config"] if self.state and duplicate else None
        d = CreateDialog(self, self.worker, cfg)
        if not accepted(d):
            d.deleteLater()
            return
        config = d.config
        steps = config["train"]["steps"] if d.auto.isChecked() else 0

        def made(state):
            d.deleteLater()
            self.nav(0)
            self.set_state(state, after=(lambda: self.train(steps)) if steps else None)

        def failed(msg):
            self.error(msg)
            message(self, "新建实验失败", msg, error=True)
            self.on_busy(False, "")
            if accepted(d):
                fresh = d.config
                train_now = d.auto.isChecked()
                self.nav(0)
                self.worker.send(
                    "create",
                    {"config": fresh},
                    lambda s: self.set_state(
                        s,
                        after=(lambda: self.train(fresh["train"]["steps"])) if train_now else None,
                    ),
                )

            d.deleteLater()

        self.worker.send("create", {"config": config}, made, on_error=failed)

    def open(self, run, step=None, after=None):
        if not run or self.running in ("train", "study_run"):
            return
        self.version += 1
        self.preview_timer.stop()
        self.full_timer.stop()

        def opened(state):
            self.nav(0)
            self.set_state(state, preserve=True, after=after)

        self.worker.send("open", {"run": run, "step": step}, opened, group="open")

    def seek(self, step):
        if self.state and step != self.state["step"] and self.running not in ("open", "train", "study_run"):
            self.open(self.state["run"]["id"], int(step))

    def train(self, n):
        if self.state is None or self.running in ("train", "study_run", "open"):
            return
        if self.state["step"] != self.state["head"] or self.state["run"]["config"].get("study"):
            self.fork()
            return
        if self.operations:
            confirm = QMessageBox(self)
            confirm.finished.connect(confirm.deleteLater)
            confirm.setWindowTitle("选择续训起点")
            confirm.setText("当前有未应用到基准的干预。")
            confirm.setInformativeText("可把参数修改保存在新分支，或清除预览并继续原训练。")
            fork = confirm.addButton("创建分支", QMessageBox.ButtonRole.AcceptRole)
            orig = confirm.addButton("继续原训练", QMessageBox.ButtonRole.ActionRole)
            confirm.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            confirm.exec()
            if confirm.clickedButton() == fork:
                self.fork()
                return
            if confirm.clickedButton() != orig:
                return
            self.operations = []
        self.preview_timer.stop()
        self.full_timer.stop()
        self.version += 1
        self.nav(0)
        self.worker.send(
            "train",
            {"steps": int(n), "live": self._request(True), **self.guard()},
            lambda state: self.set_state(state, preserve=True),
            on_error=self.training_error,
        )

    def training_error(self, reason):
        self.error(reason)
        if "deterministic" in reason:
            reason += "\n当前算子不支持确定性训练。可更换算子或显式调整训练设置，重放结果仍会进行校验。"
        message(self, "训练已停止", reason, error=True)
        if self.state:
            self.worker.send("open", {"run": self.state["run"]["id"]}, self.set_state)

    def fork(self):
        if not self.state:
            return
        dlg = ForkDialog(self, self.state, self.layer, self.operations, self.deck.k.value())
        dlg.finished.connect(dlg.deleteLater)
        if accepted(dlg):
            f = dlg.values()
            train_now = dlg.train_now.isChecked()

            def forked(state):
                self.nav(0)
                self.set_state(
                    state,
                    after=(lambda: self.train(f["training"]["steps"])) if train_now else None,
                )

            self.worker.send("fork", {"fork": f, **self.guard()}, forked)

    def add_note(self, name, note):
        if name:
            self.worker.send("note", {"name": name, "note": note, **self.guard()}, self.sync_record)

    def load_observation(self, meta):
        def restore():
            r = meta["params"]
            if r.get("layer") and r["layer"] != "input" and not self.set_layer_ui(r["layer"]):
                self.error("此记录的观测位置无法定位。")
                return
            self.probe = {**self.state["run"]["config"]["probe"], **r.get("probe", {})}
            self.rail.split.setCurrentIndex(self.rail.split.findData(self.probe["split"]))
            self.rail.set_split_count(self.state)
            self.operations = copy.deepcopy(r.get("operations", []))
            self.sample = copy.deepcopy(r.get("sample", {}))
            for key in ("target", "ref"):
                if key in r:
                    self.sample[key] = r[key]
            row = r.get("row", r.get("sample_row"))
            if row is not None:
                self.sample["row"] = row

            def received(value):
                if meta["kind"] == "inspect":
                    self.sample = {"row": value["trace"]["row"], **self.sample}
                    self.render_observation(value)
                    self.record_id = meta["id"]
                    self.nav(0)
                    self.status("已载入保存的原始对照数据   ·   " + meta["id"])
                else:
                    self.show_analysis(value, meta["id"])

            if meta["kind"] != "inspect":
                self.request_view()
            self.worker.send("load_observation", {"id": meta["id"]}, received)

        self.open(meta["run"], meta["step"], restore)

    def open_scan(self):
        self.nav(2)
        self.research.method.setCurrentIndex(self.research.method.findData("rank"))

    def apply_event(self, event):
        if event["origin"] != self.guard()["expect"] or not self.set_layer_ui(event["layer"]):
            self.error("来源快照或权重层已经改变，请重开测量记录。")
            return
        self.operations = []
        self.sample = {"row": event["row"]}
        self.probe = dict(event["probe"])
        if event["direction"] is not None:
            self.sample["draw"] = {
                "index": event["direction"],
                "params": dict(self.probe),
                "expected": event.get("expected"),
            }
        self.decision.group.setCurrentIndex(0)
        self.rail.split.setCurrentIndex(self.rail.split.findData(self.probe["split"]))
        self.rail.set_split_count(self.state)
        self.nav(0)
        self.deck.tabs.setCurrentIndex(0)
        self.deck.set_rank(event["rank"])

    def apply_rank(self, k):
        if self.research.result:
            self.set_layer_ui(self.research.result["layer"])
            self.operations = []
            self.nav(0)
            self.deck.tabs.setCurrentIndex(0)
            self.deck.set_rank(k)

    def apply_scanned_mask(self, indices):
        scan = self.anatomy.scan.result
        if not scan or [scan["run"], scan["step"]] != self.guard()["expect"]:
            return
        self.operations = [{"kind": "mask", "indices": list(indices), "layer": scan["layer"]}]
        self.sample = {"row": int(scan["rows"][0]), "target": scan["target"], "ref": scan["ref"]}
        self.probe = dict(scan["probe"])
        self.set_layer_ui(scan["layer"])
        self.nav(1, 1)
        self.request_view()

    def analysis(self, kind, params):
        if not self.state or self.running in ("analysis", "train", "study_run"):
            return
        revision = self.version

        def done(data):
            self.refresh(data)
            if self.version == revision:
                self.show_analysis(data["result"], data["id"])
            else:
                self.status("旧选择的分析结果已保存在实验档案。")

        self.worker.send("analysis", {"method": kind, "request": params, **self.guard()}, done)

    def show_analysis(self, r, oid):
        if [r["run"], r["step"]] != self.guard()["expect"]:
            self.status("分析已保存到原实验。")
            return
        self.current_analysis = r
        self.record_id = oid
        if r["kind"] == "ablate":
            self.nav(1, 2)
            self.anatomy.scan.set_result(r)
        else:
            self.nav(2)
            self.research.set_result(r, oid)
        self.status(f"已保存计算结果    ·    {oid}    ·    {r['elapsed']:.3f} s")

    def new_study(self):
        if not self.state:
            return
        d = StudyDialog(
            self,
            self.state,
            self.layer,
            self.probe,
            self.operations,
            self.result["trace"] if self.result else {},
        )
        if not accepted(d):
            return

        self.worker.send("study_plan", {"request": d.params, **self.guard()}, self.review_plan)

    def review_plan(self, plan):
        e = plan["estimate"]
        q = QMessageBox(self)
        q.finished.connect(q.deleteLater)
        q.setWindowTitle("检查批量任务")
        q.setText(plan["title"])
        note = ""
        if plan.get("reproduction_of"):
            note = f"原计划 {plan['reproduction_of']}。使用原数据、种子和条件重训，另存分支并逐项核对。此操作不增加独立重复数。\n\n"
        q.setInformativeText(
            note + f"计划 {e['tasks']:,} 项任务，共 {e['total_steps']:,} 次参数更新。\n"
            f"每个基准模型 FP32 权重约 {e['weights_fp32_bytes'] / 1024**2:.2f} MiB。\n"
            f"显式方向基共约 {e['basis_bytes'] / 1024**2:.2f} MiB。\n"
            f"检查点粗估 {e['checkpoint_bytes'] / 1024**2:.1f} MiB，配对矩阵约 {e['scan_bytes'] / 1024**2:.1f} MiB。\n\n"
            "逐样本文件另占空间。运行时可以暂停，随后从实验档案继续。"
        )
        q.setDetailedText(json_text(plan, True))
        run = q.addButton("开始计算", QMessageBox.ButtonRole.AcceptRole)
        q.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        q.exec()
        if q.clickedButton() == run:
            self.start_study(plan["id"])

    def start_study(self, sid):
        def done(d):
            self.refresh(d)
            self.library.studies.set_result(d["study"])
            self.nav(3, 1)
            self.status("已保存批量任务和逐次记录   ·   " + sid)

        self.worker.send("study_run", {"id": sid}, done)

    def export_study(self, sid):
        path = QFileDialog.getExistingDirectory(self, "保存批量记录到新子目录", str(lab_root() / "exports"))
        if path:
            self.worker.send("study_export", {"id": sid, "root": path}, self.exported)

    def show_export(self):
        if not self.state:
            return
        menu = QMenu(self)
        menu.addAction("实验与对照数据（含完整样本）", lambda: self.export_run(True))
        menu.addAction("实验与对照数据（不附样本快照）", lambda: self.export_run(False))
        if self.record_id:
            menu.addAction(
                "最近一次研究结果   ·   " + self.record_id[:8],
                lambda: self.export_run(False, self.record_id),
            )
            menu.addAction(
                "最近一次研究结果（含样本和训练状态）   ·   " + self.record_id[:8],
                lambda: self.export_run(True, self.record_id),
            )
        menu.addSeparator()
        menu.addAction("另存当前预览模型权重", self.export_weights)
        menu.addAction("原始数据与计算定义", self.raw)
        menu.addAction(
            "打开导出目录",
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(lab_root() / "exports"))),
        )
        menu.exec(self.export_btn.mapToGlobal(self.export_btn.rect().bottomLeft()))
        menu.deleteLater()

    def export_run(self, data, oid=None):
        out = QFileDialog.getExistingDirectory(self, "保存到新子目录", str(lab_root() / "exports"))
        if out:
            self.worker.send(
                "export",
                {"root": out, "data": data, "id": oid, "request": self._request(), **self.guard()},
                self.exported,
            )

    def export_weights(self):
        out = QFileDialog.getExistingDirectory(self, "导出模型到新子目录", str(lab_root() / "exports"))
        if out:
            self.worker.send(
                "export_weights",
                {"root": out, "operations": self.operations, **self.guard()},
                self.exported,
            )

    def exported(self, path):
        self.status("本机导出完成   ·   " + path)
        message(self, "导出完成", f"文件已保存到\n{path}")

    def archive_library(self, restore=False):
        from neuralab.backup import default_name

        args = {}
        if restore:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择受信任的 NeuraLab 实验库备份",
                str(DATA_ROOT / "backups"),
                "NeuraLab 实验库 (*.zip)",
            )
            if not path:
                return
            args["archive"] = path
        dest = QFileDialog.getExistingDirectory(
            self,
            "还原到所选位置的新子目录" if restore else "备份所有实验、模型及冻结样本到新 ZIP 文件",
            str(DATA_ROOT),
        )
        if not dest:
            return
        args["dest"] = str(Path(dest) / (default_name() + ("" if restore else ".zip")))
        if Path(dest).resolve().is_relative_to(lab_root()):
            message(self, "请选择其他目录", "备份或还原位置需在当前实验库以外。", error=True)
            return
        self.worker.send("library_restore" if restore else "library_backup", args, self.archived)

    def archived(self, data):
        c = data["counts"]
        details = f"{c['runs']:,} 条运行   ·   {c['snapshots']:,} 个快照   ·   {c['studies']:,} 个批量计划\n已校验 {data['files']:,} 个文件。"
        if "sha256" in data:
            message(
                self,
                "实验库备份完成",
                f"{details}\n{data['bytes'] / 2**20:,.2f} MiB\n{data['path']}\n\n请另存自定义模型源码、外部依赖和已导出报告。",
                "SHA-256\n" + data["sha256"],
            )
        else:
            message(
                self,
                "已还原至独立实验库",
                f"{details}\n{data['path']}\n\n可从设置菜单用「打开其他实验库」选择这个目录。当前实验库保持不变。",
            )
        self.status("实验库校验通过  ·  " + data["path"])

    def open_library(self):
        directory = QFileDialog.getExistingDirectory(self, "选择可信的实验库目录", str(DATA_ROOT))
        if not directory:
            return
        root = Path(directory).resolve()
        if root == lab_root() or not (root / "lab.sqlite3").is_file():
            message(self, "未切换实验库", "请选择含 lab.sqlite3 的其他实验库目录。")
            return
        ok, _ = QProcess.startDetached(
            sys.executable, ["-X", "utf8", "-m", "neuralab", "--home", str(root)], str(ROOT)
        )
        if not ok:
            message(self, "打开失败", "未能启动新工作台。", error=True)

    def menu(self):
        menu = QMenu(self)
        menu.addAction("从完整导出目录恢复实验…", self.restore_bundle).setEnabled(
            self.create_btn.isEnabled()
        )
        menu.addAction("新建批量实验", self.new_study).setEnabled(
            self.state is not None and self.library.isEnabled()
        )
        menu.addAction("数学定义与原始数据    Ctrl+K", self.raw)
        menu.addSeparator()
        menu.addAction("备份当前实验库…", lambda: self.archive_library()).setEnabled(
            self.create_btn.isEnabled()
        )
        menu.addAction("还原实验库到新目录…", lambda: self.archive_library(True)).setEnabled(
            self.create_btn.isEnabled()
        )
        menu.addAction("打开其他实验库…", self.open_library)
        menu.addSeparator()
        for text_, panel in (("网络结构", self.rail), ("干预控制", self.deck)):
            if panel in self.floating:
                menu.addAction("停靠" + text_, lambda checked=False, p=panel: self.toggle_float(p))
                continue
            action = menu.addAction("显示" + text_)
            action.setCheckable(True)
            action.setChecked(not panel.isHidden())
            action.toggled.connect(panel.setVisible)
            menu.addAction("浮动" + text_, lambda checked=False, p=panel: self.toggle_float(p))
        menu.addAction("还原面板布局", self.reset_layout)
        menu.addSeparator()
        menu.addAction(
            "本机环境",
            lambda: RawDialog(
                self,
                {
                    "进程": self.env,
                    "模型": self.state["run"]["env"] if self.state else {},
                    "路径": str(lab_root()),
                },
                "计算环境",
            ).exec(),
        )
        menu.addAction("使用说明   F1", self.help)
        menu.exec(self.menu_btn.mapToGlobal(self.menu_btn.rect().bottomLeft()))
        menu.deleteLater()

    def restore_bundle(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择含 experiment.json 和 samples.npz 的实验目录", str(lab_root() / "exports")
        )
        if not folder:
            return
        args = {"folder": folder}
        try:
            cfg = json.loads((Path(folder) / "experiment.json").read_text("utf8"))["config"]
            if cfg["model"]["kind"] == "python" and not Path(cfg["model"]["path"]).is_file():
                source, _ = QFileDialog.getOpenFileName(self, "定位原模型源码", "", "本地模型 (*.py)")
                if not source:
                    return
                args["source"] = source
        except (OSError, ValueError, KeyError, TypeError):
            message(self, "无法恢复", "请选择实验导出的目录，需包含有效的 experiment.json。", error=True)
            return

        def restored(state):
            self.nav(0)
            self.set_state(state)

        self.worker.send("restore", args, restored)

    def toggle_float(self, panel):
        if panel in self.floating:
            self.floating[panel].close()
            return
        rail = panel is self.rail
        name = "rail" if rail else "deck"
        pos = panel.mapToGlobal(panel.rect().topLeft())
        size = panel.size()
        host = QDialog(self, Qt.WindowType.Tool)
        host.setWindowTitle(("网络结构" if rail else "干预控制") + " · 关闭以停靠")
        self.floating[panel] = host
        layout = box(True, 4, 0, host)
        layout.addWidget(panel)
        panel.show()
        host.resize(max(235 if rail else 310, size.width() + 8), max(510, size.height() + 8))
        if self.settings.contains(name + "/geometry"):
            host.restoreGeometry(self.settings.value(name + "/geometry"))
        else:
            host.move(pos)

        def dock(*_):
            self.settings.setValue(name + "/geometry", host.saveGeometry())
            self.floating.pop(panel, None)
            if not self.is_closing:
                self.splitter.insertWidget(0 if rail else self.splitter.count(), panel)
                panel.show()
                self.splitter.setStretchFactor(self.splitter.indexOf(panel), 0)
                host.deleteLater()

        host.finished.connect(dock)
        host.show()

    def reset_layout(self):
        for host in list(self.floating.values()):
            host.close()
        self.nav(0)
        self.rail.show()
        self.deck.show()
        self.splitter.setSizes([229, 900, 315])

    def help(self):
        from PySide6.QtGui import QTextCursor, QTextDocument
        from PySide6.QtWidgets import QLineEdit, QTextBrowser

        q = QDialog(self)
        q.finished.connect(q.deleteLater)
        q.setWindowTitle("NeuraLab  ·  科研工作台使用说明")
        q.resize(880, 696)
        l = box(True, 14, 9, q)
        reader = QTextBrowser()
        reader.setOpenExternalLinks(False)
        path = guide_path()
        reader.setMarkdown(
            path.read_text("utf-8")
            if path.exists()
            else "选择网络层并拖动秩滑块。Ctrl+S 保存对照，Ctrl+K 查看原始数值。"
        )
        search = QLineEdit()
        search.setClearButtonEnabled(True)
        search.setPlaceholderText("在指南中查找   ·   Ctrl+F，例如重放、交互或有效维度")
        count = label("", SUB, 12)
        previous = btn("上一处", "back", "ghost")
        following = btn("下一处", "arrow", "ghost")
        prose = reader.toPlainText().casefold()

        def locate(back=False, reset=False):
            word = search.text().strip()
            flags = QTextDocument.FindFlag.FindBackward if back else QTextDocument.FindFlag(0)
            edge = QTextCursor.MoveOperation.End if back else QTextCursor.MoveOperation.Start
            if reset:
                reader.moveCursor(edge)
            count.setText(f"{prose.count(word.casefold())} 处" if word else "")
            if word and not reader.find(word, flags):
                reader.moveCursor(edge)
                reader.find(word, flags)

        search.textChanged.connect(lambda _: locate(reset=True))
        search.returnPressed.connect(lambda: locate())
        previous.clicked.connect(lambda: locate(back=True))
        following.clicked.connect(lambda: locate())
        QShortcut(QKeySequence.StandardKey.Find, q, activated=search.setFocus)
        QShortcut(QKeySequence("F3"), q, activated=lambda: locate())
        QShortcut(QKeySequence("Shift+F3"), q, activated=lambda: locate(back=True))
        l.addLayout(row(search, count, previous, following))
        l.addWidget(reader)
        close = btn("关闭")
        close.clicked.connect(q.accept)
        l.addLayout(row(label(f"NeuraLab {__version__}   ·   本机运行", SUB, 12), None, close))
        q.exec()

    def closeEvent(self, event):
        self.is_closing = True
        self.full_timer.stop()
        self.preview_timer.stop()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("splitter", self.splitter.saveState())
        for key, panel in (("rail", self.rail), ("deck", self.deck)):
            self.settings.setValue(key + "/visible", not panel.isHidden())
            self.settings.setValue(key + "/detached", panel in self.floating)
            if panel in self.floating:
                self.settings.setValue(key + "/geometry", self.floating[panel].saveGeometry())
                self.floating[panel].hide()
        self.settings.sync()
        self.worker.close()
        event.accept()
