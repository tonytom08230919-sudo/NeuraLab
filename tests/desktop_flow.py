"""Real Qt event loop exercising the UI, IPC, bulk arrays and restart."""

from __future__ import annotations

import os
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox, QStyle, QStyleOptionSlider, QTextBrowser

from neuralab.ui.bridge import Bridge
from neuralab.ui.create import CreateDialog
from neuralab.ui.dialogs import RawDialog, SensitivityDialog
from neuralab.ui.library import StudyDialog
from neuralab.ui.plots import Heatmap
from neuralab.ui.theme import apply_theme
from neuralab.ui.window import Window


def run():
    app = QApplication([])
    apply_theme(app)
    root = Path(os.environ["NEURALAB_HOME"])
    assert os.environ["QT_QPA_PLATFORM"] == "offscreen"
    errors = []

    def report(kind, exc, tb):
        errors.append("".join(traceback.format_exception(kind, exc, tb)))
        sys.__excepthook__(kind, exc, tb)

    sys.excepthook = report

    def window():
        w = Window()
        w.resize(1560, 835)
        w.worker.error.connect(lambda msg, tr: errors.append(msg + tr))
        w.show()
        return w

    def process(ms=20):
        end = time.monotonic() + ms * 0.001
        while time.monotonic() < end:
            app.processEvents()
            if errors:
                raise AssertionError(errors)
            time.sleep(0.005)

    def wait_for(predicate=lambda: True, until_idle=True):
        end = time.monotonic() + 40
        while time.monotonic() < end:
            process()
            if w.fault:
                raise AssertionError(w.fault)
            if predicate() and (
                not until_idle
                or (
                    not w.worker.current
                    and not w.worker.pending
                    and not w.full_timer.isActive()
                    and not w.preview_timer.isActive()
                )
            ):
                process(30)
                return
        raise AssertionError(f"worker stalled at {w.running}")

    def click(widget):
        assert widget.isEnabled() and widget.isVisible(), widget
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)

    def export(plot, filename):
        path = root / filename
        plot.export(path)
        assert ET.parse(path).getroot().tag.endswith("svg")
        assert path.stat().st_size > 1000

    def modal(action):
        def respond():
            d = app.activeModalWidget()
            if isinstance(d, QMessageBox):
                errors.append(d.text() + " " + d.informativeText())
                d.reject()
                return
            try:
                action(d)
            except Exception:
                if d:
                    d.reject()
                raise

        QTimer.singleShot(50, respond)

    w = window()
    try:
        wait_for(lambda: w.result is not None)
        assert w.state["step"] == 260
        orig_id = w.state["run"]["id"]
        initial = w.result["state"]
        assert w.layer["name"] == "L3"
        features = w.result["trace"]["edit"]["features"]
        layer_summary = w.rail.net.summary["L3"]
        assert layer_summary[1][0] == (0, 7)
        assert layer_summary[0][0] == features["L3"]["value"][:8].mean(dtype=np.float64)
        w.rail.summary_mode.setCurrentIndex(1)
        np.testing.assert_array_equal(w.rail.net.summary["L3"][0], np.zeros(9))
        w.rail.summary_mode.setCurrentIndex(2)
        assert w.rail.net.summary["L3"][0][0] == features["L3"]["grad"][:8].mean(dtype=np.float64)
        w.rail.summary_mode.setCurrentIndex(0)
        plan = StudyDialog(w, w.state, w.layer, w.probe)
        plan.show()
        process()
        assert plan.data_seeds.isVisible()
        plan.seeds.setText("2,3")
        plan.data_seeds.setText("5101-5102")
        plan.accept()
        assert plan.params["seeds"] == [2, 3] and plan.params["data_seeds"] == [5101, 5102]
        creation = CreateDialog(w, w.worker)
        creation.show()
        process()
        click(creation.check)
        wait_for()
        assert creation.preview and creation.inspect.isEnabled()
        creation.output_tabs.setCurrentIndex(1)
        process()
        box = creation.structure.hit[2]
        QTest.mouseClick(creation.structure, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
        process()
        assert creation.tabs.currentIndex() == 1 and creation.graph.list.currentRow() == 2
        assert creation.structure.selected == "L3"
        creation.data_page.seed.setValue(137)
        process()
        assert creation.preview is None and not creation.inspect.isEnabled()
        assert not creation.structure.layers and not creation.structure.hit
        click(creation.check)
        creation.data_page.seed.setValue(138)
        wait_for()
        assert creation.preview is None and not creation.inspect.isEnabled()
        click(creation.check)
        creation.reject()
        creation.deleteLater()
        wait_for()

        def handbook(dialog):
            search = dialog.findChild(QLineEdit)
            view = dialog.findChild(QTextBrowser)
            assert len(view.toPlainText()) > 3500
            search.setText("局部有效维度")
            assert view.textCursor().selectedText() == "局部有效维度"
            dialog.accept()

        modal(handbook)
        w.help()
        process()
        slider = w.deck.slide
        opt = QStyleOptionSlider()
        slider.initStyleOption(opt)
        handle = slider.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, slider
        )
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=handle.center())
        dest = QPoint(slider.width() // 3, handle.center().y())
        QTest.mouseMove(slider, dest)
        wait_for(lambda: w.result["preview"], until_idle=True)
        dragged = slider.value()
        assert 0 < dragged < 64 and w.result["metrics"]["base"]["n"] == 192
        QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=dest)
        wait_for()
        assert not w.result["preview"] and w.result["metrics"]["base"]["n"] == 240
        assert w.result["edit"]["stats"]["rank"] == dragged
        click(w.deck.quick[1])
        wait_for()
        assert w.result["edit"]["stats"]["rank"] == 8
        w.change_rank(20, True)
        w.request_view(True)
        w.change_rank(4, False)
        wait_for()
        assert not w.result["preview"] and w.result["edit"]["stats"]["rank"] == 4
        assert w.result["state"] == initial
        export(w.decision.plane, "boundary.svg")
        w.nav(1, 3)
        process()
        path = w.anatomy.links
        path.unit.setValue(17)
        process()
        assert path.result["layer"] == "L3" and path.result["unit"] == 17
        assert abs(path.result["residual"]) < 1e-5
        region, j = path.plot.rows[2]
        QTest.mouseClick(path.plot, Qt.MouseButton.LeftButton, pos=region.center().toPoint())
        assert path.col.value() == j
        export(path.plot, "pathway.svg")
        click(path.show_cell)
        assert w.deck.editor.ix.value() == 17 and w.deck.editor.iy.value() == j
        click(path.up)
        wait_for()
        assert path.result["layer"] == "L2" and path.result["unit"] == j
        w.select_layer("L3")
        wait_for()
        w.nav(0)
        click(w.deck.undo)
        wait_for()
        assert not w.result["operations"]
        w.decision.group.setCurrentIndex(2)
        w.next_sample(0)
        wait_for()
        trace = w.result["trace"]
        assert trace["base"]["pred"] != trace["perturbed"]["pred"]
        for mode in ("input_effect", "edit_effect", "delta"):
            w.rail.summary_mode.setCurrentIndex(w.rail.summary_mode.findData(mode))
            diff = (
                trace["perturbed"]["features"]["input"]["value"]
                - trace["base"]["features"]["input"]["value"]
            )
            np.testing.assert_array_equal(
                w.rail.net.summary["input"][0], 0.0 * diff if mode == "edit_effect" else diff
            )
        w.rail.summary_mode.setCurrentIndex(0)
        draw = w.sample["draw"]
        w.deck.tabs.setCurrentIndex(2)
        process()
        assert w.deck.input.keep.isVisible() and w.deck.input.keep.isChecked()
        w.deck.input.top.setValue(trace["ref"])
        w.deck.input.other.setValue(trace["target"])
        click(w.deck.input.do)
        wait_for()
        assert w.sample["draw"] == draw
        np.testing.assert_array_equal(
            trace["perturbed"]["features"]["input"]["value"],
            w.result["trace"]["perturbed"]["features"]["input"]["value"],
        )
        assert w.result["trace"]["perturbed"]["margin"] == -trace["perturbed"]["margin"]
        w.deck.input.top.setValue(-1)
        w.deck.input.other.setValue(-1)
        click(w.deck.input.do)
        wait_for()
        w.deck.tabs.setCurrentIndex(0)
        w.probe["jacobian"] = True
        w.request_view()
        wait_for()
        dlg = SensitivityDialog(w, w.result["metrics"])
        dlg.show()
        dlg.metric_name.setCurrentIndex(4)
        dlg.correct.setChecked(True)
        process()
        export(dlg.chart, "sensitivity.svg")
        dlg.close()
        click(w.deck.save)
        wait_for()
        obs = w.library.runs.observations[0]
        assert "方向" in w.library.runs.obs.item(0, 4).text()
        w.select_layer("L2")
        wait_for()
        w.nav(1, 2)
        scan = w.anatomy.scan
        scan.pairs.setChecked(False)
        click(scan.run)
        wait_for()
        assert scan.result["pairs"] == 0
        scan.pairs.setChecked(True)
        scan.units.setText("0-7")
        click(scan.run)
        wait_for()
        assert scan.result["coverage"]["units"] == 64
        assert scan.result["coverage"]["pairs"] == 28
        scan.expand.setChecked(True)
        process()
        scan.pick(20, 23)
        assert not scan.apply.isEnabled()
        scan.pick(2, 5)
        assert scan.apply.isEnabled()
        export(scan.heat, "pairs.svg")
        w.load_observation(obs)
        wait_for()
        assert w.sample["draw"] == draw
        assert w.result["trace"]["row"] == trace["row"]
        w.toggle_float(w.rail)
        w.toggle_float(w.deck)
        process()
        assert len(w.floating) == 2
        w.reset_layout()
        wait_for()
        assert w.splitter.count() == 3 and w.splitter.widget(0) is w.rail
        w.nav(2)
        g = w.research
        g.reference.setCurrentIndex(g.reference.findData(orig_id))
        g.ref_step.setValue(88)
        click(g.run)
        wait_for()
        assert g.result["target"]["step"] == 88
        export(g.space, "representation.svg")

        def local(d):
            d.k.setValue(8)
            d.compare.setCurrentIndex(2)
            j = d.index
            assert d.list.rowCount() >= 8 and d.spectrum["k"] == 8
            d.recenter()
            assert d.index != j
            export(d.curve, "neighbors.svg")
            d.reject()

        modal(local)
        click(g.neighbors)
        process()
        g.inputs.setChecked(True)
        click(g.run)
        wait_for()
        w.load_observation(w.library.runs.observations[0])
        wait_for()
        assert g.result["layer"] == "input"
        for key in ("rank", "trajectory", "interpolate", "surface", "effective"):
            g.method.setCurrentIndex(g.method.findData(key))
            g.grid.setValue(5)
            click(g.run)
            wait_for()
            assert g.result["kind"] == key
        g.method.setCurrentIndex(g.method.findData("response"))
        g.grid_ranks.setText("2,3,8")
        g.radii.setText("0,0.12,0.25")
        click(g.run)
        wait_for()
        assert g.result["kind"] == "response"
        assert g.result["ranks"] == [2, 3, 8, 64]
        assert g.result["noisy_pred"].shape == (3, 4, 240, 8)
        box = g.response.bounds
        cell = QPoint(int(box.left() + box.width() * 1.5 / 4), int(box.center().y()))
        QTest.mouseClick(g.response, Qt.MouseButton.LeftButton, pos=cell)
        process()
        assert g.current_point == (1, 1)
        export(g.response, "paired_grid.svg")
        captured = g.result
        assert captured["first_flip_index"].shape == (4, 240, 8)
        for mode in ("first_flip", "ever_flip", "delta_ever_flip", "returned", "delta_flip"):
            g.mode.setCurrentIndex(g.mode.findData(mode))
            assert g.response.mode == mode and g.current_point == (1, 1)

        def explore(dialog):
            assert len(dialog.pairs) == 1920 and dialog.table.currentRow() == 1
            np.testing.assert_array_equal(dialog.now, captured["summary"]["flip"][:, 1])
            dialog.rank.setCurrentIndex(dialog.b)
            dialog.group.setCurrentIndex(dialog.group.findData("earlier"))
            assert not dialog.trace.isEnabled() and dialog.table.rowCount() == 0
            dialog.group.setCurrentIndex(0)
            dialog.rank.setCurrentIndex(0)
            dialog.agree.setChecked(True)
            assert dialog.trace.isEnabled() and dialog.table.rowCount() == 3
            dialog.position.setValue(1)
            click(dialog.next)
            assert dialog.position.value() == 2
            dialog.view_mode.setCurrentIndex(1)
            dialog.focus_radius(0.245)
            assert dialog.curve.playhead == 0.25 and dialog.table.currentRow() == 2
            export(dialog.curve, "direction.svg")
            dialog.reject()

        modal(explore)
        click(g.directions)
        process()
        picked = []

        def follow(dialog):
            picked.append(dialog.pair)
            click(dialog.trace)

        modal(follow)
        click(g.directions)
        wait_for()
        assert w.result["edit"]["stats"]["rank"] == 3 and w.probe["epsilon"] == 0.12
        assert w.result["metrics"]["edit"]["flip"] == captured["summary"]["flip"][1, 1]
        trace = w.result["trace"]
        row, direction = picked[0]
        assert trace["event_check"]["matched"] and trace["event_check"]["expected"]["observation"]
        assert trace["row"] == captured["rows"][row]
        assert w.sample["draw"]["index"] == direction
        assert trace["edit"]["pred"] == captured["noisy_pred"][1, 1, row, direction]
        assert trace["perturbed"]["pred"] == captured["noisy_pred"][1, -1, row, direction]
        assert np.isclose(trace["input_delta"], captured["actual_radii"][1, row, direction])
        assert trace["base"]["pred"] == trace["perturbed"]["pred"] != trace["edit"]["pred"]
        w.nav(0)
        w.seek(113)
        wait_for()
        assert w.state["verify"]["kind"] == "replayed" and w.state["verify"]["steps"] == 13

        def branch(dialog):
            dialog.mode.setCurrentIndex(dialog.mode.findData("C"))
            dialog.rank.setValue(4)
            dialog.steps.setValue(7)
            dialog.train_now.setChecked(True)
            dialog.accept()

        modal(branch)
        click(w.deck.fork)
        wait_for()
        assert w.state["step"] == 7 and w.state["run"]["parent"] == orig_id
        assert w.result["base"]["stats"]["rank"] == 4

        def create(d):
            d.data_page.kind.setCurrentIndex(d.data_page.kind.findData("plane"))
            d.data_page.dim.setValue(16)
            d.graph.widths.setText("16, 12")
            d.graph.load_template()
            d.steps.setValue(11)
            d.auto.setChecked(True)
            d.accept()

        modal(create)
        click(w.create_btn)
        wait_for()
        assert w.state["step"] == 11 and w.state["data"]["shape"] == [16]
        w.train(10000)
        wait_for(lambda: w.running == "train", until_idle=False)
        w.cancel()
        wait_for()
        assert w.state["step"] < 10011
        paused = w.state["step"]
        w.train(2)
        wait_for()
        assert w.state["step"] == paused + 2
        rid = w.state["run"]["id"]
        digest = w.result["state"]
        dialog = RawDialog(w, w.result, prefer="metrics.modified.prob")
        dialog.show()
        process()
        dialog.reject()
        import gc
        import weakref

        from PySide6.QtCore import QCoreApplication, QEvent

        def inspect_once():
            values = np.ones((100, 100))
            tmp = RawDialog(w, {"rows": values})
            QTimer.singleShot(5, tmp.reject)
            tmp.exec()
            return weakref.ref(values)

        refs = [inspect_once() for _ in range(5)]
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        process()
        gc.collect()
        assert not any(ref() is not None for ref in refs)
        img = Heatmap()
        img.set(np.zeros((1, 28, 28)), "image")
        assert img.array.shape == (28, 28)
        w.toggle_float(w.deck)
        process()
    finally:
        w.close()
        app.processEvents()
        assert w.worker.process.exitCode() == 0
    w = window()
    try:
        wait_for(lambda: w.result is not None)
        assert w.state["run"]["id"] == rid and w.result["state"] == digest
        assert w.deck in w.floating
        w.reset_layout()
        batches = w.library.studies

        def approve_plan(tries=0):
            dlg = app.activeModalWidget()
            if not dlg and tries < 150:
                QTimer.singleShot(25, lambda: approve_plan(tries + 1))
                return
            assert isinstance(dlg, QMessageBox) and dlg.windowTitle() == "检查批量任务"
            next(b for b in dlg.buttons() if b.text() == "开始计算").click()

        def small_design(dialog):
            dialog.seeds.setText("2,4")
            dialog.data_seeds.setText("72,74")
            dialog.levels.setText("2")
            dialog.pre.setValue(3)
            dialog.after.setValue(2)
            dialog.accept()
            QTimer.singleShot(40, approve_plan)

        w.nav(3, 1)
        process()
        modal(small_design)
        click(batches.new)
        wait_for(lambda: batches.current and batches.current["status"] == "done")
        source = batches.current["id"]
        assert batches.task.rowCount() == 8 and batches.task.item(0, 10).text() == "72"
        click(batches.interval)
        assert batches.summary.item(0, 5).text().startswith("[")
        QTimer.singleShot(40, approve_plan)
        click(batches.recheck)
        wait_for(lambda: batches.current["id"] != source)
        assert batches.current["reproduction_of"] == source and batches.current["comparison"]["match"] == 8
        assert batches.task.item(0, 11).text() == "一致"
        # Exercise the real worker while the library's live WAL connection is open.
        from unittest.mock import patch

        from PySide6.QtWidgets import QFileDialog

        saved = []
        with (
            patch.object(QFileDialog, "getExistingDirectory", return_value=str(root.parent)),
            patch.object(w, "archived", side_effect=saved.append),
        ):
            w.archive_library()
            wait_for(lambda: len(saved) == 1)
            original = Path(saved[0]["path"])
            assert original.is_file() and saved[0]["counts"]["studies"] == 2
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(original), "")):
                w.archive_library(True)
                wait_for(lambda: len(saved) == 2)
            assert saved[0]["counts"] == saved[1]["counts"]
            assert (Path(saved[1]["path"]) / "lab.sqlite3").is_file()
        assert w.state["run"]["id"] == rid and w.result["state"] == digest
        # Inject an obsolete reply after a new one. It may not invoke any callback.
        mock = Bridge(w)
        seen = []
        mock.current = {"id": 4, "group": "inspect", "op": "inspect", "callback": seen.append}
        mock._receive({"id": 2, "event": "ok"}, "old")
        assert mock.current["id"] == 4 and not seen
        mock.pending = [{"id": 5, "group": "inspect", "op": "inspect", "callback": seen.append}]
        mock._receive({"id": 4, "event": "ok"}, "old")
        assert not seen
        mock.current = mock.pending.pop()
        mock._receive({"id": 5, "event": "ok"}, "full")
        mock._receive({"id": 4, "event": "ok"}, "preview")
        assert seen == ["full"]
        mock.current = {
            "id": 6,
            "op": "inspect",
            "group": "inspect",
            "on_cancel": lambda: seen.append("rollback"),
        }
        mock._receive({"id": 6, "event": "cancelled"}, "停止")
        assert seen == ["full", "rollback"]

        # A branch missing in the startup batch appears only after perturbation.
        from neuralab.config import default_config
        from neuralab.store import digest_file as file_digest

        module = root.parent / "conditional.py"
        module.write_text(
            """
from torch import nn
class Choice(nn.Module):
    def __init__(self):
        super().__init__()
        self.z_start=nn.Identity()
        self.a_primary=nn.Linear(2,2,bias=False)
        self.b_other=nn.Linear(2,2,bias=False)
        nn.init.eye_(self.a_primary.weight)
        nn.init.eye_(self.b_other.weight)
        self.exit=nn.Identity()
    def forward(self,x):
        x=self.z_start(x)
        part=self.a_primary if float(x[0,0].detach())>0 else self.b_other
        return self.exit(part(x))
def build_model(input_shape,num_classes):
    return Choice()
""",
            encoding="utf-8",
        )
        data = root.parent / "switch.npz"
        np.savez(
            data,
            x=np.array([[1.0, 0.0], [-1.0, 0.0]] * 3),
            y=[0, 1] * 3,
            split=np.repeat(["train", "val", "test"], 2),
        )
        config = default_config()
        config.update(
            data={"kind": "numpy", "path": str(data)}, model={"kind": "python", "path": str(module)}
        )
        config["train"].update(device="cpu", batch=2)
        w.worker.send("authorize", {"path": str(module), "sha256": file_digest(module)})
        w.worker.send("create", {"config": config}, w.set_state)
        wait_for()
        w.nav(0)
        w.sample = {"row": 2, "delta": {"0": -2.0}}
        w.request_view()
        wait_for()
        assert w.result["trace"]["base"]["calls"] == ["z_start", "a_primary", "exit"]
        assert [v["name"] for v in w.rail.net.layers] == ["input", "z_start", "b_other", "exit"]
        assert w.rail.absent.isVisible()
        w.select_layer("b_other")
        wait_for()
        assert w.layer["matrix"] == [2, 2] and w.layer["shape"] == [2] and not w.rail.absent.isVisible()
        w.rail.summary_mode.setCurrentIndex(w.rail.summary_mode.findData("base"))
        assert w.rail.absent.isVisible() and w.rail.net.layers[2]["name"] == "a_primary"
        w.rail.summary_mode.setCurrentIndex(0)
        w.save_view()
        wait_for()
        meta = next(r for r in w.library.runs.observations if r["id"] == w.record_id)
        w.load_observation(meta)
        wait_for()
        assert w.layer["name"] == "b_other" and w.layer["shape"] == [2]
        assert w.result["trace"]["edit"]["calls"] == ["z_start", "b_other", "exit"]
        assert w.rail.net.layers[2]["name"] == "b_other"
    finally:
        w.close()
        app.processEvents()
    assert not errors, errors
    print("DESKTOP_OK")


if __name__ == "__main__":
    run()
