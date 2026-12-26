"""Create documentation and timing evidence using the real Qt workbench and local worker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from .config import DATA_ROOT, lab_root
from .store import save_json


def capture(home, output):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["NEURALAB_HOME"] = str(home)
    from PySide6.QtCore import QLockFile
    from PySide6.QtWidgets import QApplication

    from .ui.create import CreateDialog
    from .ui.dialogs import SensitivityDialog
    from .ui.directions import DirectionDialog
    from .ui.neighbors import NeighborDialog
    from .ui.theme import apply_theme
    from .ui.window import Window

    examples = json.loads((home / "examples.json").read_text("utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    application = QApplication([])
    apply_theme(application)
    application.setApplicationName("NeuraLab")
    lock = QLockFile(str(home / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        raise SystemExit("请先关闭使用此目录的工作台。")
    errors = []

    def error(kind, value, tb):
        errors.append("".join(traceback.format_exception(kind, value, tb)))
        sys.__excepthook__(kind, value, tb)

    sys.excepthook = error
    temp = tempfile.TemporaryDirectory()
    window = Window(settings_file=Path(temp.name) / "layout.ini")
    window.settings.setValue("last", examples["runs"]["moons"]["id"])
    window.worker.error.connect(lambda why, details: errors.append(why + "\n" + details))
    window.resize(1620, 865)
    window.show()

    def wait(test=lambda: True):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 45.0:
            application.processEvents()
            if errors or window.fault:
                raise RuntimeError(str(errors or window.fault))
            if (
                test()
                and not window.worker.current
                and not window.worker.pending
                and not window.full_timer.isActive()
                and not window.preview_timer.isActive()
            ):
                application.processEvents()
                window.repaint()
                application.processEvents()
                return
            time.sleep(0.0007)
        raise TimeoutError(window.running)

    def shot(name, w=window):
        wait()
        if not w.grab().save(str(output / (name + ".png"))):
            raise OSError(name)
        print(name, flush=True)

    def activate(name, analysis):
        entry = examples["runs"][name]
        if window.state["run"]["id"] != entry["id"]:
            window.open(entry["id"], entry["step"])
            wait()
        oid = entry["analyses"][analysis]
        meta = next(r for r in window.library.runs.observations if r["id"] == oid)
        window.load_observation(meta)
        wait(lambda: window.record_id == oid)

    try:
        wait(lambda: window.result is not None)
        timings = {}
        for preview in [True, False]:
            ms = []
            for j, k in enumerate([4, 8, 12, 3, 5, 2, 4, 7, 8, 16, 5, 8]):
                t = time.perf_counter()
                window.change_rank(k, preview)
                wait()
                elapsed = (time.perf_counter() - t) * 1000
                if window.result["preview"] != preview or window.result["edit"]["stats"]["rank"] != k:
                    raise ValueError("Incorrect slider result")
                if j >= 2:
                    ms.append(elapsed)
            timings["preview" if preview else "complete"] = {
                "samples_ms": ms,
                "median_ms": float(np.median(ms)),
                "p90_ms": float(np.quantile(ms, 0.9)),
                "scheduled_delay_ms": window.preview_timer.interval()
                if preview
                else window.full_timer.interval(),
                "n": len(window.result["metrics"]["rows"]),
            }
        save_json(output / "timing.json", timings)
        print(timings, flush=True)
        activate("moons", "rank2")
        window.decision.group.setCurrentIndex(1)
        window.next_sample(0)
        wait()
        shot("workbench")
        dialog = SensitivityDialog(window, window.result["metrics"])
        dialog.show()
        dialog.metric_name.setCurrentIndex(4)
        shot("sensitivity", dialog)
        dialog.close()
        window.nav(1, 0)
        shot("tensors")
        window.anatomy.tabs.setCurrentIndex(3)
        window.request_view()
        wait()
        window.anatomy.links.unit.setValue(17)
        shot("pathways")
        activate("moons", "interactions")
        shot("interactions")
        activate("moons", "pca")
        shot("representation")
        activate("moons", "surface")
        shot("landscape")
        activate("moons", "rank")
        shot("ranks")
        if "response" in examples["runs"]["moons"]["analyses"]:
            activate("moons", "response")
            window.research.response.cell = (4, 2)
            window.research.pick_response(4, 2)
            shot("response")
            r = window.research.result
            i, j = np.unravel_index(np.argmax(r["summary"]["returned"]), r["summary"]["returned"].shape)
            if r["summary"]["returned"][i, j] == 0:
                i, j = 4, 2
            dialog = DirectionDialog(window, r, (int(i), int(j)), "returned")
            if r["summary"]["returned"][i, j]:
                dialog.group.setCurrentIndex(dialog.group.findData("returned"))
            dialog.show()
            shot("directions", dialog)
            dialog.close()
        activate("moons", "ggn")
        shot("effective")
        activate("moons", "trajectory")
        shot("trajectory")
        activate("plane", "project")
        shot("plane")
        if "cnn" in examples["runs"]:
            activate("cnn", "pixel_change")
            shot("digits")
            window.nav(1, 1)
            shot("prediction")
            window.anatomy.tabs.setCurrentIndex(3)
            window.select_layer("L3")
            wait()
            window.anatomy.links.unit.setValue(7)
            window.anatomy.links.order.setCurrentIndex(1)
            shot("receptive")
            activate("cnn", "feature_pca")
            r = window.research.result
            match = np.flatnonzero(r["rows"] == examples["digit"]["row"])
            dialog = NeighborDialog(window, r, int(match[0]) if len(match) else 0, window.research.record)
            dialog.show()
            shot("neighbors", dialog)
            dialog.close()
        activate("moons", "rank2")
        window.nav(3, 1)
        wait()
        lib = window.library.studies
        if lib.current and lib.current.get("reproduction_of"):
            shot("reproduction")
        replication = next((v for k, v in examples["studies"].items() if k.startswith("new_data_")), None)
        if replication:
            if not lib.current or lib.current["id"] != replication:
                lib.fetch.emit(replication)
                wait()
            lib.kind.setCurrentIndex(1)
            lib.interval.setChecked(True)
            shot("replication")
            lib.interval.setChecked(False)
        if "ranks" in examples["studies"]:
            sid = examples["studies"]["ranks"]
            if not lib.current or lib.current["id"] != sid:
                lib.fetch.emit(sid)
                wait()
            lib.kind.setCurrentIndex(1)
            shot("study")
            lib.stage.setCurrentIndex(2)
            lib.task.selectRow(7)
            shot("recovery")
        activate("moons", "rank2")
        window.nav(3, 0)
        shot("archive")
        window.nav(0)
        builder = CreateDialog(window, window.worker)
        builder.show()
        builder.tabs.setCurrentIndex(1)
        builder.graph.list.setCurrentRow(2)
        builder.check.click()
        wait(lambda: builder.preview is not None)
        shot("builder", builder)
        builder.output_tabs.setCurrentIndex(1)
        shot("topology", builder)
        builder.reject()
    finally:
        window.close()
        application.processEvents()
        temp.cleanup()
        lock.unlock()
    if errors:
        raise RuntimeError(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "docs" / "figures")
    args = parser.parse_args()
    capture(args.home.resolve(), args.output)


if __name__ == "__main__":
    main()
