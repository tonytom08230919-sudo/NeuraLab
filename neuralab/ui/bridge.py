"""The Qt event loop never imports PyTorch, waits for training or opens a socket."""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal
from PySide6.QtWidgets import QMessageBox

from neuralab.config import ROOT, json_text, lab_root
from neuralab.store import new_id, read_result


class Bridge(QObject):
    ready = Signal(object)
    progress = Signal(str, object)
    busy = Signal(bool, str)
    error = Signal(str, str)
    message = Signal(str)
    died = Signal()
    done = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.token = new_id()
        self.path = lab_root() / "ipc" / self.token
        self.serial = 0
        self.pending = []
        self.current = None
        self.buffer = bytearray()
        self.stderr = ""
        self.online = False
        self.closing = False
        q = self.process = QProcess(self)
        q.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        for key, value in {
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "OPENBLAS_NUM_THREADS": "3",
            "MKL_NUM_THREADS": "4",
            "OMP_NUM_THREADS": "4",
            "NEURALAB_HOME": str(lab_root()),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }.items():
            env.insert(key, value)
        q.setProcessEnvironment(env)
        q.readyReadStandardOutput.connect(self._read)
        q.readyReadStandardError.connect(self._stderr)
        q.finished.connect(self._terminated)
        q.errorOccurred.connect(self._failed)

    def start(self):
        self.closing = False
        self.buffer.clear()
        self.stderr = ""
        exe = Path(sys.executable)
        if os.name == "nt":
            exe = exe.with_name("python.exe")
        self.process.start(str(exe), ["-X", "utf8", "-u", "-m", "neuralab.worker", self.token])

    def send(self, op, args=None, callback=None, *, group=None, on_error=None, on_cancel=None):
        if self.closing:
            return
        if group:
            self.pending = [job for job in self.pending if job["group"] != group]
        self.serial += 1
        self.pending.append(
            {
                "id": self.serial,
                "op": op,
                "args": args or {},
                "callback": callback,
                "group": group,
                "on_error": on_error,
                "on_cancel": on_cancel,
            }
        )
        self._next()
        return self.serial

    def _write(self, msg):
        self.process.write((json_text(msg) + "\n").encode("utf8"))

    def _next(self):
        if not self.online or self.current or self.closing:
            return
        if not self.pending:
            self.busy.emit(False, "")
            return
        job = self.current = self.pending.pop(0)
        self.busy.emit(True, job["op"])
        self._write({k: job[k] for k in ("op", "id", "args")})

    def cancel(self):
        if self.online and self.current:
            self._write({"op": "cancel", "id": self.current["id"]})

    def _read(self):
        self.buffer.extend(bytes(self.process.readAllStandardOutput()))
        while b"\n" in self.buffer:
            raw, _, self.buffer = self.buffer.partition(b"\n")
            if not raw.strip():
                continue
            try:
                msg = json.loads(raw.decode("utf8"))
                if "file" in msg:
                    path = self.path / Path(msg["file"]).name
                    try:
                        data = read_result(path)
                    finally:
                        path.unlink(missing_ok=True)
                else:
                    data = msg.get("data")
                if not self.closing:
                    self._receive(msg, data)
            except Exception as exc:  # noqa: BLE001 - propagate IPC callback errors to the UI
                self.current = None
                self.error.emit(str(exc), traceback.format_exc())
                self._next()

    def _receive(self, msg, data):
        ev = msg["event"]
        if ev == "ready":
            self.online = True
            self.ready.emit(data)
            self._next()
            return
        job = self.current
        if job is None or job["id"] != msg["id"]:
            return
        if ev in ("progress", "steps", "live"):
            self.progress.emit(ev, data)
            return
        self.current = None
        obsolete = job["group"] and any(j["group"] == job["group"] for j in self.pending)
        if ev == "trust":
            q = QMessageBox(self.parent())
            q.finished.connect(q.deleteLater)
            q.setWindowTitle("确认本地模型来源")
            q.setText("此模型需要执行本地 Python 代码。")
            q.setInformativeText(
                f"{data['path']}\n\nSHA-256\n{data['sha256']}\n\n代码可以访问当前用户的文件和设备。仅对已审查的代码继续。"
            )
            trust = q.addButton("仅本次进程信任", QMessageBox.ButtonRole.AcceptRole)
            q.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            q.exec()
            if q.clickedButton() == trust:
                self.pending.insert(0, job)
                self.serial += 1
                self.pending.insert(
                    0,
                    {
                        "op": "authorize",
                        "id": self.serial,
                        "args": data,
                        "callback": None,
                        "on_error": None,
                        "group": None,
                    },
                )
            elif job["on_error"]:
                job["on_error"]("已取消模型加载。")
        elif ev == "cancelled":
            if not obsolete:
                if job.get("on_cancel"):
                    job["on_cancel"]()
                self.message.emit(str(data))
        elif ev == "error" and not obsolete:
            if job["on_error"]:
                job["on_error"](data["message"])
            else:
                self.error.emit(data["message"], data["trace"])
        elif ev == "ok" and not obsolete and job["callback"]:
            job["callback"](data)
        self.done.emit(job["op"])
        self._next()

    def _stderr(self):
        new = bytes(self.process.readAllStandardError()).decode("utf8", "replace")
        self.stderr = (self.stderr + new)[-6000:]
        if new.strip():
            root = lab_root() / "logs"
            root.mkdir(parents=True, exist_ok=True)
            with (root / "worker.log").open("a", encoding="utf8") as f:
                f.write(new)

    def _failed(self, reason):
        if not self.closing and reason == QProcess.ProcessError.FailedToStart:
            self.error.emit("无法启动计算进程。", self.process.errorString())
            self.died.emit()

    def _terminated(self, code, status):
        self.online = False
        self.current = None
        self.pending.clear()
        if not self.closing:
            self.busy.emit(False, "")
            self.error.emit(f"计算进程已退出，退出码 {code}。可重新启动并恢复实验。", self.stderr)
            self.died.emit()
        if self.path.exists():
            for path in self.path.glob("*.npz"):
                path.unlink(missing_ok=True)
            try:
                self.path.rmdir()
            except OSError:
                pass

    def close(self):
        self.closing = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self._write({"op": "quit"})
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(7000):
                self.process.terminate()
                if not self.process.waitForFinished(2500):
                    self.process.kill()
                    self.process.waitForFinished(1500)
