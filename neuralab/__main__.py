"""NeuraLab desktop entry point."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from . import __version__


def main():
    parser = argparse.ArgumentParser(description="NeuraLab 本机神经网络实验室")
    parser.add_argument("--home", type=Path, help="独立实验库目录")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--verify", type=Path, help="核对导出目录中的文件校验值")
    args = parser.parse_args()
    if args.home:
        os.environ["NEURALAB_HOME"] = str(args.home.resolve())
    if args.verify:
        from .engine.export import verify_export

        result = verify_export(args.verify)
        print(result)
        return 1 if result["bad"] else 0

    from PySide6.QtCore import QLockFile
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .config import lab_root
    from .ui.theme import apply_theme
    from .ui.window import Window

    app = QApplication(sys.argv[:1])
    app.setApplicationName("NeuraLab")
    app.setApplicationVersion(__version__)
    apply_theme(app)
    home = lab_root()
    home.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(home / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        QMessageBox.information(
            None, "NeuraLab", "此实验库正在使用。请切换至已打开的窗口，或指定其他 --home 目录。"
        )
        return 1
    try:
        window = Window()

        def error(kind, value, tb):
            window.error(str(value), "".join(traceback.format_exception(kind, value, tb)))

        sys.excepthook = error
        area = app.primaryScreen().availableGeometry()
        if not window.settings.contains("geometry") and (area.width() < 1670 or area.height() < 950):
            window.showMaximized()
        else:
            window.show()
        return app.exec()
    finally:
        lock.unlock()


if __name__ == "__main__":
    raise SystemExit(main())
