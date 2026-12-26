"""An actual desktop and worker process, running without a physical display."""

import os
import subprocess
import sys
from pathlib import Path

from neuralab.config import ROOT


def test_native_desktop_contract(tmp_path):
    env = dict(
        os.environ, NEURALAB_HOME=str(tmp_path / "lab"), QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT)
    )
    process = subprocess.run(
        [sys.executable, "-X", "utf8", str(Path(__file__).with_name("desktop_flow.py"))],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=130,
        check=False,
    )
    assert process.returncode == 0, process.stdout + "\n" + process.stderr
    assert "DESKTOP_OK" in process.stdout
    assert not list((tmp_path / "lab" / "ipc").rglob("*.npz"))
