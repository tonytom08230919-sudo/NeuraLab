"""Version identity is optional, scoped and separate for training, analysis and export."""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from neuralab.engine import runtime as rt
from neuralab.engine.export import export_run
from neuralab.engine.lab import Laboratory
from neuralab.engine.portable import restore_arrays


def test_no_git_or_unrelated_parent_does_not_block_science(tmp_path):
    with patch.object(subprocess, "run", side_effect=FileNotFoundError) as run:
        assert rt._read_revision(tmp_path) is None
        run.assert_not_called()
        (tmp_path / ".git").mkdir()
        assert rt._read_revision(tmp_path) is None
    with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 2)):
        assert rt._read_revision(tmp_path) is None


@pytest.mark.parametrize("dirty", [False, True])
def test_records_only_code_status_and_hash(tmp_path, monkeypatch, dirty):
    (tmp_path / ".git").touch()  # Git worktrees can use a file.
    monkeypatch.setenv("GIT_DIR", "/another-project")
    calls = []

    def run(cmd, **kwargs):
        assert "GIT_DIR" not in kwargs["env"]
        calls.append(cmd)
        value = (b"?? neuralab/temporary.py" if dirty else b"") if "status" in cmd else b"f" * 40
        return subprocess.CompletedProcess(cmd, 0, stdout=value)

    with patch.object(subprocess, "run", side_effect=run):
        assert rt._read_revision(tmp_path) == {"commit": "f" * 40, "neuralab_dirty": dirty}
    assert calls[-1][-2:] == ["--", "neuralab"]


def test_measurement_and_export_keep_training_version(tmp_path, cfg, monkeypatch):
    lab = Laboratory(tmp_path / "source")
    try:
        value = {"commit": "a" * 40, "neuralab_dirty": False}
        monkeypatch.setattr(rt, "_worker_revision", lambda: value)
        initial = lab.action("create", {"config": cfg})
        assert initial["run"]["env"]["git"]["commit"] == "a" * 40
        value["commit"] = "b" * 40
        args = {"method": "response", "request": {"layer": "L3", "ranks": [1], "radii": [0.1]}}
        measured = lab.action("analysis", args)
        assert measured["result"]["calculated_with"]["git"]["commit"] == "b" * 40
        value["commit"] = "c" * 40
        saved = lab.store.observation(measured["id"])
        path = Path(export_run(lab.current, root=tmp_path, result=saved))
        info = json.loads((path / "experiment.json").read_text("utf8"))
        assert info["env"]["git"]["commit"] == "a" * 40
        assert restore_arrays(path)["calculated_with"]["git"]["commit"] == "b" * 40
        assert info["exported_with"]["git"]["commit"] == "c" * 40
        assert info["exported_with"]["calculation_sources_sha256"] == rt.core_digest()
        monkeypatch.setattr(rt, "_worker_revision", lambda: None)
        assert lab.action("inspect", {"request": {"layer": "L3"}})["calculated_with"]["git"] is None
    finally:
        lab.close()
