"""Whole-library backups are distinct from a single-run export or a copy of the WAL file."""

import json
import zipfile

import pytest
from PySide6.QtCore import QLockFile

from neuralab import backup
from neuralab.engine.training import Session
from neuralab.store import Store


def test_online_backup_restores_wal_and_can_continue(tmp_path, store, session):
    path = tmp_path / "实验库备份.zip"
    (store.root / "logs" / "worker.log").write_text("outside backup")
    (store.root / "exports" / "extra.csv").write_text("unrelated")
    tick = []
    source = backup.create(store.root, path, connection=store.db, tick=lambda a, b: tick.append((a, b)))
    assert tick[-1][0] == tick[-1][1]
    assert source == backup.verify(path)
    with zipfile.ZipFile(path) as package:
        assert not any(n.startswith(("logs/", "exports/", "ipc/")) for n in package.namelist())
        assert len(package.namelist()) == source["files"] + 1
    dst = tmp_path / "独立实验库"
    res = backup.restore(path, dst)
    assert res["counts"] == source["counts"]
    new = Store(dst)
    try:
        early = Session.open(new, session.rid, 5)
        assert early.verification["checked"] == 5
        copied = Session.open(new, session.rid)
        assert copied.state_hash() == session.state_hash()
        copied.train_steps(2)
        assert copied.step == 10 and store.run(session.rid)["head"] == 8
    finally:
        new.close()
    with pytest.raises(FileExistsError):
        backup.restore(path, dst)
    with pytest.raises(FileExistsError):
        backup.create(store.root, path, connection=store.db)
    with pytest.raises(ValueError):
        backup.create(store.root, store.root / "data.zip", connection=store.db)


def test_cancel_lock_and_broken_ref(tmp_path, store, session):
    path = tmp_path / "new.zip"
    with pytest.raises(InterruptedError):
        backup.create(store.root, path, stop=lambda: True)
    assert not path.exists() and not list(tmp_path.glob(".neuralab-*"))
    lock = QLockFile(str(store.root / "workspace.lock"))
    assert lock.tryLock(0)
    try:
        with pytest.raises(RuntimeError, match="正在使用"):
            backup.create(store.root, path)
    finally:
        lock.unlock()
    complete = backup.create(store.root, path)
    assert complete["counts"]["runs"] == 1
    with pytest.raises(InterruptedError):
        backup.restore(path, tmp_path / "cancel", stop=lambda: True)
    assert not (tmp_path / "cancel").exists()
    store.path(store.checkpoints(session.rid)[-1]["file"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="校验失败"):
        backup.create(store.root, tmp_path / "broken.zip")
    assert not (tmp_path / "broken.zip").exists()


def test_failed_restore_never_publishes_partial_data(tmp_path, store, session):
    path = tmp_path / "original.zip"
    backup.create(store.root, path)
    bad = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(bad, "w") as dst:
        for name in src.namelist():
            original = src.read(name)
            if name == backup.INDEX:
                index = json.loads(original)
                index["files"][backup.DB]["sha256"] = "0" * 64
                original = json.dumps(index).encode()
            dst.writestr(name, original)
    for method, args in [(backup.restore, [bad, tmp_path / "restored"]), (backup.verify, [bad])]:
        with pytest.raises(ValueError, match="校验不符"):
            method(*args)
    assert not (tmp_path / "restored").exists() and not list(tmp_path.glob(".neuralab-*"))


def test_backup_checks_frozen_inputs(tmp_path, store, session):
    path = store.data_path(store.run(session.rid)["dataset"])
    path.write_bytes(b"bad data")
    with pytest.raises(ValueError, match="冻结样本"):
        backup.create(store.root, tmp_path / "bad_inputs.zip")
    assert not (tmp_path / "bad_inputs.zip").exists()


def test_reject_invalid_library_paths():
    for name in (
        "samples/../replace",
        "samples/./invalid",
        "/samples/x",
        "samples/NUL",
        "samples/a:b",
        r"samples/file\elsewhere",
        "results/x. ",
        "other/f.txt",
        "workbench.ini",
    ):
        with pytest.raises(ValueError):
            backup._safe(name)
