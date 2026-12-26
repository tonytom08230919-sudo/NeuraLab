"""Create verified, independent library copies with the sole writer paused."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import zipfile
from contextlib import closing
from pathlib import Path, PureWindowsPath

from . import SCHEMA, __version__
from .config import DATA_ROOT, lab_root
from .store import digest_file, new_id

DIRECTORIES = ("bases", "datasets", "samples", "snapshots", "results")
DB = "lab.sqlite3"
INDEX = "neuralab-backup.json"
FORMAT = "neuralab.library.1"


def _safe(name):
    parts = name.split("/")
    if name not in (DB, "examples.json") and (len(parts) < 2 or parts[0] not in DIRECTORIES):
        raise ValueError(f"备份内有未知文件 {name}")
    for part in parts:
        if (
            not part
            or part in (".", "..")
            or part.endswith((" ", "."))
            or any(c in part for c in '\\:<>"|?*')
            or any(ord(c) < 32 for c in part)
            or PureWindowsPath(part).is_reserved()
        ):
            raise ValueError(f"备份内含无效路径 {name}")
    return name


def _index(db):
    if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
        raise ValueError("不支持这个实验库版本。")
    if (
        db.execute("PRAGMA quick_check").fetchone()[0] != "ok"
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("实验库的 SQLite 索引未通过一致性检查。")
    counts = {
        t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ("runs", "observations", "studies", "steps", "snapshots")
    }
    refs = dict(
        db.execute("SELECT file,digest FROM snapshots UNION ALL SELECT file,digest FROM observations")
    )
    for (payload,) in db.execute("SELECT payload FROM studies"):
        for task in json.loads(payload)["tasks"]:
            for record in task.get("artifacts", {}).values():
                refs[record["file"]] = record["digest"]
    for key, config in db.execute("SELECT dataset,config FROM runs"):
        refs[f"samples/{key}.npz"] = None
        basis = (json.loads(config).get("subspace") or {}).get("basis_key")
        if basis:
            refs[f"bases/{basis}.pt"] = None
    return counts, refs


def _check_refs(refs, files):
    for name, digest in refs.items():
        if name not in files or (digest and digest != files[name]["sha256"]):
            raise ValueError(f"索引指向的文件缺失或校验失败，已停止备份操作\n{name}")


def _frozen_inputs(home, refs, stop):
    from neuralab.engine.data import Samples

    for name in refs:
        if stop():
            raise InterruptedError("已停止，原实验库保持不变。")
        if name.startswith("samples/"):
            source = home / _safe(name)
            try:
                Samples.load(source, expected=source.stem)
            except (OSError, TypeError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as err:
                raise ValueError(f"冻结样本内容与数据摘要不一致 {name}") from err


def _sources(home):
    for folder in DIRECTORIES:
        directory = home / folder
        if directory.is_symlink() or directory.resolve() != directory:
            raise ValueError(f"实验库包含目录链接，请独立保管链接内容 {folder}")
        if not directory.exists():
            continue
        for parent, dirs, files in os.walk(directory, followlinks=False, onerror=_raise):
            for item in [*dirs, *files]:
                path = Path(parent) / item
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError(f"实验库包含链接 {path}")
            for item in sorted(files):
                path = Path(parent) / item
                if not item.endswith(".tmp"):
                    yield _safe(path.relative_to(home).as_posix()), path
    p = home / "examples.json"
    if p.is_file() and p.resolve() == p:
        yield p.name, p


def _raise(error):
    raise error


def _copy(src, dst, stop):
    checksum = hashlib.sha256()
    total = 0
    while True:
        if stop():
            raise InterruptedError("已停止，原实验库保持不变。")
        data = src.read(2**20)
        if not data:
            return {"bytes": total, "sha256": checksum.hexdigest()}
        checksum.update(data)
        total += len(data)
        if dst is not None:
            dst.write(data)


def _read(path, target, tick, stop):
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo(INDEX).file_size > 64 * 2**20:
            raise ValueError("备份清单过大。")
        meta = json.loads(archive.read(INDEX))
        if meta.get("format") != FORMAT or meta.get("schema") != SCHEMA:
            raise ValueError("未识别的备份版本。")
        files = meta["files"]
        names = archive.namelist()
        if (
            DB not in files
            or set(names) != {INDEX, *files}
            or len(names) != len(files) + 1
            or len({n.casefold() for n in names}) != len(names)
        ):
            raise ValueError("备份内容与清单不匹配。")
        for name, info in files.items():
            if archive.getinfo(_safe(name)).file_size != info["bytes"]:
                raise ValueError(f"文件大小与清单不一致 {name}")
        if target is not None and sum(f["bytes"] for f in files.values()) >= shutil.disk_usage(target).free:
            raise ValueError("还原所需的可用磁盘空间不足。")
        for i, (name, item) in enumerate(files.items(), 1):
            with archive.open(name) as source:
                if target is None:
                    check = _copy(source, None, stop)
                else:
                    p = target / name
                    if not p.resolve().is_relative_to(target):
                        raise ValueError(f"目标文件超出还原目录 {name}")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open("xb") as out:
                        check = _copy(source, out, stop)
            if check != item:
                raise ValueError(f"文件校验不符 {name}")
            tick(i, len(files))
    return meta


def _describe(path, meta):
    return {
        "path": str(path),
        "counts": meta["counts"],
        "files": len(meta["files"]),
        "unpacked": sum(f["bytes"] for f in meta["files"].values()),
    }


def verify(path):
    path = Path(path).resolve(strict=True)
    result = _describe(path, _read(path, None, lambda *_: None, lambda: False))
    return dict(result, bytes=path.stat().st_size, sha256=digest_file(path))


def _publish(source, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("目标已存在，请另选新名称。")
    source.rename(dest)


def create(home, out, *, connection=None, tick=lambda *_: None, stop=lambda: False):
    """For desktop calls use the worker connection. For standalone calls acquire the workspace lock."""
    home = Path(home).resolve(strict=True)
    out = Path(out).resolve()
    if out.is_relative_to(home):
        raise ValueError("请把备份存放在实验库目录之外。")
    if out.exists():
        raise FileExistsError("备份名称已使用，请另存为新文件。")
    if not (home / DB).is_file():
        raise ValueError("找不到实验库。")
    if connection is None:
        from PySide6.QtCore import QLockFile

        lock = QLockFile(str(home / "workspace.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock(250):
            raise RuntimeError("实验库正在使用。在工作台设置中选择「备份当前实验库」，或关闭应用后重试。")
        try:
            with closing(sqlite3.connect((home / DB).as_uri() + "?mode=ro", uri=True)) as db:
                return create(home, out, connection=db, tick=tick, stop=stop)
        finally:
            lock.unlock()
    if Path(connection.execute("PRAGMA database_list").fetchone()[2]).resolve() != home / DB:
        raise ValueError("当前索引与实验库目录不匹配。")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".neuralab-") as td:
        dbfile = Path(td) / DB
        with closing(sqlite3.connect(dbfile)) as copied:
            connection.backup(copied)
            counts, refs = _index(copied)
        files = {}
        meta = {
            "format": FORMAT,
            "schema": SCHEMA,
            "neuralab": __version__,
            "created": time.time(),
            "files": files,
            "counts": counts,
        }
        package = Path(td) / "library.zip"
        sources = [(DB, dbfile), *sorted(_sources(home))]
        with zipfile.ZipFile(package, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for i, (name, src) in enumerate(sources, 1):
                with src.open("rb") as f, z.open(name, "w", force_zip64=True) as dst:
                    files[name] = _copy(f, dst, stop)
                tick(i, 2 * len(sources))
            _check_refs(refs, files)
            _frozen_inputs(home, refs, stop)
            z.writestr(INDEX, json.dumps(meta, ensure_ascii=False, indent=2).encode("utf8"))
        check = _read(package, None, lambda i, n: tick(i + n, 2 * n), stop)
        if check != meta:
            raise ValueError("写入后的文件清单不匹配。")
        digest = digest_file(package)
        _publish(package, out)
    return dict(_describe(out, meta), bytes=out.stat().st_size, sha256=digest)


def restore(archive, destination, *, tick=lambda *_: None, stop=lambda: False):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("还原只可写入不存在的新目录。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".neuralab-") as td:
        folder = (Path(td) / "library").resolve()
        folder.mkdir()
        meta = _read(Path(archive), folder, tick, stop)
        with closing(sqlite3.connect((folder / DB).as_uri() + "?mode=ro", uri=True)) as db:
            counts, refs = _index(db)
            _check_refs(refs, meta["files"])
            if counts != meta["counts"]:
                raise ValueError("实验库记录数量与清单不一致。")
        _frozen_inputs(folder, refs, stop)
        _publish(folder, destination)
    return _describe(destination, meta)


def default_name():
    return time.strftime("NeuraLab-%Y%m%d-%H%M%S-") + new_id()[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    export = sub.add_parser("create")
    export.add_argument("--home", type=Path, default=lab_root())
    export.add_argument("--out", type=Path)
    sub.add_parser("verify").add_argument("archive", type=Path)
    imp = sub.add_parser("restore")
    imp.add_argument("archive", type=Path)
    imp.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.op == "create":
            result = create(args.home, args.out or DATA_ROOT / "backups" / (default_name() + ".zip"))
        elif args.op == "verify":
            result = verify(args.archive)
        else:
            result = restore(args.archive, args.destination)
    except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile, sqlite3.Error) as err:
        parser.error(str(err))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
