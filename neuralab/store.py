"""Local, inspectable experiment ledger. Only the compute process writes the ledger."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from . import SCHEMA
from .config import json_text, lab_root


def new_id():
    return uuid.uuid4().hex[:16]


@contextlib.contextmanager
def atomic_file(path, binary=True):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(f".{path.name}.{new_id()}.tmp")
    try:
        with part.open(
            "wb" if binary else "w", **({} if binary else {"encoding": "utf-8", "newline": ""})
        ) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_file(path, False) as f:
        f.write(json_text(value, pretty=True))


def pack(value, arrays):
    """JSON envelope and non-executable typed arrays for transport and result files."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("请将对象数组转换为数值数组或字符串数组。")
        key = f"a{len(arrays)}"
        arrays[key] = value
        return {"__nl_array__": key}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): pack(v, arrays) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(v, arrays) for v in value]
    return value


def unpack(value, arrays):
    if isinstance(value, list):
        return [unpack(v, arrays) for v in value]
    if isinstance(value, dict):
        if set(value) == {"__nl_array__"}:
            return arrays[value["__nl_array__"]]
        return {k: unpack(v, arrays) for k, v in value.items()}
    return value


def store_result(path, value, *, durable=True):
    arrays = {}
    meta = pack(value, arrays)
    with atomic_file(path) if durable else Path(path).open("wb") as stream:
        np.savez(stream, **arrays, _meta=json_text(meta))


def read_result(path):
    with np.load(path, allow_pickle=False) as d:
        return unpack(json.loads(str(d["_meta"])), d)


DDL = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, name TEXT, created REAL, updated REAL, parent TEXT,
    parent_step INTEGER, dataset TEXT, config TEXT, env TEXT, note TEXT DEFAULT '',
    status TEXT, head INTEGER DEFAULT 0, FOREIGN KEY(parent) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS steps (
    run TEXT, step INTEGER, loss REAL, acc REAL, v_loss REAL, v_acc REAL,
    lr REAL, batch_hash TEXT, state_hash TEXT, elapsed REAL,
    PRIMARY KEY(run,step), FOREIGN KEY(run) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS snapshots (
    run TEXT, step INTEGER, file TEXT, digest TEXT, size INTEGER, reason TEXT,
    PRIMARY KEY(run,step), FOREIGN KEY(run) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY, run TEXT, step INTEGER, kind TEXT, created REAL,
    params TEXT, file TEXT, digest TEXT, FOREIGN KEY(run) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY, created REAL, updated REAL, title TEXT, status TEXT, payload TEXT
);
"""


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Store:
    def __init__(self, root=None):
        self.root = Path(root or lab_root()).resolve()
        for d in ("samples", "snapshots", "results", "datasets", "exports", "ipc", "logs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "lab.sqlite3", timeout=8)
        self.db.row_factory = sqlite3.Row
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA):
            raise ValueError(f"实验版本为 {version}，当前程序仅支持 {SCHEMA}。")
        self.db.executescript(
            "PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;" + DDL
        )
        self.db.execute(f"PRAGMA user_version={SCHEMA}")
        self.db.commit()

    def close(self):
        self.db.close()

    def path(self, relative):
        p = (self.root / relative).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("实验记录指向库目录以外的文件。")
        return p

    def data_path(self, key):
        return self.path(f"samples/{key}.npz")

    def save_samples(self, data):
        key = data.fingerprint()
        path = self.data_path(key)
        if not path.exists():
            with atomic_file(path) as stream:
                data.save(stream)
        return key

    def register(self, config, dataset, env, *, parent=None, parent_step=None, key=None):
        now = time.time()
        rid = key or new_id()
        with self.db:
            self.db.execute(
                """INSERT INTO runs(id,name,created,updated,parent,parent_step,dataset,
                             config,env,status) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    rid,
                    config["name"],
                    now,
                    now,
                    parent,
                    parent_step,
                    dataset,
                    json_text(config),
                    json_text(env),
                    "initializing",
                ),
            )
        return rid

    def run(self, rid):
        record = self.db.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if not record:
            raise KeyError(f"未找到实验 {rid}。")
        record = dict(record)
        for k in ("config", "env"):
            record[k] = json.loads(record[k])
        return record

    def list_runs(self):
        rows = self.db.execute("""SELECT r.id,r.name,r.updated,r.parent,r.parent_step,r.dataset,
                                r.head,r.status,r.note,s.loss,s.v_acc,s.v_loss,r.config
                                FROM runs r LEFT JOIN steps s ON s.run=r.id AND s.step=r.head
                                WHERE r.status != 'initializing' ORDER BY r.updated DESC""")
        results = []
        for row in rows:
            d = dict(row)
            cfg = json.loads(d.pop("config"))
            d.update(
                kind=cfg["data"]["kind"],
                seed=cfg["train"]["seed"],
                branch=cfg.get("branch", {}).get("mode", ""),
                study=cfg.get("study", ""),
            )
            results.append(d)
        return results

    def annotate(self, rid, name, note):
        with self.db:
            self.db.execute(
                "UPDATE runs SET name=?,note=?,updated=? WHERE id=?", (name, note, time.time(), rid)
            )

    def status(self, rid, status):
        with self.db:
            self.db.execute("UPDATE runs SET status=?,updated=? WHERE id=?", (status, time.time(), rid))

    def record(self, rid, record):
        names = ("step", "loss", "acc", "v_loss", "v_acc", "lr", "batch_hash", "state_hash", "elapsed")
        with self.db:
            self.db.execute(
                "INSERT INTO steps VALUES(?,?,?,?,?,?,?,?,?,?)", (rid, *(record.get(k) for k in names))
            )
            self.db.execute(
                "UPDATE runs SET head=?, updated=?,status='active' WHERE id=?",
                (record["step"], time.time(), rid),
            )

    def history(self, rid, start=0, end=2**60):
        return [
            dict(x)
            for x in self.db.execute(
                "SELECT * FROM steps WHERE run=? AND step BETWEEN ? AND ? ORDER BY step", (rid, start, end)
            )
        ]

    def checkpoints(self, rid):
        return [
            dict(x) for x in self.db.execute("SELECT * FROM snapshots WHERE run=? ORDER BY step", (rid,))
        ]

    def checkpoint(self, rid, step, state, reason="auto"):
        import torch

        existing = self.db.execute("SELECT * FROM snapshots WHERE run=? AND step=?", (rid, step)).fetchone()
        if existing:
            path = self.path(existing["file"])
            if path.exists() and digest_file(path) == existing["digest"]:
                if reason == "manual":
                    with self.db:
                        self.db.execute(
                            "UPDATE snapshots SET reason=? WHERE run=? AND step=?", (reason, rid, step)
                        )
                return
            raise ValueError("快照校验失败，保留原文件供检查。")
        relative = f"snapshots/{rid}/{step:09d}.pt"
        path = self.path(relative)
        with atomic_file(path) as f:
            torch.save(state, f)
        size, digest = path.stat().st_size, digest_file(path)
        with self.db:
            self.db.execute(
                "INSERT INTO snapshots VALUES(?,?,?,?,?,?)", (rid, step, relative, digest, size, reason)
            )

    def nearest(self, rid, step):
        from io import BytesIO

        import torch

        errors = []
        for item in reversed(self.checkpoints(rid)):
            if item["step"] > step:
                continue
            try:
                content = self.path(item["file"]).read_bytes()
                if hashlib.sha256(content).hexdigest() != item["digest"]:
                    raise ValueError("文件校验失败")
                state = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
                if state["step"] != item["step"] or state["run"] != rid:
                    raise ValueError("快照来源不符")
                return state, errors
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                errors.append(f"{item['step']} · {exc}")
        raise ValueError("找不到可用的完整快照。" + " / ".join(errors))

    def save_observation(self, rid, step, kind, params, result):
        oid = new_id()
        relative = f"results/{rid}/{oid}.npz"
        file = self.path(relative)
        store_result(file, result)
        with self.db:
            self.db.execute(
                "INSERT INTO observations VALUES(?,?,?,?,?,?,?,?)",
                (oid, rid, step, kind, time.time(), json_text(params), relative, digest_file(file)),
            )
        return oid

    def observations(self, rid=None):
        q = "SELECT * FROM observations"
        rows = self.db.execute(
            q + (" WHERE run=?" if rid else "") + " ORDER BY created DESC", (rid,) if rid else ()
        )
        return [{**dict(x), "params": json.loads(x["params"])} for x in rows]

    def observation(self, oid):
        item = self.db.execute("SELECT * FROM observations WHERE id=?", (oid,)).fetchone()
        if not item:
            raise KeyError("未知分析记录。")
        p = self.path(item["file"])
        if digest_file(p) != item["digest"]:
            raise ValueError("分析结果校验失败。")
        return read_result(p)

    def save_study(self, study):
        now = time.time()
        with self.db:
            self.db.execute(
                """INSERT INTO studies VALUES(?,?,?,?,?,?)
                             ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,
                             title=excluded.title,status=excluded.status,payload=excluded.payload""",
                (study["id"], now, now, study["title"], study["status"], json_text(study)),
            )

    def studies(self):
        return [
            json.loads(r[0]) for r in self.db.execute("SELECT payload FROM studies ORDER BY updated DESC")
        ]

    def study(self, sid):
        row = self.db.execute("SELECT payload FROM studies WHERE id=?", (sid,)).fetchone()
        if row is None:
            raise KeyError("没有该批量实验。")
        return json.loads(row[0])
