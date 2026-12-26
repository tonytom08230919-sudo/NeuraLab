"""Audit a copy of the complete demo archive. Optional retraining never touches the working library."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from neuralab.audit import audit
from neuralab.backup import restore, verify
from neuralab.config import ROOT
from neuralab.engine.data import Samples
from neuralab.engine.reproduction import audit_totals, compare_task
from neuralab.engine.runtime import core_digest
from neuralab.store import Store, save_json


def verify_restored(folder):
    report = audit(folder)
    stats = {
        "calculation_sources_sha256": core_digest(),
        "verified_runs": list(report["runs"]),
        "measurements": sum(r["raw_measures_checked"] for r in report["studies"].values()),
    }
    lib = Store(folder)
    try:
        keys = [row[0] for row in lib.db.execute("SELECT DISTINCT dataset FROM runs")]
        for key in keys:
            Samples.load(lib.data_path(key), expected=key)
        stats["datasets"] = len(keys)
        repeats = {}
        for (payload,) in lib.db.execute("SELECT payload FROM studies WHERE status='done'"):
            rpt = json.loads(payload)
            if not rpt.get("reproduction_of"):
                continue
            src = lib.study(rpt["reproduction_of"])
            orig = {t["id"]: t for t in src["tasks"]}
            for task in rpt["tasks"]:
                result = compare_task(lib, orig[task["original_task"]], task)
                if result != task["comparison"] or result["status"] != "match":
                    raise ValueError(f"复验比较不符 {task['id']} {result}")
                task["comparison"] = result
            repeats[rpt["id"]] = audit_totals(rpt)
        stats["comparisons"] = repeats
    finally:
        lib.close()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, nargs="?", default=ROOT / "backups" / "NeuraLab-1.0.0-library.zip"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "library_check.json")
    parser.add_argument("--repeat", help="可选，完整原计划编号。在临时副本中重新执行并比较结果。")
    args = parser.parse_args()
    result = verify(args.archive)
    result["path"] = args.archive.name
    print("verified", result, flush=True)
    with tempfile.TemporaryDirectory(prefix="neuralab-verification-") as td:
        folder = Path(td) / "实验库副本"
        restored = restore(args.archive, folder)
        if any(restored[k] != result[k] for k in ("counts", "files", "unpacked")):
            raise ValueError("还原后的记录数量有变化。")
        result.update(restored=True, **verify_restored(folder))
        if args.repeat:
            check = Path(td) / "repeat.json"
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-m",
                    "examples.reproduce",
                    args.repeat,
                    "--home",
                    str(folder),
                    "--out",
                    str(check),
                ],
                cwd=ROOT,
                check=True,
            )
            report = json.loads(check.read_text("utf8"))
            if report["run_environment"]["calculation_sources_sha256"] != core_digest():
                raise ValueError("复验未使用当前计算代码。")
            result["repeat_in_temporary_library"] = report
    save_json(args.out, result)
    print("OK", args.out, core_digest(), flush=True)


if __name__ == "__main__":
    main()
