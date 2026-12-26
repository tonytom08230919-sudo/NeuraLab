"""Repeat a completed study with the exact saved datasets and compare independent task records.

The original rows are never modified. Pass --resume with the new ID to continue a paused run.
"""

import argparse
import signal
import time
from pathlib import Path

from PySide6.QtCore import QLockFile

from neuralab.config import lab_root
from neuralab.engine import runtime as rt
from neuralab.engine.reproduction import repeat_plan
from neuralab.engine.studies import run_study
from neuralab.store import Store, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="完整原计划编号。使用 --resume 时填复验编号。")
    parser.add_argument("--home", type=Path, default=lab_root())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (args.home / "lab.sqlite3").is_file():
        raise SystemExit("实验库不存在。")
    lock = QLockFile(str(args.home / "workspace.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(250):
        raise SystemExit("请先关闭同一目录的工作台。")
    rt.setup()
    store = Store(args.home)
    pending_stop = False

    def stop(*_):
        nonlocal pending_stop
        pending_stop = True

    signal.signal(signal.SIGINT, stop)
    try:
        source = store.study(args.id)
        if source["config"]["model"]["kind"] == "python":
            raise SystemExit("自定义 Python 模型请从工作台确认来源后复验。")
        plan = source if args.resume else repeat_plan(source)
        if not plan.get("reproduction_of"):
            raise SystemExit("请指定已建立的复验计划。")
        print("reproduction", plan["id"], "from", plan["reproduction_of"], flush=True)
        last = 0

        def progress(i, n):
            nonlocal last
            if time.monotonic() - last >= 10:
                print(f"{i:.2f}/{n}", flush=True)
                last = time.monotonic()

        if plan["status"] != "done":
            run_study(store, plan, progress, lambda: pending_stop)
        summary = plan.get("comparison", {})
        print(plan["status"], summary, flush=True)
        data = {
            k: plan[k]
            for k in ("id", "reproduction_of", "status", "created", "seeds", "comparison")
            if k in plan
        }
        data["tasks"] = [
            {k: t.get(k) for k in ("id", "run", "seed", "mode", "level", "status", "comparison")}
            for t in plan["tasks"]
        ]
        data["run_environment"] = (
            store.run(plan["tasks"][0]["run"])["env"] if summary.get("reported") else None
        )
        save_json(args.out or Path("reports") / ("reproduction_" + plan["id"] + ".json"), data)
        if plan["status"] != "done":
            print("可使用 --resume", plan["id"], "继续。")
            raise SystemExit(1)
        if summary.get("match") != len(plan["tasks"]):
            raise SystemExit(2)
    finally:
        store.close()
        lock.unlock()


if __name__ == "__main__":
    main()
