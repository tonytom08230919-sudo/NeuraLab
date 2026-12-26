"""JSON lines over private QProcess pipes. Arrays use per-client local NPZ files."""

from __future__ import annotations

import json
import queue
import sys
import threading
import traceback

from .config import json_text, lab_root
from .store import new_id, store_result


def serve(token):
    if not token.isalnum():
        raise ValueError("无效工作进程令牌。")
    sink = sys.stdout.buffer
    sys.stdout = sys.stderr  # model prints must never be parsed as messages
    folder = lab_root() / "ipc" / token
    folder.mkdir(parents=True, exist_ok=True)
    commands = queue.Queue()
    closing = threading.Event()
    cancelled = set()

    def read():
        try:
            for raw in sys.stdin.buffer:
                msg = json.loads(raw.decode("utf-8"))
                if msg["op"] == "cancel":
                    cancelled.add(msg.get("id"))
                elif msg["op"] == "quit":
                    break
                else:
                    commands.put(msg)
        finally:
            closing.set()
            commands.put(None)

    def send(rid, event, data):
        msg = {"id": rid, "event": event}
        try:
            line = json_text({**msg, "data": data})
        except TypeError:
            line = None
        if line is None or len(line) > 100_000:
            key = new_id() + ".npz"
            store_result(folder / key, data, durable=False)
            line = json_text({**msg, "file": key})
        sink.write(line.encode("utf-8") + b"\n")
        sink.flush()

    threading.Thread(target=read, name="commands", daemon=True).start()
    from .engine.lab import Laboratory
    from .engine.models import NeedsTrust

    lab = Laboratory()
    send(0, "ready", lab.action("info", {}))
    try:
        while not closing.is_set():
            msg = commands.get()
            if msg is None:
                break
            rid = msg["id"]
            try:

                def stop(job=rid):
                    return closing.is_set() or job in cancelled

                if msg["op"] in ("library_backup", "library_restore"):
                    from . import backup

                    def tick(i, total, job=rid):
                        if i == total or i % max(1, total // 200) == 0:
                            send(job, "progress", {"done": i, "total": total})

                    args = msg["args"]
                    if msg["op"] == "library_backup":
                        result = backup.create(
                            lab.store.root, args["dest"], connection=lab.store.db, tick=tick, stop=stop
                        )
                    else:
                        from pathlib import Path

                        if Path(args["dest"]).resolve().is_relative_to(lab.store.root):
                            raise ValueError("请选择当前实验库以外的还原目录。")
                        result = backup.restore(args["archive"], args["dest"], tick=tick, stop=stop)
                else:
                    result = lab.action(
                        msg["op"],
                        msg.get("args", {}),
                        lambda ev, d, rid=rid: send(rid, ev, d),
                        stop,
                    )
                send(rid, "ok", result)
            except NeedsTrust as exc:
                send(rid, "trust", {"path": exc.path, "sha256": exc.digest})
            except InterruptedError as exc:
                send(rid, "cancelled", str(exc))
            except Exception as exc:  # noqa: BLE001 - return model exceptions over the pipe
                send(
                    rid,
                    "error",
                    {"message": str(exc) or type(exc).__name__, "trace": traceback.format_exc()},
                )
            finally:
                cancelled.discard(rid)
    finally:
        lab.close()


if __name__ == "__main__":
    serve(sys.argv[1])
