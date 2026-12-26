"""Small disposable-device test. No permanent experiments or downloads."""

from __future__ import annotations

import tempfile
from importlib.metadata import version
from pathlib import Path

import torch

from .config import default_config, json_text
from .engine import runtime as rt
from .engine.inspection import inspect
from .engine.training import Session
from .store import Store


def verify():
    rt.setup()
    cfg = default_config()
    cfg["train"].update(steps=5)
    cfg["data"]["n"] = 180
    with tempfile.TemporaryDirectory(prefix="neuralab-check-") as folder:
        store = Store(Path(folder))
        try:
            session = Session.create(store, cfg)
            start = session.state_hash()
            session.train_steps(5)
            sample = session.data.x[:12]
            with torch.no_grad():
                device_y = session.net(sample.to(session.device)).cpu()
            cpu = Session.open(store, session.rid, device="cpu")
            with torch.no_grad():
                cpu_y = cpu.net(sample)
            torch.testing.assert_close(device_y, cpu_y, rtol=1.0e-4, atol=2.0e-5)
            middle = Session.open(store, session.rid, 3)
            view = inspect(
                middle, {"layer": "L3", "operations": [{"layer": "L3", "kind": "rank", "rank": 8}]}
            )
            if (
                view["edit"]["stats"]["rank"] > 8
                or middle.verification["kind"] != "replayed"
                or start == session.state_hash()
            ):
                raise ValueError("训练、降秩或重放校验失败。")
            return {
                **rt.environment(session.device),
                "qt": version("PySide6_Essentials"),
                "device_cpu_max_error": float((device_y - cpu_y).abs().max()),
                "verified_replay_steps": middle.verification["checked"],
                "status": "ok",
            }
        finally:
            store.close()


if __name__ == "__main__":
    print(json_text(verify(), True))
