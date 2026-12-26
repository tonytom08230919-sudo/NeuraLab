"""Exercise a 4,000-update history across processes, with a non-checkpoint step and a fork."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from neuralab.config import ROOT, default_config, mlp
from neuralab.store import Store, save_json


def train(folder, device):
    import numpy as np
    import torch

    from neuralab.engine import runtime as rt
    from neuralab.engine.training import Session

    rt.setup()
    cfg = default_config()
    cfg.update(name="长期轨迹复验", model=mlp([64, 64], "tanh", 0.15))
    cfg["train"].update(device=device, steps=4000, lr=0.002, interval=100, validate_every=100)
    store = Store(folder)
    try:
        s = Session.create(store, cfg)
        check = {"run": s.rid, "config": s.cfg, "env": rt.environment(s.device)}

        def track(row):
            if row["step"] == 3742:
                check["target_state"] = s.state_hash()
                check["target_loss"] = row["loss"]
                x, _ = s.data.take(s.data.splits["val"], s.device)
                with torch.no_grad():
                    np.save(folder / "observed.npy", s.net(x).cpu().numpy())

        start = time.perf_counter()
        s.train_steps(4000, track)
        check.update(
            elapsed=time.perf_counter() - start,
            final_state=s.state_hash(),
            checkpoints=len(store.checkpoints(s.rid)),
        )
        if check["checkpoints"] != 41 or any(e["step"] == 3742 for e in store.checkpoints(s.rid)):
            raise ValueError("快照间隔与预期不符。")
        save_json(folder / "run.json", check)
    finally:
        store.close()


def replay(folder, output):
    import numpy as np
    import torch

    from neuralab.engine import runtime as rt
    from neuralab.engine.interventions import fork_session
    from neuralab.engine.metrics import spectrum
    from neuralab.engine.models import matrix, weight_module
    from neuralab.engine.training import Session

    rt.setup()
    r = json.loads((folder / "run.json").read_text("utf8"))
    store = Store(folder)
    try:
        # Warm up only the runtime and open the head. The target is not on disk.
        head = Session.open(store, r["run"])
        start = time.perf_counter()
        session = Session.open(store, r["run"], 3742, data=head.data)
        r["open_seconds"] = time.perf_counter() - start
        evidence = r["replay"] = session.verification
        if evidence["kind"] != "replayed" or evidence["from"] != 3700 or evidence["checked"] != 42:
            raise ValueError(evidence)
        x, _ = session.data.take(session.data.splits["val"], session.device)
        with torch.no_grad():
            logits = session.net(x).cpu().numpy()
        before = np.load(folder / "observed.npy", allow_pickle=False)
        np.testing.assert_array_equal(logits, before)
        r.update(logits_max_abs=float(abs(before - logits).max()), rows=len(x))
        if r["target_state"] != session.state_hash():
            raise ValueError("重放状态与连续更新不一致。")
        hidden = [
            name
            for name, node in session.net.layers.items()
            if node.row["type"] == "dense" and node.row.get("units")
        ]
        target = hidden[1]
        fork = fork_session(session, mode="C", layer=target, rank=8)
        fork.train_steps(40)
        r["fork"] = {
            "step": fork.step,
            "layer": target,
            "rank": spectrum(matrix(weight_module(fork.net, target)))["rank"],
            "origin": fork.cfg["branch"]["origin_hash"],
        }
        origin = Session.open(store, r["run"])
        r["original_preserved"] = origin.step == 4000 and origin.state_hash() == r["final_state"]
        if not r["original_preserved"] or r["fork"]["rank"] > 8 or r["fork"]["origin"] != r["target_state"]:
            raise ValueError("分支隔离失败。")
        r["status"] = "ok"
        save_json(output, r)
        print(
            "step 3742 verified",
            r["replay"]["checked"],
            "steps",
            r["logits_max_abs"],
            "max abs",
            r["fork"]["rank"],
            "rank",
        )
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports") / "long_replay.json")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--prepare", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.prepare:
        train(options.prepare, options.device)
        return
    with tempfile.TemporaryDirectory(prefix="neuralab-replay-") as directory:
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "examples.long_replay",
                "--prepare",
                directory,
                "--device",
                options.device,
            ],
            cwd=ROOT,
            check=True,
        )
        replay(Path(directory), options.out)


if __name__ == "__main__":
    main()
