"""History, checkpoints, recovery, and independent branch semantics."""

import numpy as np
import pytest
import torch

from neuralab.config import mlp
from neuralab.engine.interventions import fork_session
from neuralab.engine.metrics import spectrum
from neuralab.engine.models import weight_module
from neuralab.engine.training import Session
from neuralab.store import Store


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dropout_restart_and_seek(tmp_path, cfg, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cfg["model"] = mlp((8, 8), dropout=0.25)
    cfg["train"].update(device=device)
    db = Store(tmp_path / "dropout")
    a = Session.create(db, cfg)
    assert a.batches == 5
    a.train_steps(8)
    b = Session.create(db, cfg)
    assert b.train_steps(8, cancel=lambda: b.step >= 3) is False
    assert db.run(b.rid)["status"] == "paused"
    db.close()
    db = Store(tmp_path / "dropout")
    try:
        c = Session.open(db, b.rid)
        assert c.step == 3 and c.verification["kind"] == "snapshot"
        c.train_steps(5)
        assert a.state_hash() == c.state_hash()
        for left, right in zip(db.history(a.rid), db.history(c.rid), strict=True):
            for key in ("loss", "lr", "batch_hash", "state_hash", "acc"):
                assert left[key] == right[key]
        hist = Session.open(db, c.rid, step=6)
        assert hist.verification["kind"] == "replayed"
        assert hist.verification["checked"] == 3
        assert hist.verification["max_loss_error"] == 0
        assert hist.verification["reference"] == hist.state_hash()
        with pytest.raises(ValueError, match="历史步骤"):
            hist.train_steps(1)
        hist.snapshot()
        child = fork_session(hist, mode="A")
        assert db.run(child.rid)["parent_step"] == 6
        child.train_steps(4)
        assert db.run(c.rid)["head"] == 8
        assert Session.open(db, c.rid).state_hash() == a.state_hash()
        assert Session.open(db, c.rid, 6).verification["kind"] == "snapshot"
    finally:
        db.close()


def test_corrupt_checkpoint_falls_back_and_invalid_history_is_blocked(session, store):
    cp = store.checkpoints(session.rid)[-1]
    path = store.path(cp["file"])
    path.write_bytes(b"simulated bad checkpoint")
    opened = Session.open(store, session.rid)
    assert opened.verification["kind"] == "replayed"
    assert opened.verification["errors"]
    assert opened.state_hash() == session.state_hash()
    with store.db:
        store.db.execute("UPDATE steps SET state_hash='bad' WHERE run=? AND step=3", (session.rid,))
    suspect = Session.open(store, session.rid)
    assert suspect.verification["kind"] == "failed" and suspect.verification["mismatch"] == 3
    for fn in [suspect.snapshot, suspect.update, lambda: fork_session(suspect)]:
        with pytest.raises(ValueError):
            fn()


def test_dense_vs_factorized_continuation(session, store):
    original = session.state_hash()
    a, b, c = [fork_session(session, mode=m, layer="L3", rank=2) for m in "ABC"]
    x = session.data.x
    with torch.no_grad():
        torch.testing.assert_close(session.net(x), a.net(x), rtol=0, atol=0)
        torch.testing.assert_close(b.net(x), c.net(x), atol=2e-6, rtol=1e-5)
    for i in range(9):
        for branch in [a, b, c]:
            branch.update()
        assert spectrum(weight_module(c.net, "L3").weight)["rank"] <= 2
    for branch in [a, b, c]:
        branch.finish()
        assert Session.open(store, branch.rid).state_hash() == branch.state_hash()
    assert spectrum(weight_module(b.net, "L3").weight)["rank"] > 2
    batch_hashes = [[r["batch_hash"] for r in store.history(branch.rid)] for branch in [a, b, c]]
    assert batch_hashes[0] == batch_hashes[1] == batch_hashes[2]
    assert session.state_hash() == original


def test_subspace_identity_shared_bases_and_replay(store, cfg):
    cfg["model"] = mlp((4,))
    baseline = Session.create(store, cfg)
    n = sum(p.numel() for p in baseline.net.parameters())
    identity = Session.create(store, {**cfg, "subspace": {"identity": True, "dim": n}})
    baseline.update()
    identity.update()
    for a, b in zip(baseline.net.parameters(), identity.net.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=2e-7, rtol=1e-6)
    left, right = [
        Session.create(store, {**cfg, "subspace": {"dim": d, "basis_dim": 8, "seed": 2}}) for d in (3, 8)
    ]
    assert torch.equal(left.sub.basis, right.sub.basis[:, :3])
    np.testing.assert_allclose(right.sub.basis.T @ right.sub.basis, torch.eye(8), atol=1e-6)
    left.train_steps(8)
    assert Session.open(store, left.rid, step=5).verification["kind"] == "replayed"
    assert Session.open(store, left.rid).state_hash() == left.state_hash()


def test_immutable_dataset_and_results(session, store):
    with pytest.raises(ValueError):
        store.path("../outside")
    oid = store.save_observation(session.rid, 8, "test", {}, {"x": np.arange(5)})
    assert np.array_equal(store.observation(oid)["x"], np.arange(5))
    store.path(store.observations()[0]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验"):
        store.observation(oid)
    dataset = store.data_path(session.data.fingerprint())
    data = session.data
    data.x[0, 0] += 1
    with dataset.open("wb") as f:
        data.save(f)
    with pytest.raises(ValueError, match="数据快照"):
        Session.open(store, session.rid)


@pytest.mark.parametrize("subspace", [False, True])
def test_new_workspace_restore_export(store, tmp_path, cfg, subspace):
    from pathlib import Path

    from neuralab.engine.export import export_run
    from neuralab.engine.inspection import inspect
    from neuralab.engine.portable import restore_run

    if subspace:
        cfg["subspace"] = {"dim": 8, "seed": 16}
    original = Session.create(store, cfg)
    original.train_steps(8)
    original_digest = original.state_hash()
    req = {
        "layer": "L2",
        "probe": {"directions": 3},
        "operations": [{"kind": "mask", "indices": [1], "layer": "L2"}],
    }
    analysis = inspect(original, req)
    full = Path(export_run(original, root=tmp_path, result=analysis))
    shallow = Path(export_run(original, root=tmp_path, include_data=False))
    other = Store(tmp_path / "imported")
    try:
        restored = restore_run(other, full)
        assert restored.rid != original.rid
        assert restored.verification["kind"] == "snapshot"
        assert restored.state_hash() == original_digest
        check = Session.open(other, restored.rid, 6)
        assert check.verification["kind"] == "replayed" and check.verification["steps"] == 6
        oid = other.observations(restored.rid)[0]["id"]
        loaded = other.observation(oid)
        assert loaded["run"] == restored.rid
        np.testing.assert_array_equal(
            loaded["metrics"]["modified"]["logits"], analysis["metrics"]["modified"]["logits"]
        )
        original.train_steps(4)
        restored.train_steps(4)
        assert original.state_hash() == restored.state_hash()
        with pytest.raises(ValueError, match="缺少"):
            restore_run(other, shallow)
        (full / "state.pt").write_bytes(b"simulated-bad")
        with pytest.raises(ValueError, match="校验"):
            restore_run(other, full)
    finally:
        other.close()
