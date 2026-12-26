"""Known spectra, identifiable subspaces and unit permutations."""

import numpy as np
import pytest
import torch

from neuralab.config import mlp
from neuralab.engine.geometry import (
    effective_dimension,
    interpolation,
    landscape,
    pca,
    representations,
    trajectory,
)
from neuralab.engine.interventions import fork_session
from neuralab.engine.models import build, weight_module
from neuralab.engine.scans import ablations
from neuralab.engine.training import Session, evaluate


def test_pca_known_plane_fixed_basis_and_endpoint(store, cfg):
    cfg["data"].update(kind="plane", dim=64, n=200)
    s = Session.create(store, cfg)
    s.train_steps(8)
    r = representations(s, {"layer": "input"})
    assert sum(r["var"][:2]) == pytest.approx(1, abs=1e-10)
    basis = r["basis"][:, :2]
    fitted = basis @ basis.T
    plane = s.data.plane @ s.data.plane.T
    np.testing.assert_allclose(fitted, plane, atol=1e-6)
    np.testing.assert_allclose(r["xyz"][:, :2] @ basis.T + r["center"], r["features"], atol=2e-7)
    h = representations(s, {"layer": "L3", "other": s.rid, "other_step": 0})
    assert h["views"] == 2 and h["target"]["step"] == 0
    assert not np.allclose(*np.split(h["features"], 2))
    h.update(data_hash=s.data.fingerprint(), request={"layer": "L3"})
    oid = store.save_observation(s.rid, s.step, "pca", h["request"], h)
    origin = Session.open(store, s.rid, 0)
    projected = representations(origin, {"layer": "L3", "basis_id": oid})
    np.testing.assert_allclose(projected["xyz"], np.split(h["xyz"], 2)[1], atol=1e-6)
    with pytest.raises(ValueError, match="固定主轴"):
        representations(origin, {"layer": "L2", "basis_id": oid})
    assert pca(np.ones((6, 3)))["pr"] == 0


def test_linear_classifier_ggn_against_direct_hessian(store, cfg):
    cfg["model"] = mlp(())
    s = Session.create(store, cfg)
    spec = effective_dimension(s, {"probe": {"max_samples": 8}})
    op = weight_module(s.net, "L2")
    theta = torch.cat((op.weight.detach().flatten(), op.bias.detach())).double().requires_grad_()
    x, y = s.data.take(spec["rows"], "cpu")

    def function(w):
        z = x.double() @ w[:4].view(2, 2).T + w[4:]
        return torch.nn.functional.cross_entropy(z, y)

    h = torch.autograd.functional.hessian(function, theta)
    eigs = np.maximum(np.linalg.eigvalsh(h.numpy())[::-1], 0.0)
    approx = spec["eigenvalues"][0]
    np.testing.assert_allclose(eigs, approx, atol=1e-7)
    nonzero = eigs[eigs > 1e-10, None]
    curve = (nonzero / (nonzero + spec["lambda"][None, :])).sum(0)
    np.testing.assert_allclose(spec["effective"], curve, atol=1e-6)
    assert np.all(np.diff(spec["effective"]) <= 0)
    assert spec["bound"] == 6 and spec["parameters"] == 6


def test_sketch_seed_and_factor_coordinates(session):
    s = fork_session(session, mode="C", layer="L3", rank=2)
    opts = {"layer": "L3", "merged": False}
    initial = effective_dimension(s, opts)
    head = effective_dimension(s, {**opts, "merged": True})
    op = weight_module(s.net, "L3")
    with torch.no_grad():
        scores = s.net(s.data.x)
        op.up.weight.mul_(10)
        op.down.weight.div_(10)
        torch.testing.assert_close(scores, s.net(s.data.x))
    scaled = effective_dimension(s, opts)
    assert scaled["parameters"] == 40 and head["parameters"] == 72
    assert not np.allclose(scaled["effective"], initial["effective"])
    np.testing.assert_allclose(
        head["effective"], effective_dimension(s, {**opts, "merged": True})["effective"], atol=3.0e-5
    )
    approx = [effective_dimension(s, {"sketch": 12, "seed": 9, "repeats": 3}) for _ in range(2)]
    assert approx[0]["curves"].shape[0] == 3
    np.testing.assert_array_equal(approx[0]["curves"], approx[1]["curves"])
    assert np.max(approx[0]["effective"]) <= 12


def test_swapped_equivalent_relus_and_loss_barrier(store, cfg, tmp_path):
    path = tmp_path / "plus_minus.npz"
    np.savez(
        path, x=np.array([[-1.0], [1.0]] * 3), y=[0, 1] * 3, split=np.repeat(["train", "val", "test"], 2)
    )
    cfg["data"] = {"kind": "numpy", "path": str(path)}
    cfg["model"] = mlp((2,), "relu")
    endpoints = []
    for sign in (1, -1):
        net = build(cfg["model"], (1,), 2)
        with torch.no_grad():
            a, b = weight_module(net, "L2"), weight_module(net, "L3")
            a.weight.copy_(torch.tensor([[sign], [-sign]]))
            a.bias.zero_()
            b.weight.copy_(torch.tensor([[0, 0], [sign, -sign]]))
            b.bias.zero_()
        endpoints.append(Session.create(store, cfg, net=net))
    left, right = endpoints
    result = interpolation(left, {"other": right.rid, "align": True, "n": 5})
    np.testing.assert_allclose([row["loss"] for row in result["points"]], np.log1p(np.exp(-1)), atol=1e-7)
    assert result["points"][2]["raw_loss"] == pytest.approx(np.log(2), abs=1e-7)
    assert result["alignment_error"] == 0
    assert result["alignments"]["L2"].tolist() == [1, 0]
    before, after = [ablations(s, {"layer": "L2"}) for s in endpoints]
    np.testing.assert_array_equal(before["margin"][[0, 2, 1, 3]], after["margin"])


def test_loss_surface_and_trajectory(session):
    original = session.state_hash()
    result = landscape(session, {"n": 5, "extent": 0.1, "seed": 4})
    assert interpolation(session, {"other_step": 3, "n": 3})["other_step"] == 3
    assert (
        representations(session, {"layer": "L2", "other": session.rid, "other_step": 2})["target"]["step"]
        == 2
    )
    np.testing.assert_allclose(result["basis"].T @ result["basis"], np.eye(2), atol=1e-6)
    actual = evaluate(session.net, session.data, result["rows"], session.device)
    assert result["loss"][2, 2] == pytest.approx(actual["loss"], abs=1.0e-6)
    assert session.state_hash() == original
    child = fork_session(session, mode="C", layer="L3", rank=2)
    child.train_steps(4)
    out = trajectory(session, {"runs": [child.rid], "points": 5})
    assert len(out["points"]) == 10
    assert out["distance"][0] == pytest.approx(0.0)
    assert len(out["layout"]) == 6
    np.testing.assert_allclose(out["xyz"], (out["weights"] - out["center"]) @ out["basis"])


def test_neighborhood_recall_and_local_covariance():
    from neuralab.neighbors import local_spectrum, neighborhood

    # Anchor has two true neighbors along the x axis; PC1:2 falsely pulls in
    # a remote point differing only in its third coordinate.
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.3, 0.0, 100.0]])
    r = {
        "rows": np.array([8, 6, 7, 4]),
        "ids": np.arange(4),
        "features": np.vstack((x, x[::-1])),
        "xyz": np.vstack((x, x[::-1])),
        "layer": "L1",
        "views": 2,
        "labels": np.array([0, 0, 1, 0]),
    }
    c = neighborhood(r, 0)
    np.testing.assert_allclose(c["pc2"]["overlap"], [0, 0.5, 1])
    np.testing.assert_allclose(c["pc3"]["overlap"], [1, 1, 1])
    local = local_spectrum(r, c, 2)
    assert local["participation_ratio"] == pytest.approx(1)
    assert local["radius"] == 2 and local["same_class"] == 0.5
    for k in (1, 2, 3):
        expected = (
            len(set(np.where(c["original"]["rank"] <= k)[0]) & set(np.where(c["other"]["rank"] <= k)[0]))
            - 1
        )
        assert c["other"]["overlap"][k - 1] == pytest.approx(expected / k)
    np.testing.assert_allclose(neighborhood(r, 4)["other"]["overlap"], c["other"]["overlap"])
    # All identical points must be resolved by original row number, not by label.
    r.update(features=np.zeros((4, 3)), xyz=np.zeros((4, 3)), views=1)
    c = neighborhood(r, 0)
    np.testing.assert_array_equal(c["original"]["rank"], [0, 2, 3, 1])
    assert local_spectrum(r, c, 3)["participation_ratio"] is None
    with pytest.raises(ValueError):
        local_spectrum(r, c, 4)
