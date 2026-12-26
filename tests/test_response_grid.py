"""Cross-check the batched path against the standalone probe on every measured tensor."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from neuralab.config import cnn, mlp
from neuralab.engine import response
from neuralab.engine.interventions import fork_session
from neuralab.engine.training import Session


def test_input_and_unit_buffers_remain_immutable_under_clipping(session):
    x = session.data.x[:6].clone()
    unit = torch.nn.functional.normalize(torch.randn(6, 4, 2), dim=-1)
    original, directions = x.clone(), unit.clone()
    session.data.meta["bounds"] = (-1, 1)
    for r in (0.0, 1.0, 0.1):
        perturbed, lengths = response.apply_radius(x, session.data, unit, r)
        direct = (original[:, None] + directions * r).clamp(-1, 1)
        assert torch.equal(perturbed, direct)
        assert torch.equal(lengths, (direct - x[:, None]).norm(dim=-1))
        assert torch.equal(x, original) and torch.equal(unit, directions)


def _compare(s, req, monkeypatch):
    state = s.state_hash()
    rng = torch.get_rng_state().clone()
    progress = []
    with (
        patch.object(response, "stable_svd", wraps=response.stable_svd) as svd,
        patch.object(response, "unit_directions", wraps=response.unit_directions) as directions,
    ):
        measured = response.response_map(s, req, progress=lambda i, total: progress.append((i, total)))
    assert svd.call_count == 1
    assert directions.call_count == (1 if len(measured["rows"]) <= 512 else 2)
    assert progress[0][0] == 0 and progress[-1][0] == progress[-1][1]
    assert sorted(set(progress)) == progress
    assert s.state_hash() == state
    assert torch.equal(torch.get_rng_state(), rng)
    monkeypatch.setattr(response, "_graph_grid", response._reference_grid)
    direct = response.response_map(s, req)
    for key in direct:
        if isinstance(direct[key], np.ndarray):
            np.testing.assert_array_equal(measured[key], direct[key], strict=True)
    for name in direct["summary"]:
        np.testing.assert_array_equal(measured["summary"][name], direct["summary"][name], strict=True)
    assert s.state_hash() == state
    return measured


@pytest.mark.parametrize("cache", [True, False])
def test_shared_factorized_layer_across_batches(store, cfg, monkeypatch, cache):
    cfg["data"].update(kind="plane", dim=16, n=1100)
    cfg["model"] = mlp((8, 8, 8))
    cfg["model"]["layers"][3]["share"] = 3
    session = Session.create(store, cfg)
    session.train_steps(2)
    child = fork_session(session, mode="C", layer="L4", rank=3)
    if not cache:
        monkeypatch.setattr(response, "_CACHE_BYTES", 0)
    _compare(
        child,
        {
            "layer": "L4",
            "ranks": [0, 2, 4],
            "radii": [0.3, 0.7],
            "probe": {"space": "normal", "split": "train", "max_samples": 521, "directions": 3},
        },
        monkeypatch,
    )


def test_clipped_perturbations_on_residual_convolution(store, cfg, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples" / "fixtures" / "stripes.npz"
    cfg.update(model=cnn(residual=True), data={"kind": "numpy", "path": str(path)})
    session = Session.create(store, cfg)
    session.data.meta["bounds"] = (0, 1)
    result = _compare(session, {"layer": "L2", "ranks": [0, 2], "radii": [1.0, 4.0]}, monkeypatch)
    assert (result["actual_radii"][-1] < 4).any()


def test_guard_invalid_sizes_cancel_midway_and_reject_nonfinite(session, monkeypatch):
    req = {"layer": "L3", "ranks": [1, 2], "radii": [0.5, 1]}
    for count in (-1, 0, 513):
        with pytest.raises(ValueError, match="方向"):
            response.response_map(session, {**req, "probe": {"directions": count}})
    with monkeypatch.context() as scope, pytest.raises(ValueError, match="1,200"):
        scope.setitem(session.data.splits, "train", np.arange(100))
        response.response_map(
            session,
            {
                "layer": "L3",
                "ranks": list(range(8)),
                "radii": list(range(32)),
                "probe": {"directions": 512, "split": "train"},
            },
        )
    history = []
    state = session.state_hash()
    with pytest.raises(InterruptedError):
        response.response_map(
            session, req, progress=lambda i, total: history.append(i), cancel=lambda: len(history) >= 5
        )
    assert session.state_hash() == state and len(history) == 5
    with torch.no_grad():
        session.net.layers["L2"].op.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="非有限"):
        response.response_map(session, req)


def test_stateful_custom_model_keeps_repeatability_guard(session):
    class Stateful(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            y = self.fc(x) * 0
            y[:, (self.calls // 2) % 2] = 1.0
            return y

    session.net = Stateful().eval()
    with pytest.raises(ValueError, match="干净预测"):
        response.response_map(session, {"layer": "fc", "ranks": [1], "radii": [0.3]})
