"""Check arithmetic against the tensors at the actual invocation, including shared and spatial calls."""

from pathlib import Path

import numpy as np
import pytest
import torch

from neuralab.config import cnn
from neuralab.engine.affine import capture_affine
from neuralab.engine.inspection import inspect
from neuralab.engine.training import Session
from neuralab.pathways import decompose


def test_dense_contributions_and_intervention_order(session):
    req = {
        "layer": "L3",
        "sample": {"delta": {"0": 0.22}},
        "operations": [
            {"kind": "rank", "layer": "L3", "rank": 3},
            {"kind": "bias", "layer": "L3", "row": 2, "value": 0.9},
            {"kind": "mask", "layer": "L3", "indices": [2]},
        ],
    }
    result = inspect(session, req)
    t = result["trace"]
    for mode in ("base", "perturbed", "edit"):
        np.testing.assert_array_equal(t[mode]["affine"]["x"], t[mode]["features"]["L2"]["value"])
    f = decompose(result, unit=2)
    assert f["b"]["activation"] == 0
    assert f["b"]["z"] != 0
    assert f["b"]["bias"] == pytest.approx(0.9)
    np.testing.assert_allclose(f["by_input"] + f["by_weight"], f["delta"], atol=1e-14)
    assert abs(f["residual"]) < 2e-6 and f["max_product_error"] < 1e-14
    assert f["a"]["activation"] == pytest.approx(np.tanh(f["a"]["z"]), abs=1e-6)
    p = decompose(result, "input", 2)
    q = decompose(result, "edit", 2)
    assert not p["by_weight"].any() and not q["by_input"].any()
    assert p["delta_z"] + q["delta_z"] == pytest.approx(f["delta_z"])
    del result["trace"]["base"]["affine"]
    with pytest.raises(ValueError, match="旧记录"):
        decompose(result)


def test_structural_deletion_wont_pair_unrelated_units(session):
    req = {"layer": "L3", "operations": [{"kind": "delete", "layer": "L2", "indices": [1]}]}
    result = inspect(session, req)
    with pytest.raises(ValueError, match="形状"):
        decompose(result)


def test_real_convolution_with_padding_stride_and_factors(store, cfg):
    root = Path(__file__).resolve().parents[1] / "examples" / "fixtures"
    cfg.update(model=cnn(), data={"kind": "numpy", "path": str(root / "stripes.npz")})
    cfg["model"]["layers"][0].update(stride=2, rank=3, bias=False)
    session = Session.create(store, cfg)
    result = inspect(
        session,
        {
            "layer": "L1",
            "sample": {"delta": {"0": 0.17}},
            "operations": [{"kind": "weight", "layer": "L1", "row": 4, "col": 4, "value": 0.2}],
        },
    )
    for pos in ((0, 0), (1, 1), (5, 4)):
        p = decompose(result, "full", 4, pos)
        assert p["a"]["factored"] and not p["b"]["factored"]
        for k in ("a", "b"):
            assert not p[k]["bias"] and abs(p[k]["residual"]) < 1e-6
            assert p[k]["valid"].sum() == (4 if not pos[0] else 9)
            np.testing.assert_array_equal(p[k]["coordinates"][4], [0, pos[0] * 2, pos[1] * 2])
    with pytest.raises(ValueError, match="位置"):
        decompose(result, "full", 4, (6, 4))


def test_shared_invocation_is_not_overwritten():
    class TestShared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(2, 2, bias=False)
            self.w.weight.data.copy_(torch.eye(2) * 2)

        def forward(self, x):
            return self.w(self.w(x)) + x

    model = TestShared()
    with capture_affine(model, "w") as first, capture_affine(model, "w#2") as second:
        model(torch.tensor([[2.0, 3.0]]))
    np.testing.assert_array_equal(first["x"], [2.0, 3.0])
    np.testing.assert_array_equal(second["x"], [4.0, 6.0])
    np.testing.assert_array_equal(second["z"], [8.0, 12.0])
    assert not model.w._forward_hooks and not model.w._forward_pre_hooks
