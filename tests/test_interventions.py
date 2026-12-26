"""Check actual tensor values, gradients and counterfactual predictions."""

import math

import numpy as np
import pytest
import torch

from neuralab.config import mlp
from neuralab.engine.inspection import inspect, trace_sample
from neuralab.engine.interventions import fork_session, prepare, quantize
from neuralab.engine.metrics import paired_metrics, perturb, spectrum
from neuralab.engine.models import weight_module
from neuralab.engine.scans import ablations, rank_scan
from neuralab.engine.training import Session


def test_svd_and_data_projection_cpu_gpu(store, cfg):
    cfg["data"].update(kind="plane", dim=64, n=256)
    cfg["model"] = mlp((64, 64))
    cfg["train"]["device"] = "auto"
    s = Session.create(store, cfg)
    s.train_steps(24)
    state = s.state_hash()
    q = s.data.plane.astype("float64")
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-7)
    ref = weight_module(s.net, "L2").weight.cpu().detach().numpy().astype("float64")
    x = s.data.x.to(s.device)
    svd = prepare(s.net, [{"kind": "rank", "layer": "L2", "rank": 2}], s.data)
    projected = prepare(s.net, [{"kind": "project", "layer": "L2"}], s.data)
    w2 = weight_module(svd.net, "L2").weight.detach()
    wp = weight_module(projected.net, "L2").weight.detach()
    np.testing.assert_allclose(wp.cpu(), (ref @ q) @ q.T, atol=1.0e-7)
    assert spectrum(wp)["rank"] == spectrum(w2)["rank"] == 2
    error = np.linalg.norm(ref - w2.cpu().double().numpy()) ** 2
    tail = np.square(np.linalg.svd(ref, compute_uv=False)[2:]).sum()
    assert math.isclose(error, tail, rel_tol=1.0e-7)
    assert math.isclose(svd.log[0]["tail_sq"], tail, rel_tol=1.0e-11)
    with torch.no_grad():
        torch.testing.assert_close(projected.net(x), s.net(x), rtol=1.0e-5, atol=1.0e-5)
        xp, r = perturb(x, s.data, {**cfg["probe"], "space": "normal", "epsilon": 0.5}, np.arange(len(x)))
        torch.testing.assert_close(projected.net(xp[:, 0]), projected.net(x), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(r, torch.full_like(r, 0.5), atol=1.0e-5, rtol=1.0e-5)
        for src in [s.net, svd.net, projected.net]:
            h = x.cpu().double().numpy()
            for layer in ["L2", "L3", "L4"]:
                op = weight_module(src, layer)
                h = h @ op.weight.cpu().double().numpy().T + op.bias.cpu().double().numpy()
                if layer != "L4":
                    h = np.tanh(h)
            np.testing.assert_allclose(src(x).cpu().numpy(), h, atol=1e-5, rtol=1.0e-5)
    assert s.state_hash() == state
    assert Session.open(store, s.rid).state_hash() == state


def test_paired_samples_reorder_and_direction_replay(session):
    opts = {"epsilon": 1.1, "directions": 11, "jacobian": True}
    full = paired_metrics(session, options=opts)
    part = paired_metrics(session, options={**opts, "max_samples": 7, "directions": 5})
    row_ids = [list(full["rows"]).index(i) for i in part["rows"]]
    for name in ("noisy_pred", "actual_radii", "flips"):
        np.testing.assert_array_equal(part["clean"][name], full["clean"][name][row_ids, :5])
    assert full["base"]["jacobian"] > 0
    assert full["base"]["radius"] == pytest.approx(1.1, abs=1e-6)
    pos, direction = np.argwhere(full["clean"]["flips"])[0]
    request = {
        "layer": "L3",
        "probe": opts,
        "sample": {
            "row": int(full["rows"][pos]),
            "draw": {"params": full["params"], "index": int(direction)},
        },
    }
    trace = inspect(session, request)["trace"]
    assert trace["perturbed"]["pred"] == full["clean"]["noisy_pred"][pos, direction]
    assert trace["base"]["pred"] != trace["perturbed"]["pred"]
    assert trace["input_delta"] == pytest.approx(1.1, abs=1e-6)
    assert full["originally_correct"]["base"]["n"] == sum(full["clean"]["correct"])


def test_single_weight_gradient_and_undo(session):
    s = session
    baseline = inspect(s, {"layer": "L2"})
    row = int(baseline["trace"]["row"])
    op = weight_module(s.net, "L2")
    before = op.weight[2, 0].item()
    analytic = baseline["trace"]["base"]["grad"]["weight"][2, 0]
    x = s.data.x[row : row + 1]
    h = 0.0001
    scores, points = [], []
    for v in [before - h, before + h]:
        edit = prepare(s.net, [{"kind": "weight", "layer": "L2", "row": 2, "col": 0, "value": v}], s.data)
        assert edit.log[0]["before"] == before
        # Measure the actual rounded FP32 edit, then use FP64 for the difference.
        points.append(weight_module(edit.net, "L2").weight[2, 0].item())
        logits = edit.net.double()(x.double())[0].detach().numpy()
        scores.append(logits[baseline["trace"]["target"]] - logits[baseline["trace"]["ref"]])
    assert (scores[1] - scores[0]) / (points[1] - points[0]) == pytest.approx(float(analytic), abs=2e-7)
    assert op.weight[2, 0].item() == before
    s.train_steps(2)
    assert baseline["base"]["w"][2, 0] == before  # saved arrays do not alias live CPU parameters


def test_neuron_removal_mask_patch_and_position(session):
    s = session

    def view(kind, indices):
        return prepare(s.net, [{"kind": kind, "layer": "L2", "indices": indices}], s.data)

    masked, deleted = view("mask", [2, 4]), view("delete", [2, 4])
    torch.testing.assert_close(masked.net(s.data.x), deleted.net(s.data.x), atol=1.0e-6, rtol=1.0e-6)
    assert sum(p.numel() for p in masked.net.parameters()) - sum(
        p.numel() for p in deleted.net.parameters()
    ) == 2 * (2 + 1 + 8)
    branch = fork_session(s, mode="edit", operations=deleted.log)
    branch.train_steps(2)
    assert weight_module(Session.open(s.store, branch.rid).net, "L3").in_features == 6
    full = view("patch", list(range(8)))
    obs = trace_sample(s, full, "L2", {"delta": {"0": 1.0}})
    np.testing.assert_allclose(obs["base"]["logits"], obs["edit"]["logits"], atol=1.0e-6)
    assert obs["recovery"] == pytest.approx(1.0)
    x = s.data.x[:9]
    torch.testing.assert_close(full.predict(x, s.net, x), s.net(x))
    with pytest.raises(ValueError):
        fork_session(s, mode="edit", operations=full.log)


def test_weight_noise_bias_quantization_and_zero_rank(session):
    s = session
    ops = [
        {"kind": "bias", "layer": "L2", "row": 2, "value": -3.0},
        {"kind": "noise", "layer": "L2", "sigma": 0.07, "seed": 6},
        {"kind": "quant", "layer": "L2", "bits": 3},
    ]
    left, right = [prepare(s.net, ops, s.data) for _ in range(2)]
    assert torch.equal(left.net(s.data.x), right.net(s.data.x))
    l = weight_module(left.net, "L2")
    assert l.bias[2].item() == -3.0 and l.weight.unique().numel() <= 7
    assert left.log[2]["scale"] > 0
    w = l.weight
    for dtype in ["fp16", "bf16"]:
        actual, _ = quantize(w, dtype)
        assert actual.dtype == w.dtype
    zero = prepare(s.net, [{"kind": "rank", "rank": 0, "layer": "L2"}], s.data)
    assert spectrum(weight_module(zero.net, "L2").weight)["rank"] == 0
    result = rank_scan(s, {"layer": "L3", "ranks": [0, 1, 2]})
    assert result["rows"][-1]["energy"] == pytest.approx(1.0)
    assert result["rows"][-1]["changed"] == 0
    factored = fork_session(s, mode="C", layer="L3", rank=1)
    costs = rank_scan(factored, {"layer": "L3", "ranks": [1]})
    assert costs["rows"][0]["storage"] == sum(p.numel() for p in factored.net.parameters())
    baseline = costs["rows"][-1]
    assert baseline["baseline"] and baseline["layout"] == "factors"
    assert baseline["tail_sq"] == 0 and baseline["changed"] == 0
    assert baseline["measured_weights"] == baseline["storage"] == costs["count"]
    assert costs["costs"][-1]["timings_ms"] == costs["baseline_cost"]["timings_ms"]
    direct = paired_metrics(factored)
    np.testing.assert_array_equal(costs["samples"]["logits"][-1], direct["clean"]["logits"])
    np.testing.assert_array_equal(costs["samples"]["flips"][-1], direct["clean"]["flips"])


def test_serialization_limit_counts_shared_weights_and_buffers(monkeypatch):
    from neuralab.engine import cost

    layer = torch.nn.Linear(3, 3)
    model = torch.nn.Sequential(layer, layer)
    model.register_buffer("buf", torch.zeros(5))
    monkeypatch.setattr(cost, "_FILE_LIMIT", 2 * (9 + 3) * 4)
    estimate = cost.model_cost(model, torch.randn(2, 3), repeats=1)
    assert estimate["weights"] == 12 and estimate["bytes"] == 48
    assert estimate["file_bytes"] is None


@pytest.mark.parametrize(
    "nonlinear,expected,interaction",
    [(True, [0.5, 0.5, 0.5, -0.5], 1.0), (False, [1.5, 0.5, 0.5, -0.5], 0.0)],
)
def test_interaction_formula(store, cfg, tmp_path, nonlinear, expected, interaction):
    path = tmp_path / "exact.npz"
    np.savez(
        path,
        x=np.tile([[1, 1], [1, 0], [0, 1]], (3, 1)),
        y=[0, 1, 1] * 3,
        split=np.repeat(["train", "val", "test"], 3),
    )
    cfg["data"] = {"kind": "numpy", "path": str(path)}
    cfg["model"] = {
        "kind": "graph",
        "layers": [{"type": "identity"}]
        + ([{"type": "dense", "units": 1, "activation": "relu"}] if nonlinear else [])
        + [{"type": "dense", "units": 2}],
    }
    s = Session.create(store, cfg)
    with torch.no_grad():
        if nonlinear:
            hidden = weight_module(s.net, "L2")
            hidden.weight.fill_(-1.0)
            hidden.bias.fill_(1.0)
        out = weight_module(s.net, "L3" if nonlinear else "L2")
        out.weight.zero_()
        out.bias.zero_()
        out.weight[1].fill_(-1.0 if nonlinear else 1.0)
        out.bias[1] = 0.5 if nonlinear else -0.5
    res = ablations(s, {"layer": "L1", "row": 3})
    np.testing.assert_allclose(res["margin"][:, 0], expected)
    np.testing.assert_array_equal(res["pred"][:, 0], [1, 1, 1, 0])
    assert res["signed"][0, 1] == interaction
    assert res["pairs"] == 1 and res["lookup"][0, 1] == 3
    all_rows = ablations(s, {"layer": "L1"})
    assert all_rows["margin"][0, 1] != all_rows["margin"][1, 1]


def test_full_vs_subscan(store, cfg):
    cfg["model"] = mlp((64, 24))
    model = Session.create(store, cfg)
    model.train_steps(6)
    units = [1, 4, 6, 7, 15, 21, 31, 63]
    opts = {"layer": "L2", "probe": {"directions": 2}}
    all_rows = ablations(model, opts)
    part = ablations(model, {**opts, "units": units})
    assert (all_rows["pairs"], part["pairs"], part["total_pairs"]) == (2016, 28, 2016)
    for key in ("absolute", "signed"):
        np.testing.assert_allclose(part[key], all_rows[key][np.ix_(units, units)], atol=1e-6)
    np.testing.assert_allclose(
        part["flip"][part["lookup"]], all_rows["flip"][all_rows["lookup"][np.ix_(units, units)]]
    )
    singles = ablations(model, {**opts, "units": units, "pairs": False})
    assert singles["lookup"][0, 1] == -1 and np.isnan(singles["signed"][0, 1])


def test_dynamic_edits_and_mask_respect_operation_order(session):
    from neuralab.engine.inspection import inspect

    change = {"layer": "L2", "kind": "set", "indices": [0], "value": 5.0}
    mask = {"layer": "L2", "kind": "mask", "indices": [0]}
    for operations, expected in (([change, mask], 0.0), ([mask, change], 5.0)):
        trace = inspect(session, {"layer": "L2", "operations": operations})["trace"]
        assert trace["edit"]["features"]["L2"]["value"][0] == expected
