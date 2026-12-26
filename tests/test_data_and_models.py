"""Adapter contract, import rejection, frozen transformations and call identity."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from neuralab.config import cnn, mlp
from neuralab.engine.data import Samples, file_digest, make_samples
from neuralab.engine.export import export_run, verify_export
from neuralab.engine.inspection import inspect
from neuralab.engine.interventions import prepare
from neuralab.engine.lab import Laboratory
from neuralab.engine.models import (
    TRUSTED,
    NeedsTrust,
    authorize,
    build,
    load_weights,
    weight_module,
)
from neuralab.engine.training import Session


@pytest.mark.parametrize("source", ["moons", "rings", "spirals"])
def test_deterministic_splits_and_off_plane(source):
    cfg = {"kind": "plane", "source": source, "n": 168, "dim": 24}
    a = make_samples(cfg)
    b = make_samples({**cfg, "off_noise": 0.3})
    assert a.fingerprint() == make_samples(cfg).fingerprint()
    assert not torch.equal(a.x, b.x)
    np.testing.assert_allclose(a.x.numpy() @ a.plane, b.x.numpy() @ b.plane, atol=4e-7)
    assert sorted(np.concatenate(list(a.splits.values()))) == list(range(len(a.x)))


def test_csv_groups_and_train_only_standardization(tmp_path):
    path = tmp_path / "forms.csv"
    path.write_text(
        "key,group,x,constant,split,y\n"
        + "\n".join(
            f"row{i},g{i // 2},{i if i < 4 else 2000},3,{s},{i % 2}"
            for i, s in enumerate(["train"] * 4 + ["test"] * 2 + ["val"] * 2)
        ),
        encoding="utf-8-sig",
    )
    cfg = {
        "kind": "csv",
        "path": str(path),
        "label": "y",
        "id": "key",
        "group": "group",
        "split_col": "split",
        "standardize": True,
    }
    rows = make_samples(cfg)
    assert rows.meta["mean"] == [1.5, 3.0]
    assert rows.meta["std"][1] == 1.0
    assert rows.meta["features"] == ["x", "constant"]
    assert rows.ids.tolist() == ["row" + str(i) for i in range(8)]
    assert rows.groups.tolist() == ["g" + str(i // 2) for i in range(8)]
    path.write_text(path.read_text("utf-8-sig").replace("row6,g3", "row6,g1"), encoding="utf-8")
    with pytest.raises(ValueError, match="跨越"):
        make_samples(cfg)


def test_numpy_identifiers_groups_misalignment_and_shapes(tmp_path):
    path = tmp_path / "x.npz"
    ids = np.arange(20) + 20
    src = {"x": np.ones((20, 4)), "y": ids % 2, "ids": ids, "groups": ids // 2}
    cfg = {"kind": "numpy", "path": str(path)}
    np.savez(path, **src, label_ids=ids)
    data = make_samples(cfg)
    assert data.meta["label_ids_verified"]
    for group in set(data.groups):
        assert sum(group in data.groups[ix] for ix in data.splits.values()) == 1
    for invalid in [
        {"label_ids": ids[::-1]},
        {"ids": ids * 0},
        {"x": np.ones((20, 0))},
        {"y": np.ones((2, 10))},
        {"x": np.full((20, 3), np.nan)},
    ]:
        np.savez(path, **{**src, **invalid})
        with pytest.raises(ValueError):
            make_samples(cfg)
    np.save(tmp_path / "x.npy", np.ones((20, 10, 12, 3)))
    np.save(tmp_path / "y.npy", src["y"])
    shape = make_samples(
        {
            "kind": "numpy",
            "path": str(tmp_path / "x.npy"),
            "labels_path": str(tmp_path / "y.npy"),
            "channels_last": True,
        }
    ).shape
    assert shape == (3, 10, 12)


def test_image_folder_conv_position_and_skip_connections(tmp_path, store, cfg):
    folder = tmp_path / "images"
    for j in (0, 1):
        target = folder / str(j)
        target.mkdir(parents=True)
        for i in range(5):
            Image.fromarray(np.full((9, 12), j * 200 + i, dtype=np.uint8)).save(target / f"{i}.png")
    cfg["data"] = {"kind": "images", "path": str(folder), "size": 12, "rgb": True}
    cfg["model"] = cnn(residual=True)
    s = Session.create(store, cfg)
    assert s.data.shape == (3, 12, 12)
    assert s.data.ids[0] == "0/0.png"
    s.train_steps(3)
    req = {
        "layer": "L1",
        "operations": [{"layer": "L1", "kind": "set", "indices": [2], "position": [1, 2], "value": 100.0}],
    }
    r = inspect(s, req)
    assert r["base"]["stats"]["shape"] == [16, 27]
    original = r["trace"]["base"]["features"]["L1"]["value"]
    edited = r["trace"]["edit"]["features"]["L1"]["value"]
    assert edited[2, 1, 2] == 100 and np.count_nonzero(edited != original) == 1
    assert r["metrics"]["base"]["radius"] < cfg["probe"]["epsilon"]
    with pytest.raises(ValueError):
        prepare(s.net, [{"kind": "delete", "layer": "L1", "indices": [3]}], s.data)
    with pytest.raises(ValueError, match="无法连接"):
        build(
            {"kind": "graph", "layers": [{"type": "dense", "units": 3}, {"type": "add", "source": 0}]},
            (2,),
            2,
        )


CUSTOM_MODEL = """
from torch import nn,cat
class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Linear(1,1,bias=False)
        self.shared.weight.data.fill_(2.)
    def forward(self,x):
        z=x+self.shared(self.shared(x))
        return cat((z*0,z),dim=1)
def build_model(input_shape,num_classes):
    return Shared()
TAPS=["shared"]
"""


def test_trusted_module_shared_calls_reference_and_reopen(tmp_path, cfg):
    code = tmp_path / "user_model.py"
    code.write_text(CUSTOM_MODEL, encoding="utf8")
    sample = tmp_path / "scalar.npz"
    np.savez(
        sample,
        x=np.array([[1.0], [-1.0]] * 3),
        y=[1, 0] * 3,
        ids=np.arange(6),
        split=np.repeat(["train", "val", "test"], 2),
    )
    cfg.update(model={"kind": "python", "path": str(code)}, data={"kind": "numpy", "path": str(sample)})
    reference = tmp_path / "reference.npz"
    values = {
        "ids": [2],
        "x": [[1.0]],
        "logits": [[0.0, 5.0]],
        "tap.shared": [[2.0]],
        "tap.shared#2": [[4.0]],
        "classes": ["0", "1"],
        "y": [1],
    }
    np.savez(reference, **values)
    cfg["reference"] = str(reference)
    lab = Laboratory(tmp_path / "working")
    digest = file_digest(code)
    spec = {"config": cfg}
    with pytest.raises(NeedsTrust):
        lab.action("create", spec)
    with pytest.raises(ValueError):
        authorize(code, "not-the-confirmed-source")
    authorize(code, digest)
    try:
        assert max(lab.action("preview_config", spec)["reference"].values()) == 0
        for bad in [
            {"y": [0]},
            {"ids": [3]},
            {"classes": ["1", "0"]},
            {"tap.shared#2": [[3.0]]},
            {"logits": [[0.0, 4.0]]},
        ]:
            np.savez(reference, **{**values, **bad})
            with pytest.raises(ValueError):
                lab.action("preview_config", spec)
        np.savez(reference, **values)
        state = lab.action("create", spec)
        assert state["model"]["parameters"] == 1
        assert [l["name"] for l in state["model"]["layers"]] == ["shared", "shared#2"]
        assert state["run"]["config"]["reference_check"]["sha256"] == file_digest(reference)
        req = {
            "layer": "shared",
            "operations": [{"kind": "patch", "layer": "shared", "indices": [0]}],
            "sample": {"row": 2, "target": 1, "ref": 0, "delta": {"0": 1.0}},
        }
        for _ in range(2):
            trace = lab.action("trace", {"request": req})
            assert [trace[name]["margin"] for name in ("base", "perturbed", "edit")] == [5.0, 10.0, 6.0]
            assert trace["base"]["grad"]["weight"][0, 0] == 4.0
            assert trace["edit"]["features"]["shared#2"]["value"][0] == 4.0
            lab.action("open", {"run": state["run"]["id"]})
        with pytest.raises(ValueError, match="未实际执行"):
            prepare(
                lab.current.net, [{"kind": "mask", "layer": "shared#3", "indices": [0]}], lab.current.data
            ).predict(torch.ones(1, 1))
        code.write_text(CUSTOM_MODEL + "\n# changed", encoding="utf8")
        with pytest.raises(ValueError, match="源码已改变"):
            lab.action("open", {"run": state["run"]["id"]})
    finally:
        TRUSTED.discard((str(code.resolve()), digest))
        lab.close()


def test_saved_weights_and_export_checksums(session, tmp_path):
    req = {"layer": "L3", "operations": [{"kind": "rank", "layer": "L3", "rank": 2}]}
    folder = Path(export_run(session, root=tmp_path, result=inspect(session, req)))
    assert not verify_export(folder)["bad"]
    loaded = Samples.load(folder / "samples.npz", session.data.fingerprint())
    net = build(session.net.spec, loaded.shape, loaded.classes)
    load_weights(net, folder / "weights.safetensors")
    torch.testing.assert_close(net(loaded.x), session.net(loaded.x))
    wrong = build(mlp((7,)), loaded.shape, loaded.classes)
    with pytest.raises(RuntimeError):
        load_weights(wrong, folder / "weights.safetensors")
    with (folder / "analysis.samples.csv").open("a", encoding="utf8") as f:
        f.write("unexpected")
    assert verify_export(folder)["bad"] == ["analysis.samples.csv"]


def test_visual_shared_weights_and_persistent_factors(store, cfg):
    from neuralab.engine.interventions import fork_session

    cfg["model"] = mlp((8, 8, 8))
    cfg["model"]["layers"][3]["share"] = 3
    s = Session.create(store, cfg)
    s.train_steps(5)
    assert weight_module(s.net, "L3") is weight_module(s.net, "L4")
    metadata = s.summary()["model"]
    assert metadata["layers"][3]["shared_with"] == "L3"
    assert metadata["parameters"] == 24 + 72 + 18
    view = prepare(s.net, [{"kind": "weight", "layer": "L3", "row": 0, "col": 0, "value": 5.0}], s.data)
    assert weight_module(view.net, "L4").weight[0, 0].item() == 5.0
    with pytest.raises(ValueError):
        prepare(s.net, [{"kind": "delete", "layer": "L3", "indices": [2]}], s.data)
    child = fork_session(s, mode="C", layer="L4", rank=3)
    child.train_steps(4)
    restored = Session.open(store, child.rid)
    assert weight_module(restored.net, "L3") is weight_module(restored.net, "L4")
    assert restored.state_hash() == child.state_hash()
    invalid = mlp((4, 8))
    invalid["layers"][2]["share"] = 2
    with pytest.raises(ValueError, match="共享层"):
        build(invalid, (2,), 2)


@pytest.mark.parametrize("key", ["L1", "L3"])
def test_cnn_channel_removal_and_resume(store, cfg, tmp_path, key):
    from neuralab.engine.interventions import fork_session

    path = tmp_path / "pixels.npz"
    np.savez(path, x=np.random.default_rng(1).random((30, 1, 16, 16)), y=np.arange(30) % 2)
    cfg.update(model=cnn(), data={"kind": "numpy", "path": str(path)})
    s = Session.create(store, cfg)
    s.train_steps(3)
    edits = {"layer": key, "indices": [2, 4]}
    masked = prepare(s.net, [dict(kind="mask", **edits)], s.data)
    removed = prepare(s.net, [dict(kind="delete", **edits)], s.data)
    torch.testing.assert_close(removed.net(s.data.x), masked.net(s.data.x), rtol=1.0e-5, atol=1.0e-6)
    child = fork_session(s, operations=removed.log)
    assert removed.log[0]["removed"] > 0
    child.train_steps(2)
    loaded = Session.open(store, child.rid)
    assert child.net.sizes == loaded.net.sizes and loaded.state_hash() == child.state_hash()


def test_example_contract_and_weights_drift(tmp_path, cfg):
    import json

    base = Path(__file__).resolve().parents[1] / "examples"
    adapter = base / "residual.py"
    root = base / "fixtures"
    for name, digest in json.loads((root / "checksums.json").read_text("utf8")).items():
        assert file_digest(root / name) == digest
    csv_data = make_samples(
        {
            "kind": "csv",
            "path": str(root / "features.csv"),
            "split_col": "split",
            "label": "label",
            "id": "id",
            "group": "group",
        }
    )
    cfg.update(
        model={"kind": "python", "path": str(adapter)},
        data={"kind": "numpy", "path": str(root / "stripes.npz")},
        weights=str(root / "residual.safetensors"),
        reference=str(root / "reference.npz"),
    )
    lab = Laboratory(tmp_path / "library")
    authorize(adapter, file_digest(adapter))
    try:
        state = lab.action("create", {"config": cfg})
        recorded = state["run"]["config"]
        check = recorded["reference_check"]
        assert set(check["max_errors"]) == {"x", "logits", "tap.shared", "tap.shared#2", "tap.activation#2"}
        assert max(check["max_errors"].values()) < 2e-5
        assert np.array_equal(csv_data.ids, lab.current.data.ids)
        assert lab.current.data.meta["bounds"] == [0.0, 1.0]
        assert np.array_equal(csv_data.splits["val"], lab.current.data.splits["val"])
        lab.current.train_steps(2)
        assert Session.open(lab.store, lab.current.rid, 1).verification["kind"] == "replayed"
        with pytest.raises(ValueError, match="参考核对后"):
            Session.create(lab.store, {**recorded, "weights": ""})
    finally:
        TRUSTED.discard((str(adapter.resolve()), file_digest(adapter)))
        lab.close()


def test_npz_declared_range(tmp_path):
    path = tmp_path / "clamp.npz"
    cfg = {"kind": "numpy", "path": str(path)}
    for invalid in ([1, 0], [0, np.inf], [-2, 0], [1, 2, 3]):
        np.savez(path, x=np.ones((10, 2)), y=np.arange(10) % 2, bounds=invalid)
        with pytest.raises(ValueError, match="bounds"):
            make_samples(cfg)
    np.savez(path, x=np.ones((10, 2)), y=np.arange(10) % 2, bounds=[0, 1])
    with pytest.raises(ValueError, match="标准化"):
        make_samples({**cfg, "standardize": True})


def test_tied_alias_rejection(tmp_path):
    spec = mlp((8, 8, 8))
    spec["layers"][3]["share"] = 3
    model = build(spec, (2,), 2)
    vals = {name: t.clone() for name, t in model.state_dict().items()}
    key = next(k for k in vals if "L4" in k and "weight" in k)
    vals[key] += 1
    path = tmp_path / "wrong.pt"
    torch.save(vals, path)
    with pytest.raises(ValueError, match="共享参数"):
        load_weights(model, path)


@pytest.mark.parametrize("bias", [True, False])
def test_convolution_factor_branch_and_dense_equivalence(cfg, store, bias):
    from neuralab.engine.geometry import materialized
    from neuralab.engine.interventions import fork_session
    from neuralab.engine.metrics import spectrum
    from neuralab.engine.models import matrix
    from neuralab.engine.scans import rank_scan

    root = Path(__file__).resolve().parents[1] / "examples" / "fixtures"
    cfg.update(model=cnn(), data={"kind": "numpy", "path": str(root / "stripes.npz")})
    cfg["model"]["layers"][0].update(stride=2, bias=bias)
    s = Session.create(store, cfg)
    s.train_steps(3)
    x = s.data.x[:7]
    a = s.net(x)
    dense = fork_session(s, mode="B", layer="L1", rank=3)
    low = fork_session(s, mode="C", layer="L1", rank=3)
    f = weight_module(low.net, "L1")
    assert tuple(f.down.weight.shape) == (3, 1, 3, 3) and f.down.stride == (2, 2)
    assert tuple(f.up.weight.shape) == (16, 3, 1, 1) and f.up.stride == (1, 1)
    assert f.down.bias is None and (f.up.bias is not None) == bias
    assert sum(t.numel() for t in f.parameters()) == 3 * (9 + 16) + 16 * bias
    torch.testing.assert_close(dense.net(x), low.net(x), atol=1e-6, rtol=1e-5)
    cost = rank_scan(s, {"layer": "L1", "ranks": [3], "benchmark": True})
    assert cost["rows"][0]["layout"] == "factors"
    assert cost["rows"][0]["measured_weights"] == sum(t.numel() for t in low.net.parameters())
    low.train_steps(4)
    assert spectrum(matrix(f))["rank"] <= 3
    clone = Session.open(store, low.rid, 3)
    assert clone.verification["kind"] == "replayed"
    torch.testing.assert_close(materialized(low.net)(x), low.net(x), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s.net(x), a)
    torch.testing.assert_close(Session.open(store, low.rid).net(x), low.net(x))
