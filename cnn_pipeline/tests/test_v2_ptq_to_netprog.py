"""V2 conversion only. Set V2_ML_ROOT for real artifact tests."""
import copy
import json

import pytest
import torch

from fpga_model.netprog import pack_model
from test_inspect_v2_artifacts import artifacts, root  # noqa: F401
import v2_ptq_to_netprog as adapter


@pytest.fixture(scope="module")
def model(root):
    return adapter.convert(root)


def hw_to_chw():
    return [channel*9 + y*3 + x for y in range(3) for x in range(3) for channel in range(40)]


def test_independent_fc1_indices():
    x = torch.arange(64*360).reshape(64, 360)
    order = hw_to_chw()
    assert sorted(order) == list(range(360))
    mapped = adapter._fc1_rows(x)
    assert torch.equal(mapped, x[:, order])
    assert not torch.equal(mapped[:, order], mapped)
    with pytest.raises(ValueError, match="FC1"):
        adapter._fc1_rows(x[:, :288])


def test_all_parameters_and_geometry(model, artifacts):
    _, q, _, weights, _ = artifacts
    assert model["input"] == {"h":48, "w":48, "c":3}
    layers = model["layers"]
    assert [r["name"] for r in layers] == [f"conv{i}" for i in range(1,7)] + ["fc1","fc2"]
    assert [r["c_out"] for r in layers] == [8,16,16,24,32,40,64,10]
    assert [r["c_in"] for r in layers] == [3,8,16,16,24,32,360,64]
    assert [r["name"] for r in layers if r["pool"]] == ["conv2","conv4","conv5","conv6"]
    scale = q["activation_scales"]["input"]
    for i, (r, p) in enumerate(zip(layers, q["layers"], strict=True)):
        w = weights[p["name"]+".weight"]
        assert w.dtype == torch.int8
        expected = w[:, hw_to_chw()] if i == 6 else w.flatten(1)
        assert r["weights"] == expected.tolist()
        assert r["bias_q"] == p["bias_q"] and r["m0"] == p["M0"] and r["n"] == p["n"]
        assert r["relu"] == [int(i < 7)] * r["c_out"]
        assert p["s_x"] == scale
        scale = p["s_y"]
    assert sum(len(row) for r in layers for row in r["weights"]) == 49240


def test_pack_once(model):
    packed = pack_model(model)
    assert packed["weight_end"] == 6203
    assert [p["w_base"] for p in packed["layers"]] == [0,27,171,459,891,1755,3195,6075]
    last = packed["layers"][-1]
    assert (last["tiles"], last["last_rows"]) == (2,2)
    assert len(model["layers"][-1]["weights"]) == 10
    assert last["weights"][10:] == [[0]*64]*6
    for field, value in [("bias_q",0), ("m0",65536), ("n",1), ("relu",0)]:
        assert last[field][10:] == [value]*6
    for lane, bank in enumerate(packed["banks"]):
        expected = []
        for r in model["layers"]:
            for row in r["weights"][lane::8]:
                expected.extend(v % 256 for v in row)
        if lane >= 2:
            expected.extend([0]*64)
        assert len(expected) == 6203
        assert bank[:6203] == expected


@pytest.mark.parametrize("key", ["weights","bias_q","m0","n","relu"])
def test_forbid_prepadded_or_missing_lanes(model, artifacts, key):
    bad = copy.deepcopy(model)
    values = bad["layers"][-1][key]
    checked = adapter.inspector.validate(*artifacts)
    values.extend([values[0]]*6)
    with pytest.raises(ValueError, match="fc2"):
        adapter._check_loader(bad, checked)
    del values[9:]
    with pytest.raises(ValueError, match="fc2"):
        adapter._check_loader(bad, checked)


@pytest.mark.parametrize("field", ["s_x","bias_q","M0","n","pool_after","order","dtype"])
def test_inconsistent_snapshot(artifacts, monkeypatch, field):
    snapshot = copy.deepcopy(artifacts)
    _, q, _, weights, _ = snapshot
    row = q["layers"][0]
    if field == "s_x":
        row[field] *= 2
    elif field == "pool_after":
        row[field] = True
    elif field == "order":
        q["layers"].reverse()
    elif field == "dtype":
        weights["0.weight"] = weights["0.weight"].to(torch.uint8)
    else:
        row[field][0] += 1
    monkeypatch.setattr(adapter.inspector, "inputs", lambda _: snapshot)
    with pytest.raises(ValueError):
        adapter.convert(None)


def test_invalid_identity_no_output(tmp_path):
    inputs = tmp_path/"input"
    inputs.mkdir()
    (inputs/adapter.inspector.MANIFEST).write_text("{}")
    dest = tmp_path/"out.json"
    with pytest.raises(ValueError, match="hash mismatch"):
        adapter.write_model(inputs, dest)
    assert not dest.exists()


def test_publication_guards(tmp_path):
    inputs = tmp_path/"ml"
    inputs.mkdir()
    checkout = tmp_path/"stage2"
    checkout.mkdir()
    (checkout/".git").touch()
    alias = tmp_path/"link"
    alias.symlink_to(inputs, target_is_directory=True)
    for parent in (inputs, checkout, alias):
        with pytest.raises(ValueError, match="protected|unsafe"):
            adapter.write_model(inputs, parent/"out.json")
    assert not (inputs/"out.json").exists()
    existing = tmp_path/"existing.json"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        adapter.write_model(inputs, existing)
    assert existing.read_bytes() == b"keep"


def test_publication_race(tmp_path, monkeypatch):
    dest = tmp_path/"model.json"
    link = adapter.os.link

    def concurrent_create(source, target):
        dest.write_bytes(b"other writer")
        link(source, target)

    monkeypatch.setattr(adapter.os, "link", concurrent_create)
    monkeypatch.setattr(adapter, "convert", lambda _: {})
    with pytest.raises(FileExistsError):
        adapter.write_model(tmp_path/"ml", dest)
    assert dest.read_bytes() == b"other writer"


def test_model_roundtrip(root, model, tmp_path):
    dest = tmp_path/"model.json"
    adapter.write_model(root, dest)
    assert json.loads(dest.read_text()) == model
    assert adapter.load_model(dest)["_weight_end"] == 6203
