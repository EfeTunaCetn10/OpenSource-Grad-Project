"""Focused conversion and netprog schema checks using tiny synthetic artifacts."""

import copy
import json
import os

import pytest
import torch

from frozen_ptq_to_netprog import convert, load_model, write_model
from test_inspect_frozen_artifacts import artifacts  # noqa: F401


def test_mapping_and_exact_parameters(artifacts):
    root, ptq, q, weights, save = artifacts
    changed = dict(weights)
    for index, (name, tensor) in enumerate(weights.items()):
        changed[name] = torch.full_like(tensor, index - 3)
    modified = copy.deepcopy(q)
    for index, row in enumerate(modified["layers"]):
        row["bias_q"] = [index - 10] * len(row["bias_q"])
        row["M0"] = [65536 + index] * len(row["M0"])
        row["n"] = [index] * len(row["n"])
    save(modified, changed)
    model = convert(ptq, source_root=root)
    assert [layer["name"] for layer in model["layers"]] == [
        "conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2"]
    assert [(layer["c_out"], len(layer["weights"][0])) for layer in model["layers"]] == [
        (16, 27), (24, 144), (32, 216), (32, 288), (32, 288), (64, 288), (10, 64)]
    for index, layer in enumerate(model["layers"]):
        assert layer["weights"] == changed[list(changed)[index]].reshape(
            layer["c_out"], -1).tolist()
        assert layer["bias_q"] == modified["layers"][index]["bias_q"]
        assert layer["m0"] == modified["layers"][index]["M0"]
        assert layer["n"] == modified["layers"][index]["n"]
    assert model["layers"][-1]["relu"] == [0] * 10
    assert [layer["pool"] for layer in model["layers"]] == [1, 1, 0, 1, 1, 0, 0]


def test_fc1_independent_index_mapping_and_roundtrip(artifacts):
    root, ptq, q, weights, save = artifacts
    changed = dict(weights)
    marker = torch.arange(288, dtype=torch.int16).remainder(127).to(torch.int8)
    changed["classifier.1.weight"] = marker.repeat(64, 1)
    save(q, changed)
    output = torch.tensor(convert(ptq, source_root=root)["layers"][5]["weights"],
                          dtype=torch.int8)
    for y, x, c in ((0, 0, 0), (0, 1, 0), (1, 0, 31), (2, 2, 17)):
        hwc = (y * 3 + x) * 32 + c
        chw = (c * 3 + y) * 3 + x
        assert output[0, hwc] == marker[chw]
    assert torch.equal(output.reshape(64, 3, 3, 32).permute(0, 3, 1, 2)
                       .reshape(64, 288), changed["classifier.1.weight"])


def test_fc2_order_and_loader_compatibility(artifacts, tmp_path):
    root, ptq, q, weights, save = artifacts
    changed = dict(weights)
    changed["classifier.3.weight"] = torch.arange(640, dtype=torch.int16).remainder(127).to(
        torch.int8).reshape(10, 64)
    save(q, changed)
    output = tmp_path / "model.json"
    if os.name == "nt":
        model = convert(ptq, source_root=root)
        # Synthetic fixture only. Production publishing needs directory fsync.
        output.write_text(json.dumps(model), encoding="utf-8")
    else:
        model = write_model(ptq, output, source_root=root)
    assert model["layers"][-1]["weights"] == changed["classifier.3.weight"].tolist()
    loaded = load_model(output)
    assert len(loaded["_layers"]) == 7
    assert loaded["_layers"][-1]["relu"][:10] == [0] * 10
    assert loaded["_layers"][-1]["weights"][:10] == model["layers"][-1]["weights"]


def test_determinism_and_invalid_input(artifacts, tmp_path):
    root, ptq, *_ = artifacts
    output = tmp_path / "model.json"
    if os.name == "nt":
        model = convert(ptq, source_root=root)
        assert model == convert(ptq, source_root=root)
        output.write_text(json.dumps(model), encoding="utf-8")
        first = output.read_bytes()
        with pytest.raises(OSError, match="POSIX directory fsync"):
            write_model(ptq, output, source_root=root)
    else:
        write_model(ptq, output, source_root=root)
        first = output.read_bytes()
        write_model(ptq, output, source_root=root)
    assert output.read_bytes() == first
    assert json.loads(first)["name"] == "v3_48_deep_pool_refine"
    with pytest.raises(ValueError, match="outside frozen source directory"):
        write_model(ptq, ptq / "model.json", source_root=root)
    with pytest.raises(ValueError, match="outside frozen source directory"):
        write_model(ptq, ptq.parent / "best.pt", source_root=root)
    (ptq / "statistics.json").write_text("corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        write_model(ptq, output, source_root=root)
    assert output.read_bytes() == first
