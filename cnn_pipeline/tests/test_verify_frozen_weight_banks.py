"""Mutation checks for independently calculated physical bank addresses."""

import copy

import pytest
import torch

from frozen_ptq_to_netprog import convert
from fpga_model.netprog import pack_model
from test_inspect_frozen_artifacts import artifacts  # noqa: F401
from verify_frozen_weight_banks import verify


@pytest.fixture
def packed_fixture(artifacts):
    root, ptq, q, weights, save = artifacts
    canonical = dict(weights)
    conv = canonical["features.0.weight"].clone()
    conv[0, 0, 0, 0], conv[0, 0, 0, 1] = 17, -23
    canonical["features.0.weight"] = conv
    fc1 = canonical["classifier.1.weight"].clone()
    fc1[0] = torch.arange(288, dtype=torch.int16).remainder(127).to(torch.int8)
    canonical["classifier.1.weight"] = fc1
    save(q, canonical)
    return pack_model(convert(ptq, source_root=root)), canonical


def test_all_addresses_and_padding(packed_fixture):
    packed, canonical = packed_fixture
    result = verify(packed, canonical)
    assert (result["logical"], result["padded"], result["used_per_bank"]) == (48304, 384, 6086)
    assert result["ranges"] == [("conv1", 0, 53), ("conv2", 54, 485),
                                ("conv3", 486, 1349), ("conv4", 1350, 2501),
                                ("conv5", 2502, 3653), ("fc1", 3654, 5957),
                                ("fc2", 5958, 6085)]


@pytest.mark.parametrize("mutation, error", [
    ("bank", "weight mismatch"),
    ("address", "weight mismatch"),
    ("fc1_order", "weight mismatch"),
    ("padding_weight", "weight mismatch"),
    ("padding_qparams", "invalid padded qparams"),
    ("overlap", "wrong layer address"),
    ("out_of_range", "wrong layer address"),
])
def test_mutations_rejected(packed_fixture, mutation, error):
    original, canonical = packed_fixture
    packed = copy.deepcopy(original)
    if mutation == "bank":
        packed["banks"][1][0] = packed["banks"][0][0]
        packed["banks"][0][0] = 0
    elif mutation == "address":
        packed["banks"][0][0], packed["banks"][0][1] = (
            packed["banks"][0][1], packed["banks"][0][0])
    elif mutation == "fc1_order":
        packed["banks"][0][3654 + 1], packed["banks"][0][3654 + 9] = (
            packed["banks"][0][3654 + 9], packed["banks"][0][3654 + 1])
    elif mutation == "padding_weight":
        packed["banks"][2][5958] = 1
    elif mutation == "padding_qparams":
        packed["layers"][6]["m0"][10] = 0
    elif mutation == "overlap":
        packed["layers"][1]["w_base"] = 53
    else:
        packed["layers"][6]["w_base"] = 8192
    with pytest.raises(ValueError, match=error):
        verify(packed, canonical)
