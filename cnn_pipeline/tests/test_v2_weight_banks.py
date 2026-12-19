"""Bank mutations are made on temporary copies only."""
import copy

import pytest

from fpga_model.netprog import pack_model
from test_inspect_v2_artifacts import root  # noqa: F401
import generate_v2_weight_banks as gen
import verify_v2_weight_banks as v


@pytest.fixture(scope="module")
def case(root):
    return pack_model(gen.adapter.convert(root)), v.canonical(root)[1]


def test_full_coverage(case):
    packed, tensors = case
    v.check_metadata(packed)
    report = v.verify(packed["banks"], tensors)
    assert [layer["end"] for layer in report["layers"]] == [27,171,459,891,1755,3195,6075,6203]
    assert report["logical"] + report["padding"] + report["unused"] == 65536
    assert report["mismatches"] == 0


@pytest.mark.parametrize("fault,reason", [
    ("byte","conv1"), ("lanes","conv1"), ("conv","conv3"), ("fc1","fc1"),
    ("padding","FC2 padding"), ("tail","unused"), ("overflow","capacity"),
    ("missing","capacity"), ("overlap","offset"), ("gap","offset"),
    ("base_overflow","capacity"), ("padded_bias","padded parameters")])
def test_corruption(case, fault, reason):
    packed, tensors = case
    p = copy.deepcopy(packed)
    banks = p["banks"]
    if fault == "byte":
        banks[1][0] ^= 1
    elif fault == "lanes":
        banks[0], banks[1] = banks[1], banks[0]
    elif fault == "conv":
        banks[0][171:315] = [int(x) % 256 for x in tensors["5.weight"][0].permute(1,2,0).flatten()]
    elif fault == "fc1":
        banks[0][3195:3555] = [int(x) % 256 for x in tensors["17.weight"][0]]
    elif fault == "padding":
        banks[2][6139] = 1
    elif fault == "tail":
        banks[0][6203] = 1
    elif fault == "overflow":
        banks[-1].append(0)
    elif fault == "missing":
        banks.pop()
    elif fault == "padded_bias":
        p["layers"][-1]["bias_q"][10] = 1
    else:
        p["layers"][1]["w_base"] = {"overlap":26, "gap":28, "base_overflow":8191}[fault]
    with pytest.raises(ValueError, match=reason):
        v.check_metadata(p)
        v.verify(banks, tensors)


def test_reload_and_protection(root, tmp_path):
    out = tmp_path/"banks"
    expected = gen.generate(root, out)
    assert v.verify_files(root, out) == expected
    with pytest.raises(FileExistsError):
        gen.generate(root, out)
    with pytest.raises(ValueError, match="protected"):
        gen.generate(root, root/"forbidden")
    target = out/v.FILES[0]
    raw = target.read_bytes()
    for bad, match in [(raw[:-3], "truncated"), (b"0G"+raw[2:], "serialization"),
                       (raw.replace(b"\n",b"\r\n"), "oversized"),
                       (raw[3:]+raw[:3], "mismatch")]:
        target.write_bytes(bad)
        with pytest.raises(ValueError, match=match):
            v.verify_files(root, out)
    target.write_bytes(raw)
    (out/"manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="identity"):
        v.verify_files(root, out)
