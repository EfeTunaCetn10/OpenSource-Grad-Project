"""Synthetic contract vectors only. These are not validation fixtures."""
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

import generate_v2_golden as gen
import v2_integer_golden as g


@pytest.mark.parametrize("acc,bias,m,n,relu,expected", [
    (2**31-1, 1, 65536, 16, False, -128),
    (-2**31, -1, 65536, 16, False, 127),
    (1, 0, 65536, 17, False, 1),
    (-1, 0, 65536, 17, False, 0),
    (3, 0, 65536, 17, False, 2),
    (-3, 0, 65536, 17, False, -1),
    (-3, 0, 65536, 17, True, 0),
    (0, 1, 65536, 0, False, 127),
    (-1, 0, 65536, 0, False, -128),
    (2**31-1, 0, 131071, 63, False, 0),
    (-2**31, 0, 131071, 63, False, 0),
    (2**30, 0, 65536, 46, False, 1),
    (128, 0, 65536, 16, True, 127),
    (-129, 0, 65536, 16, False, -128),
    (2, -5, 65536, 16, False, -3),
])
def test_synthetic_arithmetic(acc, bias, m, n, relu, expected):
    assert g.requant(np.array([acc], np.int64), [bias], [m], [n], relu).tolist() == [expected]


def test_wrap_and_invalid_shift():
    assert g.wrap32([2**32+7, -2**32-3, 2**31, -2**31-1]).tolist() == [7,-3,-2**31,2**31-1]
    for n in [-1,64]:
        with pytest.raises(ValueError):
            g.requant(np.array([0], np.int64), [0], [65536], [n], False)


def test_signed_rgb_and_half_up():
    data = BytesIO()
    Image.new("RGB", (48,48), (0,128,255)).save(data, "PNG")
    x = g.preprocess(data.getvalue(), [.5,.5,.5], [1,1,1], 1/256)
    assert x.shape == (3,48,48) and x[:,0,0].tolist() == [-127,1,127]
    x = g.preprocess(data.getvalue(), [.5,.5,.5], [1,1,1], 1.)
    assert x[:,0,0].tolist() == [0,0,1]


def test_signed_convolution_padding_and_weight_corruption():
    x = np.array([[[2,-3],[4,5]]], np.int8)
    w = np.zeros((1,1,3,3), np.int8)
    w[0,0,1,1], w[0,0,1,2] = -2, 3
    expected = np.array([[[-13,6],[7,-10]]], np.int64)
    gen.equal("conv", expected, g.mac(x,w), {})
    w[0,0,1,1] += 1
    with pytest.raises(ValueError, match="4 integer mismatches"):
        gen.equal("conv", expected, g.mac(x,w), {})


def test_pool_and_tile_order():
    x = np.array([[[-3,-7,5,2],[-1,-2,4,9]]], np.int8)
    assert g.pool(x).tolist() == [[[-1,9]]]
    chw = np.arange(32, dtype=np.int8).reshape(16,1,2)
    assert g.activation_bytes(chw) == bytes([0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15,
                                            16,18,20,22,24,26,28,30,17,19,21,23,25,27,29,31])


def test_fc1_canonical_index_and_layout_corruption():
    x = np.zeros((40,3,3), np.int8)
    x[13,1,2] = -7
    w = np.zeros((64,360), np.int8)
    w[0,122] = 3  # 13*9 + 1*3 + 2
    expected = np.zeros(64, np.int64)
    expected[0] = -21
    gen.equal("fc1", expected, g.mac(x,w), {})
    with pytest.raises(ValueError, match="fc1"):
        gen.equal("fc1", expected, g.mac(x.transpose(1,2,0),w), {})


def test_fc2_negative_ties_invalid_lanes_and_unchanged_argmax():
    x = np.array([-8,-3,-4,-3,-6,-5,-8,-6,-7,-9], np.int8)
    assert g.classify(x) == g.classify(np.pad(x, (0,6), constant_values=127)) == 1
    wrong = x.copy()
    wrong[7] += 1
    assert g.classify(wrong) == 1
    with pytest.raises(ValueError, match="1 integer mismatches"):
        gen.equal("stored", x, wrong, {})


def test_incorrect_rounding_detected():
    # Arithmetic shift with the half-ULP omitted rounds -1.5 down to -2.
    actual = g.requant(np.array([-3],np.int64), [0], [65536], [17], False)
    with pytest.raises(ValueError, match="mismatch"):
        gen.equal("shift", actual, np.array([-2]), {})


def test_fixture_corruption_and_no_overwrite(tmp_path, monkeypatch):
    dest = tmp_path/"golden"
    ml = tmp_path/"ml"
    files = {"sample/fc2.bin": bytes(range(10)), "manifest.json": b"{}"}
    monkeypatch.setattr(gen,"build",lambda root: files)
    gen.run(ml, dest)
    with pytest.raises(FileExistsError):
        gen.run(ml, dest)
    (dest/"sample/fc2.bin").write_bytes(b"x"*10)
    with pytest.raises(ValueError, match="hash mismatch"):
        gen.run(ml, dest, True)
    with pytest.raises(ValueError, match="protected"):
        gen.run(ml, ml/"new")
    (tmp_path/"alias").symlink_to(dest, target_is_directory=True)
    with pytest.raises(ValueError, match="protected"):
        gen.run(ml, tmp_path/"alias")
