"""Directed program/driver boundary cases. Run with pytest from fpga/."""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "model"))
import netprog
from accel_driver import DataMismatch, PollTimeout, ProgramFormatError
from test_driver_mock import make_driver, write_case


def layer(name, cin, cout, kind="conv"):
    return dict(name=name, kind=kind, c_in=cin, c_out=cout, weights=[[0]*cin]*cout,
                bias_q=[0]*cout, m0=[65536]*cout, n=[16]*cout, relu=[0]*cout)


def pack(w, cin, cout, fc=False):
    layers = [layer("a", cin, cout)]
    if fc:
        layers.append(layer("b", w*cout, 2, "fc"))
    return netprog.pack_model(dict(name="edge", input=dict(h=1,w=w,c=cin), layers=layers))


@pytest.mark.parametrize("w,cin,cout,fc", [
    (1,8,129,False), (33,16,8,False), (2,8,3,True), (1,3,2,False)])
def test_reject_unexecutable_model(w, cin, cout, fc):
    with pytest.raises(netprog.ModelError):
        pack(w, cin, cout, fc)


def test_legal_limits():
    assert pack(32,16,128)["layers"][0]["tiles"] == 16
    assert pack(2,8,8,True)["layers"][1]["c_phys"] == 16
    assert pack(1,8,3,True)["layers"][1]["c_phys"] == 8


def test_spatial_output_signed_hwc_argmax(tmp_path):
    # Two pixels, three channels. Padding bytes are not predictions.
    prog = write_case(tmp_path, "spatial", "M 0 2\nJ\n")
    (tmp_path/"spatial_exp.mem").write_text("0000000000fdfcfb\n0000000000fffefd\n")
    (tmp_path/"spatial_meta.json").write_text(json.dumps(
        dict(class_count=3, logits=[dict(offset=0, nbeats=2, count=6)])))
    driver,_ = make_driver(prog)
    assert driver.classify(prog) == [5]


@pytest.mark.parametrize("command", ["S 0 0\nJ", "S 0 1", "S 0 1\nS 0 1\nJ",
                                     "W 004 -1", "M 0 2\nJ", "S 0 1\nBAD"])
def test_reject_before_io(tmp_path, command):
    prog = write_case(tmp_path, "malformed", "W 004 2\n"+command+"\n")
    driver,trace = make_driver(prog)
    with pytest.raises(ProgramFormatError):
        driver.run_program(prog)
    assert trace == []


def test_stalled_dma(tmp_path):
    prog = write_case(tmp_path, "hang", "S 0 1\nJ\n")
    driver,trace = make_driver(prog, timeout=0.001)
    driver.dma.sendchannel.idle = False
    with pytest.raises(PollTimeout):
        driver.run_program(prog)
    assert ("wait_send",) not in trace
    with pytest.raises(RuntimeError):
        driver.run_program(prog)


def test_short_zero_dma(tmp_path):
    prog = write_case(tmp_path, "short", "M 0 1\nJ\n")
    driver,_ = make_driver(prog)
    driver.dma.recvchannel.idle = True
    driver.dma.recvchannel.transferred = 4
    with pytest.raises(DataMismatch):
        driver.run_program(prog)


@pytest.mark.parametrize("bad", ["10000000000000000", "-1", "invalid"])
def test_memory_width_before_mmio(tmp_path,bad):
    prog=write_case(tmp_path, "mem", "W 004 2\nS 0 1\nJ\n")
    driver,trace=make_driver(prog)
    (tmp_path/"mem_in.mem").write_text(bad)
    with pytest.raises(ProgramFormatError):
        driver.run_program(prog)
    assert not trace


@pytest.mark.parametrize("count,channels", [(0,1), (3,0), (3,2), (-1,1)])
def test_invalid_logit_shape_before_mmio(tmp_path,count,channels):
    prog=write_case(tmp_path, "meta", "W 004 2\nM 0 1\nJ\n")
    driver,trace=make_driver(prog)
    (tmp_path/"meta_meta.json").write_text(json.dumps(
        dict(class_count=channels,logits=[dict(offset=0,nbeats=1,count=count)])))
    with pytest.raises(ProgramFormatError):
        driver.classify(prog)
    assert not trace


@pytest.mark.parametrize("height", [46, 48])
def test_pool_input_limit(height):
    # 3x3 pad2 grows both axes by two before maxpool.
    conv = layer("grow", 8, 8)
    conv.update(kh=3, kw=3, pad=2, pool=True, weights=[[0]*72]*8)
    model = dict(name="pool_limit", input=dict(h=height,w=2,c=8), layers=[conv])
    if height == 48:
        with pytest.raises(netprog.ModelError, match="pool"):
            netprog.pack_model(model)
    else:
        assert netprog.pack_model(model)["layers"][0]["stored_h"] == 24


def test_tied_spatial_tiles_in_hwc_order(tmp_path):
    # Same maximum at pixel 1 channel 2 and pixel 0 channel 9.
    # In tile-major order pixel 1 arrives first, in HWC pixel 0 wins.
    prog = write_case(tmp_path, "tie", "M 0 2\nJ\nM 2 2\nJ\n")
    (tmp_path/"tie_exp.mem").write_text(
        "0000000000000000\n0000000000070000\n0000000000000700\n0000000000000000\n")
    (tmp_path/"tie_meta.json").write_text(json.dumps(
        dict(class_count=10, logits=[dict(offset=0, nbeats=4, count=20)])))
    driver, _ = make_driver(prog)
    assert driver.classify(prog) == [9]
