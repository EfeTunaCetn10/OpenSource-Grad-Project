import pytest
import torch
import ptq_v4a as ptq


def test_guard_before_io():
    with pytest.raises(ValueError, match="Development"):
        ptq.dataset({}, "test")
    with pytest.raises(ValueError, match="ptq_v4a"):
        ptq.checked_json(ptq.ROOT/"ptq_v4a.py", "invalid")  # invalid digest


def test_row_boundary():
    assert ptq.row_check(32,16) == ptq.row_check(16,32) == 512
    for w,c in [(27,19),(1,512),(49,1)]:
        with pytest.raises(ValueError):
            ptq.row_check(w,c)


def test_signed_ties_and_clamps():
    mac = torch.tensor([[-259],[-257],[-1],[1],[253],[255]])
    for relu, expected, clamps in [
        (False, [-128,-128,0,1,127,127], 2),
        (True, [0,0,0,1,127,127], 3),
    ]:
        y,n = ptq.oracle.requant_tensor(mac,[0],[65536],[17],relu=relu)
        assert y.flatten().tolist() == expected and n == clamps


@torch.inference_mode()
def test_fold_and_pack_synthetic():
    torch.manual_seed(11)
    net = ptq.dense(ptq.WIDTHS).eval()
    fused = ptq.fold(net)
    x = torch.randn(2,3,32,32)
    a,b,errors = ptq.compare_fold(net,fused,x)
    assert len(errors)==20
    torch.testing.assert_close(a,b)
    rows = ptq.topology(fused)
    layers = []
    for r in rows:
        c = r["shape"][0]
        layers.append(dict(r, weights=torch.randint(-127,128,r["shape"],dtype=torch.int8),
                           bias_q=[-1]*c, M0=[65536]*c, n=[19]*c,
                           accumulator_safety={"safe":True}))
    hw = ptq.packing(layers)
    assert [l["base"] for l in hw]==[0,54,486,1350,2502,3942,5742,7022]
    assert hw[-1]["last"]==2 and max(l["words"] for l in hw)==2048
    layers[-1]["n"][0]=64
    with pytest.raises(ValueError):
        ptq.packing(layers)
