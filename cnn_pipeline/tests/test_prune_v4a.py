import torch
from torch import nn
import pytest

from prune_v4a import PLAN, accepted, dense, fold, geometry, model, prune


def test_sliced_model_matches_masked_parent_and_flatten():
    torch.manual_seed(123)
    parent = model(32).eval()
    x = torch.randn(3, 3, 32, 32)
    for widths, _ in PLAN:
        for m in parent.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_()
                m.running_var.uniform_(.5, 1.5)
                m.num_batches_tracked.fill_(7)
        child, kept = prune(parent, widths)
        child.eval()
        bn = [m for m in parent if isinstance(m, nn.BatchNorm2d)]
        for layer, ids in zip(bn, kept, strict=True):
            mask = torch.zeros(layer.num_features)
            mask[ids] = 1
            layer.register_forward_hook(lambda m, inp, out, k=mask: out*k[None,:,None,None])
        torch.testing.assert_close(child(x), parent(x), atol=1e-5, rtol=1e-5)
        cols = [4*c+p for c in kept[-1] for p in range(4)]
        assert torch.equal(child[-4].weight, parent[-4].weight[:, cols])
        assert all(m.num_batches_tracked == 7 for m in child if isinstance(m, nn.BatchNorm2d))
        parent = child


def test_hardware_geometry_and_folding():
    net = dense(PLAN[-1][0]).eval()
    g = geometry(net)
    assert (g["mac"], g["bank"], g["folded"], g["trainable"]) == (9088640,7150,57074,57258)
    assert g["shapes"][-2:] == [[64,160],[10,64]]
    assert sum(e for _,e in PLAN) <= 60 and len(PLAN) <= 3
    fused = fold(net)
    assert not any(isinstance(m, (nn.BatchNorm2d, nn.Dropout)) for m in fused)
    assert isinstance(net[-2], nn.Dropout)
    x = torch.randn(2,3,32,32)
    torch.testing.assert_close(net(x), fused(x))


def test_reject_invalid_stage_and_access():
    from prune_v4a import development_data
    with pytest.raises(ValueError):
        prune(model(32), (33,32,64,64,96,96))
    with pytest.raises(ValueError):
        development_data({}, "test")


def test_all_gates_required():
    gates = dict(accuracy=.83, macro_recall=.76, macro_f1=.77, minimum_recall=.45)
    assert accepted(gates)
    for k in gates:
        assert not accepted({**gates, k: gates[k]-.001})
