import pytest
import torch
from torch import nn
from train_v4 import model, augment, normalize_stats


@pytest.mark.parametrize("size,params,mac", [(32,229674,29368960),(48,260394,66079360)])
def test_geometry(size, params, mac):
    net = model(size).eval()
    assert sum(p.numel() for p in net.parameters()) == params
    x = torch.zeros(1, 3, size, size)
    channels, pools, ops = [], [], 0
    for layer in net:
        x = layer(x)
        if isinstance(layer, nn.Conv2d):
            assert layer.bias is None and layer.kernel_size == (3,3)
            assert layer.stride == layer.padding == (1,1)
            channels.append(layer.out_channels)
            ops += x.numel() * layer.in_channels * 9
        elif isinstance(layer, nn.Linear):
            ops += layer.weight.numel()
        elif isinstance(layer, nn.MaxPool2d):
            pools.append(len(channels))
    assert channels == [32,32,64,64,96,96] and pools == [2,4,5,6]
    assert sum(isinstance(m, nn.BatchNorm2d) for m in net) == 6
    assert net[-2].p == .25 and x.shape == (1,10) and ops == mac


def test_targeted_vertical_flip():
    x = torch.rand(2, 4, 4, 3)
    draws = torch.full((2,5,1,1,1), .5)
    draws[:,1] = 0
    out = augment(x, draws, torch.tensor([True,False]))
    assert torch.allclose(out[0], x[0].flip(0), atol=1e-6)
    assert torch.allclose(out[1], x[1], atol=1e-6)


def test_population_stats():
    x = torch.tensor([0,255],dtype=torch.uint8).view(2,1,1,1).expand(2,2,2,3)
    mu, sd = normalize_stats(x)
    assert torch.all(mu == .5) and torch.all(sd == .5)
