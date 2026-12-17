import torch
from torch import nn
import final_v2 as f
import final_prune as p
import final_ptq as q


def test_inventory(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'BASE',tmp_path/'final')
    rows,val,cfg=f.dataset()
    assert rows[:7297]==f.read(f.DEV/'train_v2.json')['train']
    assert val==f.read(f.DEV/'val_samples.json')
    assert all(r['label']==3 and r['nearest_prior']>6 for r in rows[7297:])
    assert len(rows)==7314
    assert len({r['day'] for r in rows[7297:]})==17
    assert f.t.sha(q.CAL)==q.CAL_SHA


@torch.inference_mode()
def test_chw_and_geometry():
    net=f.t.model(48)
    assert sum(n for _,n in p.PLAN)==60
    for widths,_ in p.PLAN:
        child,kept=p.prune(net,widths)
        assert torch.equal(child[-4].weight,net[-4].weight.view(64,-1,9)[:,kept[-1]].flatten(1))
        prev=list(range(3))
        for i,ix in zip([i for i,m in enumerate(net) if isinstance(m,nn.Conv2d)],kept,strict=True):
            assert torch.equal(child[i].weight,net[i].weight[ix][:,prev])
            prev=ix
        net=child
    geom=p.geometry(net)
    assert [geom[k] for k in ('folded','mac','bank')]==[49450,7903360,6203]
    net.eval()
    fused=p.fold(net)
    a,b,_=q.compare_fold(net,fused,torch.randn(3,3,48,48))
    torch.testing.assert_close(a,b)
    layers=[]
    for r in q.topology(fused):
        c=r['shape'][0]
        layers.append(dict(r,weights=torch.randint(-127,128,r['shape'],dtype=torch.int8),
                           bias_q=[0]*c,M0=[65536]*c,n=[19]*c,accumulator_safety={'safe':True}))
    hw=q.packing(layers)
    assert [max(l[k] for l in hw) for k in ('words','row','physical','K')]==[2304,384,360,360]
