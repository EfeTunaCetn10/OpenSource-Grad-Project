import numpy as np
import pytest
import torch
import train_v2_e2 as e
import evaluate_v2_e2 as ev


def test_phase_and_normalization():
    m=e.model(False)
    assert m.classifier[1].out_features==10
    opt=e.phase(m,False)
    assert len(opt.param_groups)==1 and not m.features.training
    assert all(not p.requires_grad for p in m.features.parameters())
    assert m.classifier.training and all(p.requires_grad for p in m.classifier.parameters())
    opt=e.phase(m,True)
    assert [g["lr"] for g in opt.param_groups]==[.0003,.00003]
    assert m.features.training and all(p.requires_grad for p in m.parameters())
    mu,sd=map(torch.tensor,(e.PRE.mean,e.PRE.std))
    z=e.normalize(mu.expand(2,128,128,3),mu,sd)
    assert z.shape==(2,3,128,128) and not torch.count_nonzero(z)


def test_outer_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,"BASE",tmp_path)
    with pytest.raises(FileNotFoundError):
        ev.choices()


def test_misaligned_rows():
    with pytest.raises(ValueError):
        ev.compare({"x":0},{"y":0},list(range(79)))


def test_identity_bootstrap():
    days=[str(i) for i in range(79)]
    a={(str(i),str(j),day,i%4+1,j):j for i,day in enumerate(days) for j in range(10)}
    mats,d=ev.compare(a,a,days)
    assert np.array_equal(mats[0],mats[1])
    assert d["worst_fold_accuracy_ci"]==[0,0]
    assert all(r["interval"]==[0.,0.] for r in d["metrics"].values())
