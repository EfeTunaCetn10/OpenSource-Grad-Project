import numpy as np
import pytest
from PIL import Image
import v2_groups as g
from evaluate_v2_e0 import coverage,grouped,batch_metrics
from v2_acquire import TARGETS


def test_isolation_before_open():
    with pytest.raises(ValueError):
        g.checked(dict(path="test/bug/missing",day="",label=0),["bug"])
    with pytest.raises(ValueError):
        g.checked(dict(path="train/bug/../../missing",day="",label=0),["bug"])


def test_duplicate_oof():
    rows=[{"sha256":k} for k in ("a","b")]
    coverage(rows,rows)
    with pytest.raises(ValueError):
        coverage(rows[:1]*2,rows)


def test_day_overlap():
    rows=[dict(sha256=str(i),day=str(i//10),label=i%10) for i in range(400)]
    with pytest.raises(ValueError,match="Overlap"):
        g.validate([rows,rows,rows])


def test_group_weighting():
    a=np.eye(10,dtype=int)
    b=np.roll(a,1,axis=1)
    c=np.array([a*10,b]*3)
    assert batch_metrics(c.sum(0))[0]==pytest.approx(10/11)
    stats=grouped(c)
    assert stats["day_weighted"]["accuracy"]==pytest.approx(.5)
    assert stats["missing"]==0


def test_hash_and_taxonomy():
    x=Image.new("RGB",(120,120),"green")
    assert g.phash(x)==g.phash(x.copy())
    assert TARGETS["Hemiptera"] is None


def test_outer_guard(tmp_path,monkeypatch):
    import evaluate_v2_e0 as e
    monkeypatch.setattr(e,"BASE",tmp_path)
    with pytest.raises(FileNotFoundError):
        e.selection()


def test_normalization_uses_only_partition():
    import torch
    train=torch.tensor([0,255],dtype=torch.uint8).view(2,1,1,1)
    mu,std=g.t.normalize_stats(train)
    assert float(mu)==float(std)==.5
