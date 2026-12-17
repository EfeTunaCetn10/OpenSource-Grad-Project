import pytest
import torch

import evaluate_v4a_locked as locked
from freeze_v4a import check,digest


def test_modified_or_aliased_input(tmp_path):
    p=tmp_path/"payload"
    p.write_bytes(b"original")
    h=digest(p)
    check(p,h)
    link=tmp_path/"alias"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        check(link,h)
    p.write_bytes(b"modified")
    with pytest.raises(ValueError):
        check(p,h)


def test_no_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(locked,"OUT",tmp_path)
    with pytest.raises(ValueError,match="reserved"):
        locked.evaluate("unused")


def test_first_argmax_and_missing_predictions():
    r=locked.summarize(torch.arange(10),torch.zeros(10,10,dtype=torch.int8))
    assert r["correct"]==1 and r["minimum_recall"]==0
    assert r["macro_recall"]==pytest.approx(.1)
    assert r["macro_precision"]==pytest.approx(.01)
    assert r["support"]==[1]*10


def test_transition_partition():
    y=torch.tensor([0,1,2,3,4])
    a=torch.tensor([0,1,4,4,0])
    b=torch.tensor([0,2,2,1,0])
    assert locked.transitions(y,a,b)==dict(agreement=2,changed=3,lost=1,gained=1,wrong_to_wrong=1)
