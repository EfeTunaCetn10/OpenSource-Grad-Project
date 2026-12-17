import numpy as np
import torch
import pytest
from train_v2_e1 import DaySampler, TrainingOrder, fold_data

ROWS=[dict(day="a",label=0)]*9+[dict(day="b",label=0)]+[dict(day="c",label=1)]*3


def test_counts_and_cycles():
    sampler=DaySampler(ROWS)
    for _ in range(20):
        x=sampler.draw()
        assert len(x)==13 and (x<10).sum()==10
        counts=sampler.exposures[-1]
        assert np.ptp(counts[:9])<=1
        assert np.all(counts[10:]==1)


def test_day_and_image_probability():
    sampler=DaySampler(ROWS)
    for _ in range(2000):
        sampler.draw()
    counts=np.sum(sampler.exposures,axis=0)
    assert abs(counts[9]/20000-.5)<.015
    assert np.max(abs(counts[:9]/counts[:9].sum()-1/9))<.01


def test_determinism_rng_isolation():
    a,b=DaySampler(ROWS),DaySampler(ROWS)
    state=torch.get_rng_state()
    for _ in range(4):
        assert torch.equal(a.draw(),b.draw())
    assert torch.equal(state,torch.get_rng_state())
    with pytest.raises(ValueError):
        TrainingOrder(a).randperm(12,generator=torch.Generator().manual_seed(42))


@pytest.mark.parametrize("i",[1,2,3,4])
def test_sealed_split(i):
    train,val=fold_data(i)
    indices=DaySampler(train).draw().tolist()
    assert not {train[k]["day"] for k in indices}&{r["day"] for r in val}
    assert not {train[k]["sha256"] for k in indices}&{r["sha256"] for r in val}


def test_paired_intervals():
    from compare_v2_e1 import paired
    c=np.stack([np.eye(10,dtype=int)]*5)
    assert all(m["interval"]==[0.,0.] for m in paired(c,c).values())
    b=c.copy()
    b[:,3,3]=0
    b[:,3,4]=1
    assert paired(c,b)["bug_daily"]["interval"]==[-1.,-1.]
    with pytest.raises(ValueError):
        paired(c,c*2)
