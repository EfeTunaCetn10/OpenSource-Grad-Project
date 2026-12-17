import pytest
import torch
from torch import nn
import train_v2_e3 as e


def test_direction_temperature_and_gradient():
    teacher=torch.tensor([[5.,-2.,1.],[0.,2.,-4.]],requires_grad=True)
    student=torch.tensor([[-3.,4.,2.],[0.,1.,4.]],requires_grad=True)
    y=torch.tensor([0,2])
    p=(teacher.detach()/3).softmax(1)
    q=(student/3).softmax(1)
    expected=.7*nn.functional.cross_entropy(student,y)+.3*9*(p*(p.log()-q.log())).sum(1).mean()
    loss=e.distill(student,teacher,y)
    torch.testing.assert_close(loss,expected)
    loss.backward()
    assert teacher.grad is None and student.grad.isfinite().all()


def test_freeze():
    model=e.frozen(nn.Sequential(nn.BatchNorm1d(4),nn.Dropout(.5)))
    assert not any(m.training for m in model.modules())
    assert not any(p.requires_grad for p in model.parameters())


def test_cache_identity():
    rows=[dict(sha256=str(i),path=str(i),day="x",label=i) for i in range(2)]
    cache=dict(ids=e.ids(rows),meta={"fold":1},logits=torch.zeros(2,10))
    e.validate_cache(cache,rows,cache["meta"])
    with pytest.raises(ValueError):
        e.validate_cache(cache,rows[::-1],cache["meta"])
    with pytest.raises(ValueError):
        e.validate_cache(cache,rows,{"fold":2})


def test_teacher_input_is_native(monkeypatch):
    from PIL import Image
    im=Image.new("RGB",(128,128))
    im.putpixel((30,30),(255,255,255))
    class Native:
        def __init__(self,*args):
            self.samples=[("image",0)]
            self.targets=[0]
        def loader(self,path):
            return im
    monkeypatch.setattr(e.teacher,"Folder",Native)
    monkeypatch.setattr(torch.Tensor,"cuda",lambda self:self)
    tensor=torch.tensor
    monkeypatch.setattr(torch,"tensor",lambda x,device: tensor(x))
    x,_=e.teacher.data([],[])
    assert x.shape==(1,128,128,3) and x.sum()==765


@pytest.mark.parametrize("i",[1,2,3,4])
def test_cache_partition(i):
    rows,val,cfg=e.split(i)
    outer=e.read(e.FOLDS/f"F{i}/outer.json")
    assert not {r["sha256"] for r in rows}&{r["sha256"] for r in val+outer}
    assert not {r["day"] for r in rows}&{r["day"] for r in val+outer}


def test_comparison_names_and_inheritance():
    from evaluate_v2_e3 import renamed,inheritance
    original={"metrics":{"accuracy":{"e0":.6,"e1":.8,"delta":.2}}}
    corrected=renamed(original,"E0","E2")
    assert corrected["metrics"]["accuracy"]["E2"]==original["metrics"]["accuracy"]["e1"]
    keys=[("p",i,"day",1,0) for i in range(5)]
    def predictions(values):
        return dict(zip(keys,values))
    x=inheritance(predictions([0,1,0,1,0]),predictions([0,0,1,1,2]),predictions([0,0,1,2,0]))
    assert x["teacher_only_correct"]["correct"]==1
    assert x["teacher_only_wrong"]==dict(n=2,correct=1,same_wrong=1,other_wrong=0)
    assert x["both_wrong"]["other_wrong"]==1
