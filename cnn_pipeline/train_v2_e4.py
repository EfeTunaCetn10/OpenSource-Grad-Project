"""E4: E3 recipe and original caches, native crops resized to 48 for V4-B."""
import hashlib
import time
from pathlib import Path
import torch
import numpy as np
from train_v2_e3 import (teacher_choices, split, validate_cache, distill, t, PIN,
                         read, require, Folder, BASE as E3, E0)
from evaluate_v2_e3 import verify_students as verify_e3

BASE=t.ROOT/"outputs/v4a_v2_e4"
CHOICES="304991d830e39d37c61768e539504e41e412fc1f69882fdfdc80b057322c314d"


def cached(i,rows,meta):
    receipt=E3/"evaluation/choices.json"
    require(t.sha(receipt)==CHOICES,"E3 receipt")
    original=read(receipt)[i-1]
    file=E3/f"F{i}/teacher_train.pt"
    require(original["fold"]==i and t.sha(file)==original["cache"],"Cache identity")
    return validate_cache(torch.load(file,map_location="cpu",weights_only=True),rows,meta)


def train(i):
    verify_e3()
    choices=teacher_choices()
    rows,val,cfg=split(i)
    require(cfg["gpu"]==torch.cuda.get_device_name() and cfg["torch"]==str(torch.__version__),"GPU")
    dest=BASE/f"F{i}"
    dest.mkdir()
    start=time.monotonic()
    choice=choices[i-1]["selection"]
    meta=dict(fold=i,teacher=choice["sha256"],classes=cfg["classes"],manifest=cfg["manifest"],pin=PIN)
    file=E3/f"F{i}/teacher_train.pt"
    target=cached(i,rows,meta).cuda()
    cache_seconds=time.monotonic()-start
    torch.cuda.empty_cache()
    path=dest/"V4-B"
    path.mkdir()
    protocol=dict(cfg,loss="0.7 CE + 0.3 T^2 KL(teacher || student)",temperature=3.,
                  teacher=meta,cache_sha256=t.sha(file),runner=t.sha(Path(__file__)))
    t.set_seed(123)
    start=time.monotonic()
    rng=torch.Generator().manual_seed(42)
    aug_rng=torch.Generator().manual_seed(123)
    tr,va=Folder(rows,cfg["classes"]),Folder(val,cfg["classes"])
    x=t.pixels(tr,48)
    mu,sd=t.normalize_stats(x)
    net=t.model(48).cuda()
    require(net[-4].in_features==864 and net[-4].out_features==64,"V4-B flatten")
    protocol.update(size=48,mean=mu.tolist(),std=sd.tolist(),
                    parameters=sum(p.numel() for p in net.parameters()))
    t.save_json(path/"config.json",protocol)
    mu,sd,x=mu.cuda(),sd.cuda(),x.cuda()
    vx=((t.pixels(va,48).cuda().float()/255-mu)/sd).permute(0,3,1,2)
    y=torch.tensor(tr.targets,device="cuda")
    targeted=torch.tensor([c in t.TARGETS for c in tr.classes],device="cuda")[y]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.00001)
    baseline=read(E0/f"F{i}/V4-A/history.json")
    reference=read(E3/f"F{i}/V4-A/history.json")
    best=None
    history=[]
    for epoch in range(1,61):
        order=torch.randperm(len(rows),generator=rng)
        draws=torch.rand(len(rows),5,1,1,1,generator=aug_rng)
        schedule=hashlib.sha256(order.numpy().tobytes()+draws.numpy().tobytes()).hexdigest()
        lr=opt.param_groups[0]["lr"]
        ref=baseline[epoch-1]
        require(schedule==ref["schedule_sha256"] and lr==ref["lr"],"Schedule drift")
        require(reference[epoch-1]["schedule_sha256"]==schedule and
                reference[epoch-1]["lr"]==lr,"E3 schedule drift")
        net.train()
        total=torch.zeros((),device="cuda")
        for idx,params in zip(order.cuda().split(128),draws.cuda().split(128),strict=True):
            aug=t.augment(x[idx].float()/255,params,targeted[idx])
            opt.zero_grad(set_to_none=True)
            pred=net(((aug-mu)/sd).permute(0,3,1,2))
            loss=distill(pred,target[idx],y[idx])
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        sched.step()
        net.eval()
        with torch.inference_mode():
            logits=torch.cat([net(b) for b in vx.split(128)]).cpu()
        scores=t.metrics(np.array(va.targets),logits.numpy())
        rec=dict(epoch=epoch,loss=float(total)/len(rows),lr=lr,schedule_sha256=schedule,
                 minimum_recall=min(scores["recall"]),**scores)
        if best is None or scores["macro_f1"]>best["score"]:
            ck=path/f"epoch_{epoch:02}.pt"
            with ck.open("xb") as f:
                torch.save(dict(config=protocol,epoch=epoch,model_state=net.state_dict(),
                                val_logits=logits),f)
            best=dict(epoch=epoch,path=ck.name,sha256=t.sha(ck),score=scores["macro_f1"])
        history.append(rec)
        t.save_json(path/f"epoch_{epoch:02}.json",rec)
        if epoch%10==0:
            print(i,epoch,round(scores["macro_f1"],4),flush=True)
    t.save_json(path/"best.json",dict(macro_f1=best))
    t.save_json(path/"history.json",history)
    t.save_json(dest/"selected.json",dict(pin=PIN,selection=best,fold=i,epochs=60,
                updates=60*((len(rows)+127)//128),seconds=time.monotonic()-start,
                cache_seconds=cache_seconds,runner=protocol["runner"],cache=protocol["cache_sha256"]))


if __name__=="__main__":
    import sys
    train(int(sys.argv[1]))
