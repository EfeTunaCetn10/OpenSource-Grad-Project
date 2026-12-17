"""V2-E3. Clean training-only teacher logits supervise augmented RGB views."""
import hashlib
import time
from pathlib import Path
import torch
from torch import nn
import numpy as np
from train import kd_loss
from train_v2_e0 import verify,PIN
from v2_groups import BASE as E0, FOLDS, Folder, read, require, validate, t
import train_v2_e2 as teacher
import evaluate_v2_e2 as ev

BASE=t.ROOT/"outputs/v4a_v2_e3"
E2_PIN="1dfeaff54decdc8739f54b3bacad1383d2868729fdee9e879ff5ea1e98318a6a"


def distill(student,target,y):
    return kd_loss(student,target,y,temperature=3.,alpha=.3)


def teacher_choices():
    verify()
    meta=ev.OUT/"identity.json"
    require(t.sha(meta)==E2_PIN,"E2 identity")
    identity=read(meta)
    for name,h in identity["source"].items():
        require(t.sha(t.ROOT/name)==h,"Source drift")
    require(t.sha(ev.OUT/"choices.json")==identity["files"]["choices.json"],"Choice hash")
    choices=ev.choices()
    require(choices==read(ev.OUT/"choices.json"),"Teacher identity")
    return choices


def split(i):
    require(i in range(1,5),"Fold")
    folder=FOLDS/f"F{i}"
    tr=read(folder/"train_v2.json")
    rows=tr["train"]
    va=read(folder/"val_samples.json")
    validate([rows,va,read(folder/"outer.json")])
    cfg=read(E0/f"F{i}/V4-A/config.json")
    require(tr["classes"]==cfg["classes"] and cfg["manifest"]==t.sha(folder/"train_v2.json")
            and cfg["validation"]==t.sha(folder/"val_samples.json") and cfg["seed"]==123,
            "Manifest mismatch")
    return rows,va,cfg


def frozen(net):
    net.requires_grad_(False).eval()
    require(not any(m.training for m in net.modules()) and
            not any(p.requires_grad for p in net.parameters()),"Teacher not frozen")
    return net


def ids(rows):
    return [(r["sha256"],r["path"],r["day"],r["label"]) for r in rows]


def validate_cache(cache,rows,meta):
    z=cache["logits"]
    require(cache["meta"]==meta and cache["ids"]==ids(rows) and
            z.shape==(len(rows),10) and z.dtype==torch.float32 and
            torch.isfinite(z).all().item() and not z.requires_grad,"Misaligned cache")
    return z


@torch.inference_mode()
def generate(rows,meta,choice,path):
    i=meta["fold"]
    src=teacher.BASE/f"F{i}"/choice["path"]
    require(t.sha(src)==meta["teacher"],"Teacher hash")
    ck=torch.load(src,map_location="cpu",weights_only=True)
    cfg=ck["config"]
    require(cfg==read(src.parent/"config.json") and cfg["fold"]==i and
            cfg["classes"]==meta["classes"] and cfg["pin"]==PIN and
            ck["epoch"]==choice["epoch"] and cfg["weights"]==teacher.DIGEST and
            cfg["size"]==128 and cfg["mean"]==teacher.PRE.mean and cfg["std"]==teacher.PRE.std,
            "Teacher configuration")
    net=teacher.model(False)
    net.load_state_dict(ck["model_state"],strict=True)
    frozen(net.to("cuda",memory_format=torch.channels_last))
    # teacher.data reopens native manifest paths, independent of student resize.
    x,y=teacher.data(rows,cfg["classes"])
    require(y.tolist()==[r["label"] for r in rows],"Teacher order")
    mu,sd=[torch.tensor(cfg[k],device="cuda") for k in ("mean","std")]
    z=torch.cat([net(teacher.normalize(b.float()/255,mu,sd)) for b in x.split(64)]).cpu()
    payload=dict(meta=meta,ids=ids(rows),logits=z)
    validate_cache(payload,rows,meta)
    with path.open("xb") as f:
        torch.save(payload,f)


def train(i):
    choices=teacher_choices()
    rows,val,cfg=split(i)
    require(cfg["gpu"]==torch.cuda.get_device_name() and cfg["torch"]==str(torch.__version__),"GPU")
    dest=BASE/f"F{i}"
    dest.mkdir()
    start=time.monotonic()
    choice=choices[i-1]["selection"]
    meta=dict(fold=i,teacher=choice["sha256"],classes=cfg["classes"],manifest=cfg["manifest"],pin=PIN)
    file=dest/"teacher_train.pt"
    generate(rows,meta,choice,file)
    target=validate_cache(torch.load(file,map_location="cpu",weights_only=True),rows,meta).cuda()
    cache_seconds=time.monotonic()-start
    torch.cuda.empty_cache()
    path=dest/"V4-A"
    path.mkdir()
    protocol=dict(cfg,loss="0.7 CE + 0.3 T^2 KL(teacher || student)",temperature=3.,
                  teacher=meta,cache_sha256=t.sha(file),runner=t.sha(Path(__file__)))
    t.save_json(path/"config.json",protocol)
    t.set_seed(123)
    start=time.monotonic()
    rng=torch.Generator().manual_seed(42)
    aug_rng=torch.Generator().manual_seed(123)
    tr,va=Folder(rows,cfg["classes"]),Folder(val,cfg["classes"])
    x=t.pixels(tr,32)
    mu,sd=t.normalize_stats(x)
    require(mu.tolist()==cfg["mean"] and sd.tolist()==cfg["std"],"Normalization")
    net=t.model(32).cuda()
    mu,sd,x=mu.cuda(),sd.cuda(),x.cuda()
    vx=((t.pixels(va,32).cuda().float()/255-mu)/sd).permute(0,3,1,2)
    y=torch.tensor(tr.targets,device="cuda")
    targeted=torch.tensor([c in t.TARGETS for c in tr.classes],device="cuda")[y]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.00001)
    baseline=read(E0/f"F{i}/V4-A/history.json")
    best=None
    history=[]
    for epoch in range(1,61):
        order=torch.randperm(len(rows),generator=rng)
        draws=torch.rand(len(rows),5,1,1,1,generator=aug_rng)
        schedule=hashlib.sha256(order.numpy().tobytes()+draws.numpy().tobytes()).hexdigest()
        lr=opt.param_groups[0]["lr"]
        ref=baseline[epoch-1]
        require(schedule==ref["schedule_sha256"] and lr==ref["lr"],"Schedule drift")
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
