"""Fixed EfficientNet-B0 teacher experiment. Inner validation only."""
import math
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch import nn
from torchvision.models import efficientnet_b0,EfficientNet_B0_Weights
from v2_groups import t,FOLDS,Folder,read,require,DEV
from train_v2_e0 import PIN,verify

BASE=t.ROOT/"outputs/v4a_v2_e2"
WEIGHTS=EfficientNet_B0_Weights.IMAGENET1K_V1
PATH=BASE/Path(WEIGHTS.url).name
DIGEST="7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
BATCH=64
PRE=WEIGHTS.transforms()


def model(pretrained=True):
    net=efficientnet_b0(weights=None)
    if pretrained:
        require(t.sha(PATH)==DIGEST,"ImageNet hash")
        net.load_state_dict(torch.load(PATH,map_location="cpu",weights_only=True),strict=True)
    net.classifier[1]=nn.Linear(net.classifier[1].in_features,10)
    return net


def phase(net,full):
    net.train()
    net.features.requires_grad_(full).train(full)
    groups=[dict(params=net.classifier.parameters(),lr=.0003 if full else .001)]
    if full:
        groups.append(dict(params=net.features.parameters(),lr=.00003))
    return torch.optim.AdamW(groups,weight_decay=.0001,fused=next(net.parameters()).is_cuda)


def data(rows,classes):
    ds=Folder(rows,classes)
    resize=torchvision.transforms.Resize((128,128),interpolation=PRE.interpolation,antialias=True)
    x=torch.from_numpy(np.stack([np.asarray(resize(ds.loader(p))) for p,_ in ds.samples]))
    return x.cuda(),torch.tensor(ds.targets,device="cuda")


def normalize(x,mu,sd):
    return ((x-mu)/sd).permute(0,3,1,2)


@torch.inference_mode()
def evaluate(net,x,y,mu,sd):
    net.eval()
    z=torch.cat([net(normalize(b.float()/255,mu,sd)) for b in x.split(BATCH)]).cpu()
    scores=t.metrics(y.cpu().numpy(),z.numpy())
    return dict(scores,minimum_recall=min(scores["recall"])),z


def train(i):
    require(i in range(1,5),"Fold")
    verify()
    t.set_seed(123)
    start=time.monotonic()
    require(torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    fold=FOLDS/f"F{i}"
    tr=read(fold/"train_v2.json")
    va=read(fold/"val_samples.json")
    classes=tr["classes"]
    require(classes==read(DEV/"V4-A/config.json")["classes"] and
            not {r["day"] for r in tr["train"]}.intersection(r["day"] for r in va),"Split")
    net=model().to("cuda",memory_format=torch.channels_last)
    x,y=data(tr["train"],classes)
    vx,vy=data(va,classes)
    mu,sd=[torch.tensor(a,device="cuda") for a in (PRE.mean,PRE.std)]
    targeted=torch.tensor([c in t.TARGETS for c in classes],device="cuda")[y]
    order_rng=torch.Generator().manual_seed(42)
    aug_rng=torch.Generator().manual_seed(123)
    path=BASE/f"F{i}"
    path.mkdir()
    cfg=dict(fold=i,pin=PIN,seed=123,shuffle=42,augmentation_seed=123,classes=classes,
             augmentation=read(DEV/"V4-A/config.json")["augmentation"],size=128,
             mean=PRE.mean,std=PRE.std,resize="bicubic",epochs=[5,25],batch=BATCH,
             optimizer="AdamW",wd=.0001,loss="CE",head_lr=.001,full_lr=[.0003,.00003],
             scheduler="full cosine, last epoch 10%",train_precision="autocast bf16",
             eval_precision="float32",url=WEIGHTS.url,weights=DIGEST,torch=str(torch.__version__),
             torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(),
             runner=t.sha(Path(__file__)),train=len(y),inner=len(vy),
             params=sum(p.numel() for p in net.parameters()))
    t.save_json(path/"config.json",cfg)
    best=None
    history=[]
    criterion=nn.CrossEntropyLoss()
    for epoch in range(1,31):
        if epoch in (1,6):
            opt=phase(net,epoch==6)
        net.train()
        if epoch<=5:
            net.features.eval()
        else:
            scale=.1+.9*(1+math.cos(math.pi*(epoch-6)/24))/2
            for group,lr in zip(opt.param_groups,cfg["full_lr"],strict=True):
                group["lr"]=lr*scale
        order=torch.randperm(len(y),generator=order_rng)
        draws=torch.rand(len(y),5,1,1,1,generator=aug_rng)
        require(torch.equal(order.sort().values,torch.arange(len(y))),"Sampling")
        loss_sum=torch.zeros((),device="cuda")
        for ids,params in zip(order.cuda().split(BATCH),draws.cuda().split(BATCH),strict=True):
            inputs=t.augment(x[ids].float()/255,params,targeted[ids])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=criterion(net(normalize(inputs,mu,sd)),y[ids])
            loss.backward()
            opt.step()
            loss_sum+=loss.detach()*len(ids)
        scores,z=evaluate(net,vx,vy,mu,sd)
        rec=dict(epoch=epoch,loss=float(loss_sum)/len(y),rates=[g["lr"] for g in opt.param_groups],
                 seconds=time.monotonic()-start,**scores)
        require(math.isfinite(rec["loss"]),"Training loss")
        if best is None or scores["macro_f1"]>best["score"]:
            file=path/f"epoch_{epoch:02}.pt"
            with file.open("xb") as f:
                torch.save(dict(config=cfg,epoch=epoch,model_state=net.state_dict(),val_logits=z),f)
            best=dict(epoch=epoch,score=scores["macro_f1"],path=file.name,sha256=t.sha(file))
        history.append(rec)
        t.save_json(path/f"epoch_{epoch:02}.json",rec)
        print(i,epoch,round(scores["macro_f1"],4),round(rec["seconds"],1),flush=True)
    t.save_json(path/"history.json",history)
    t.save_json(path/"selected.json",dict(selection=best,seconds=time.monotonic()-start,
                fold=i,updates=30*math.ceil(len(y)/BATCH),peak_bytes=torch.cuda.max_memory_allocated(),
                pin=PIN,epochs=30))


if __name__=="__main__":
    import sys
    train(int(sys.argv[1]))
