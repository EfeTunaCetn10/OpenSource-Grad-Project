"""Single final train/validation run. No holdout loader."""
import hashlib
import math
import time
from pathlib import Path
import numpy as np
from PIL import ImageOps
import torch
import torchvision
from torch import nn
from torchvision.datasets.folder import pil_loader
from v2_groups import t, DEV, BASE as E0DIR, checked, read, require, phash
from train_v2_e2 import model, phase, normalize, evaluate, BATCH, PRE, WEIGHTS, DIGEST
from train_v2_e3 import distill, frozen, ids, validate_cache

BASE=t.ROOT/'outputs/v2_final'
E5=t.ROOT/'data_external/e5'
PIN='bac3d6f20b4edfa5680d9381651dfdb3f54246c4d5637351ca0dba7a491de6c1'


def loader(p):
    return ImageOps.exif_transpose(pil_loader(p)) if 'data_external' in Path(p).parts else pil_loader(p)


class Folder:
    def __init__(self,rows,classes):
        self.classes=classes
        self.targets=[r['label'] for r in rows]
        self.samples=[]
        self.loader=loader
        for r in rows:
            if 'media' in r:
                p=t.ROOT/r['path']
                require(p.resolve()==p and p.parent in (E5,E5.parent/'v4a_v2/gbif')
                        and t.sha(p)==r['sha256'] and classes[r['label']]=='bug','External identity')
            else:
                p=checked(r,classes)
            self.samples.append((p,r['label']))


def dataset():
    cfg=read(DEV/'V4-B/config.json')
    require(t.sha(E5/'manifest.json')==PIN and t.sha(DEV/'train_v2.json')==cfg['manifest']
            and t.sha(DEV/'val_samples.json')==cfg['validation'],'Parent hashes')
    tr=read(DEV/'train_v2.json')
    rows=tr['train']
    val=read(DEV/'val_samples.json')
    require(len(rows)==7297 and len(val)==1774 and tr['classes']==cfg['classes']
            and all(r['path'].startswith('train/') for r in rows)
            and all(r['path'].startswith('val/') for r in val),'Original partition')
    e=read(E5/'manifest.json')
    seen=read(E0DIR/'scan.json')['phash']
    require(len(seen)==9071,'Development hashes')
    groups=set()
    for r in e['prior']+[a for a in e['new'] if a['decision']=='auxiliary bug only']:
        h=r['sha256']
        p=E5/(str(r['key'])+'.jpg') if 'key' in r else E5.parent/'v4a_v2/gbif'/(h+'.jpg')
        lic=r['media']['license'].replace('http:','https:').rstrip('/')
        day=(r.get('eventDate') or r.get('date'))[:10].replace('-','')
        require(t.sha(p)==h and day not in groups and lic in
                ('https://creativecommons.org/licenses/by/4.0','https://creativecommons.org/publicdomain/zero/1.0'),'GBIF')
        groups.add(day)
        z=phash(loader(p))
        distance=min((a^z).bit_count() for a in seen)
        require(distance>6,'Near duplicate')
        seen.append(z)
        rows.append(dict(provenance=r,media=r['media'],sha256=h,path=str(p.relative_to(t.ROOT)),label=cfg['classes'].index('bug'),
                         day=day,nearest_prior=distance))
    require(len(groups)==17 and len({r['sha256'] for r in rows+val})==9088 and
            not {r['day'] for r in rows}.intersection(r['day'] for r in val),'Overlap')
    BASE.mkdir()
    t.save_json(BASE/'train.json',dict(classes=cfg['classes'],train=rows,parent=cfg['manifest'],gbif=PIN))
    cfg.update(manifest=t.sha(BASE/'train.json'),train=len(rows),validation_size=len(val),
               sources={k:t.sha(t.ROOT/k) for k in [*cfg['sources'],'final_v2.py','train_v2_e2.py','train_v2_e3.py']})
    return rows,val,cfg


def data(rows,classes):
    ds=Folder(rows,classes)
    resize=torchvision.transforms.Resize((128,128),interpolation=PRE.interpolation,antialias=True)
    x=torch.from_numpy(np.stack([np.asarray(resize(ds.loader(p))) for p,_ in ds.samples]))
    return x.cuda(),torch.tensor(ds.targets,device="cuda")


def teacher(rows,va,config):
    i='teacher'
    require(torch.cuda.is_bf16_supported(),'CUDA BF16')
    t.set_seed(123)
    start=time.monotonic()
    tr=dict(train=rows)
    classes=config['classes']
    net=model().to("cuda",memory_format=torch.channels_last)
    x,y=data(tr["train"],classes)
    vx,vy=data(va,classes)
    mu,sd=[torch.tensor(a,device="cuda") for a in (PRE.mean,PRE.std)]
    targeted=torch.tensor([c in t.TARGETS for c in classes],device="cuda")[y]
    order_rng=torch.Generator().manual_seed(42)
    aug_rng=torch.Generator().manual_seed(123)
    path=BASE/i
    path.mkdir()
    cfg=dict(fold=i,pin=PIN,seed=123,shuffle=42,augmentation_seed=123,classes=classes,
             augmentation=read(DEV/"V4-A/config.json")["augmentation"],size=128,
             mean=PRE.mean,std=PRE.std,resize="bicubic",epochs=[5,25],batch=BATCH,
             optimizer="AdamW",wd=.0001,loss="CE",head_lr=.001,full_lr=[.0003,.00003],
             scheduler="full cosine, last epoch 10%",train_precision="autocast bf16",
             eval_precision="float32",url=WEIGHTS.url,weights=DIGEST,torch=str(torch.__version__),
             torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(),
             runner=t.sha(Path(__file__)),train=len(y),validation_size=len(vy),manifest=config["manifest"],validation=config["validation"],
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


@torch.inference_mode()
def generate(rows,choice,meta,file):
    src=BASE/'teacher'/choice['path']
    require(t.sha(src)==meta['teacher'],'Teacher')
    ck=torch.load(src,map_location='cpu',weights_only=True)
    cfg=ck['config']
    require(cfg['weights']==DIGEST and cfg['classes']==meta['classes'] and
            cfg['manifest']==meta['manifest'] and ck['epoch']==choice['epoch'],'Teacher config')
    net=model(False)
    net.load_state_dict(ck['model_state'],strict=True)
    frozen(net.to('cuda',memory_format=torch.channels_last))
    x,y=data(rows,cfg['classes'])
    mu,sd=[torch.tensor(a,device='cuda') for a in (PRE.mean,PRE.std)]
    z=torch.cat([net(normalize(b.float()/255,mu,sd)) for b in x.split(64)]).cpu()
    with file.open('xb') as stream:
        torch.save(dict(meta=meta,ids=ids(rows),logits=z),stream)


def student(rows,val,cfg):
    i='student'
    dest=BASE/i
    dest.mkdir()
    start=time.monotonic()
    choice=read(BASE/'teacher/selected.json')['selection']
    meta=dict(teacher=choice['sha256'],classes=cfg['classes'],manifest=cfg['manifest'])
    file=dest/'teacher_train.pt'
    generate(rows,choice,meta,file)
    target=validate_cache(torch.load(file,map_location='cpu',weights_only=True),rows,meta).cuda()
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
    best=None
    history=[]
    for epoch in range(1,61):
        order=torch.randperm(len(rows),generator=rng)
        draws=torch.rand(len(rows),5,1,1,1,generator=aug_rng)
        schedule=hashlib.sha256(order.numpy().tobytes()+draws.numpy().tobytes()).hexdigest()
        lr=opt.param_groups[0]["lr"]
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
        require(math.isfinite(rec["loss"]),"Student loss")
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
    rows,val,cfg=dataset()
    teacher(rows,val,cfg)
    torch.cuda.empty_cache()
    student(rows,val,cfg)
