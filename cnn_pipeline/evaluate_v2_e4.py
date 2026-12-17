"""V4-B OOF evaluation and paired comparisons, no teacher inference."""
import csv
from pathlib import Path
from train_v2_e4 import (BASE,E0,E3,t,split,cached,read,require,torch,np,teacher_choices,verify_e3)
from train_v2_e0 import PIN,FOLDS
from v2_groups import Folder,pool
from evaluate_v2_e0 import grouped,coverage
from compare_v2_e1 import results
from evaluate_v2_e2 import compare
from evaluate_v2_e3 import E2,renamed,inheritance

OUT=BASE/"evaluation"


def selection():
    verify_e3()
    records=[]
    for i,choice in enumerate(teacher_choices(),1):
        folder=BASE/f"F{i}"
        path=folder/"V4-B"
        rec=read(folder/"selected.json")
        item=rec["selection"]
        cfg=read(path/"config.json")
        hist=read(path/"history.json")
        previous=read(E3/f"F{i}/V4-A/config.json")
        rows,_,_=split(i)
        meta=cfg["teacher"]
        require(meta==previous["teacher"] and meta["teacher"]==choice["selection"]["sha256"],"Teacher")
        cached(i,rows,meta)
        require(cfg["runner"]==t.sha(t.ROOT/"train_v2_e4.py")==rec["runner"] and
                all(cfg[k]==v for k,v in previous.items() if k not in
                    ("size","parameters","mean","std","runner")),"Recipe drift")
        require(cfg["size"]==48 and cfg["parameters"]==260394 and
                rec["fold"]==i and rec["pin"]==PIN and rec["epochs"]==len(hist)==60 and
                rec["updates"]==read(E3/f"F{i}/selected.json")["updates"] and
                rec["cache"]==cfg["cache_sha256"],"Protocol")
        require(item==read(path/"best.json")["macro_f1"] and
                max(hist,key=lambda r:r["macro_f1"])["epoch"]==item["epoch"] and
                hist[item["epoch"]-1]["macro_f1"]==item["score"] and
                t.sha(path/item["path"])==item["sha256"],"Selection")
        mu,sd=t.normalize_stats(t.pixels(Folder(rows,cfg["classes"]),48))
        require(mu.tolist()==cfg["mean"] and sd.tolist()==cfg["std"],"Training-only stats")
        records.append(rec)
    return records


def geometry(widths):
    h,c,base=48,3,0
    layers=[]
    for j,out in enumerate((*widths,64,10)):
        conv=j<6
        side=h if conv else 1
        cin=c if conv else h*h*c
        k=cin*(9 if conv else 1)
        tiles=(out+7)//8
        stored=side//2 if j in t.POOLS else side
        end=base+tiles*k
        layers.append(dict(name=f"C{j+1}" if conv else f"FC{j-5}",cin=cin,cout=out,
            K=k,tiles=tiles,row=side*cin,words=stored**2*tiles,base=base,end=end,
            mac=side**2*k*out,weights=k*out,folded=(k+1)*out))
        c,h,base=out,stored,end
    return dict(layers=layers,bank=base,packed=base*8,
                **{k:sum(l[k] for l in layers) for k in ("mac","weights","folded")},
                **{"max_"+k:max(l[k] for l in layers) for k in ("K","row","cin","words","tiles")})


def ratio(e0,e2,e4):
    return (e4-e0)/(e2-e0) if e2!=e0 else None


@torch.inference_mode()
def run():
    selected=selection()
    OUT.mkdir()
    t.save_json(OUT/"choices.json",selected)
    cfg,expected=pool()
    rows,zs,folds=[],[],[]
    for rec in selected:
        i=rec["fold"]
        path=BASE/f"F{i}/V4-B"
        ck=torch.load(path/rec["selection"]["path"],map_location="cpu",weights_only=True)
        conf=ck["config"]
        require(conf==read(path/"config.json") and conf["classes"]==cfg["classes"] and
                ck["epoch"]==rec["selection"]["epoch"],"Model")
        net=t.model(48)
        net.load_state_dict(ck["model_state"],strict=True)
        net.cuda().eval()
        sample=read(FOLDS/f"F{i}/outer.json")
        ds=Folder(sample,conf["classes"])
        mu,sd=[torch.tensor(conf[k],device="cuda") for k in ("mean","std")]
        x=((t.pixels(ds,48).cuda().float()/255-mu)/sd).permute(0,3,1,2)
        z=torch.cat([net(b) for b in x.split(128)]).cpu().numpy()
        metrics=t.metrics(np.array(ds.targets),z)
        folds.append(dict(fold=i,n=len(sample),minimum_recall=min(metrics["recall"]),**metrics))
        rows.extend(dict(r,fold=i) for r in sample)
        zs.append(z)
    coverage(rows,expected)
    z=np.concatenate(zs)
    pooled=t.metrics(np.array([r["label"] for r in rows]),z)
    pooled["minimum_recall"]=min(pooled["recall"])
    fields=["path","sha256","day","fold","label"]
    b={tuple(r[k] for k in fields):int(p) for r,p in zip(rows,z.argmax(1),strict=True)}
    days=sorted({k[2] for k in b})
    refs={name:results(root) for name,root in (("E0",E0),("E2",E2),("E3",E3))}
    pairs={}
    for name,ref in refs.items():
        mats,diff=compare(ref,b,days)
        require(mats[1].sum(0).tolist()==pooled["confusion"],"Matrix")
        pairs[name]=renamed(diff,name,"E4")
    transfers={k:ratio(m["E0"],pairs["E2"]["metrics"][k]["E2"],m["E4"])
               for k,m in pairs["E0"]["metrics"].items()}
    t.save_json(OUT/"comparisons.json",dict(paired=pairs,transfer=transfers,
                inheritance=inheritance(refs["E0"],refs["E2"],b)))
    with (OUT/"predictions.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields+["prediction"])
        w.writerows([*key,p] for key,p in b.items())
    np.save(OUT/"logits.npy",z)
    np.save(OUT/"daily_E3_E4.npy",mats)
    t.save_json(OUT/"metrics.json",dict(pooled=pooled,folds=folds,days=days,classes=cfg["classes"],
                                       **grouped(mats[1])))
    t.save_json(OUT/"geometry.json",dict(full=geometry(t.WIDTHS),proposed=geometry((8,16,16,24,32,40))))
    t.save_json(OUT/"identity.json",dict(pin=PIN,source=t.sha(Path(__file__)),
                files={p.name:t.sha(p) for p in OUT.iterdir()}))
    print("OOF",len(b),pooled["accuracy"])


if __name__=="__main__":
    run()
