"""Evaluate once all four choices are sealed. Resample entire capture days."""
import csv
import numpy as np
import torch
from train_v2_e0 import verify, PIN
from v2_groups import t, BASE, FOLDS, Folder, read, require, pool


def selection():
    selections=[]
    for i in range(1,5):
        path=BASE/f"F{i}"
        rec=read(path/"selected.json")
        item=rec["selection"]
        history=read(path/"V4-A/history.json")
        require(rec["pin"]==PIN and rec["fold"]==i and len(history)==rec["epochs"]==60 and
                item["epoch"]==max(history,key=lambda r:r["macro_f1"])["epoch"] and
                item==read(path/"V4-A/best.json")["macro_f1"] and
                t.sha(path/"V4-A"/item["path"])==item["sha256"],"Unsealed selection")
        selections.append(rec)
    return selections


def batch_metrics(c):
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    n=c.sum(-1)
    pred=c.sum(-2)
    rec=tp/np.maximum(n,1)
    f1=2*tp/np.maximum(n+pred,1)
    return np.stack([tp.sum(-1)/n.sum(-1),rec.mean(-1),f1.mean(-1),rec.min(-1)],axis=-1)


def grouped(c):
    names=["accuracy","macro_recall","macro_f1","minimum_recall"]
    scaled=c/c.sum((1,2))[:,None,None]
    n=c.sum(2)
    tp=c.diagonal(axis1=1,axis2=2)
    day_acc=tp.sum(1)/n.sum(1)
    summary=[]
    for j in range(10):
        rates=tp[n[:,j]>0,j]/n[n[:,j]>0,j]
        summary.append(dict(days=len(rates),mean=float(rates.mean()),std=float(rates.std(ddof=1)),
                            minimum=float(rates.min()),maximum=float(rates.max())))
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(c),np.full(len(c),1/len(c)),size=10000)
    draws=(weights@c.reshape(len(c),-1)).reshape(-1,10,10)
    ok=(draws.sum(2)>0).all(1)
    scores=batch_metrics(draws)
    def ci(x):
        return np.quantile(x,[.025,.975]).tolist()
    intervals={name:ci(scores[:,i] if not i else scores[ok,i]) for i,name in enumerate(names)}
    intervals["day_accuracy"]=ci(weights@day_acc/len(c))
    return dict(day_weighted=dict(zip(names,batch_metrics(scaled.sum(0)).tolist())),
                class_day=summary,missing=int((~ok).sum()),ci95=intervals)


def coverage(rows,expected):
    require(len(rows)==len(expected) and len({r["sha256"] for r in rows})==len(rows)
            and {r["sha256"] for r in rows}=={r["sha256"] for r in expected},"OOF partition")


@torch.inference_mode()
def run():
    verify()
    selected=selection()
    cfg,expected=pool()
    out=BASE/"evaluation"
    out.mkdir()
    t.save_json(out/"choices.json",selected)
    rows,all_z,folds=[],[],[]
    device=torch.device("cuda")
    for rec in selected:
        i=rec["fold"]
        path=BASE/f"F{i}/V4-A"
        ck=torch.load(path/rec["selection"]["path"],map_location="cpu",weights_only=True)
        net=t.model(32)
        net.load_state_dict(ck["model_state"],strict=True)
        net.eval().to(device)
        sample=read(FOLDS/f"F{i}/outer.json")
        ds=Folder(sample,cfg["classes"])
        mu,sd=[torch.tensor(ck["config"][k],device=device) for k in ("mean","std")]
        x=((t.pixels(ds,32).to(device).float()/255-mu)/sd).permute(0,3,1,2)
        z=torch.cat([net(b) for b in x.split(128)]).cpu().numpy()
        metrics=t.metrics(np.array(ds.targets),z)
        folds.append(dict(fold=i,n=len(sample),minimum_recall=min(metrics["recall"]),**metrics))
        rows.extend([dict(r,fold=i) for r in sample])
        all_z.append(z)
    coverage(rows,expected)
    z=np.concatenate(all_z)
    y=np.array([r["label"] for r in rows])
    a=z.argmax(1)
    days=np.array([r["day"] for r in rows])
    unique=np.unique(days)
    c=np.stack([np.bincount((10*y+a)[days==d],minlength=100).reshape(10,10) for d in unique])
    metrics=t.metrics(y,z)
    require(c.sum(0).tolist()==metrics["confusion"] and len(unique)==79,"Day alignment")
    days_report={d:dict(n=int(cm.sum()),correct=int(cm.trace()),support=cm.sum(1).tolist(),
                       tp=cm.diagonal().tolist(),accuracy=float(cm.trace()/cm.sum()))
                 for d,cm in zip(unique,c)}
    t.save_json(out/"metrics.json",dict(pooled=dict(metrics,minimum_recall=min(metrics["recall"])),
           folds=folds,days=days_report,classes=cfg["classes"],**grouped(c)))
    with (out/"predictions.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["path","sha256","day","fold","label","prediction"])
        for r,p in zip(rows,a,strict=True):
            w.writerow([r[k] for k in ("path","sha256","day","fold","label")]+[int(p)])
    np.save(out/"logits.npy",z)
    t.save_json(out/"identity.json",dict(pin=PIN,script=t.sha(t.ROOT/"evaluate_v2_e0.py"),
                files={p.name:t.sha(p) for p in out.iterdir()}))
    print("OOF",len(y),metrics["accuracy"])


if __name__=="__main__":
    run()
