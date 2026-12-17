"""Seal all inner-validation winners before reading any outer images."""
import csv
import math
from pathlib import Path
from train_v2_e2 import (t,read,require,verify,BASE,FOLDS,PIN,PRE,BATCH,DIGEST,
                         torch,np,model,data,evaluate)
from v2_groups import BASE as E0,pool
from evaluate_v2_e0 import coverage,grouped
from compare_v2_e1 import results,paired

OUT=BASE/"evaluation"


def choices():
    records=[]
    verify()
    for i in range(1,5):
        path=BASE/f"F{i}"
        rec=read(path/"selected.json")
        item=rec["selection"]
        history=read(path/"history.json")
        cfg=read(path/"config.json")
        require(cfg["runner"]==t.sha(t.ROOT/"train_v2_e2.py") and
                cfg["pin"]==rec["pin"]==PIN and cfg["weights"]==DIGEST and
                rec["fold"]==i and rec["updates"]==30*math.ceil(cfg["train"]/BATCH) and
                rec["epochs"]==len(history)==30 and
                max(history,key=lambda r:r["macro_f1"])["epoch"]==item["epoch"] and
                history[item["epoch"]-1]["macro_f1"]==item["score"] and
                t.sha(path/item["path"])==item["sha256"],"Selection mismatch")
        records.append(rec)
    return records


def compare(a,b,days):
    require(a.keys()==b.keys() and len(days)==79,"Identity mismatch")
    mats=np.zeros((2,79,10,10),dtype=np.int64)
    for k in a:
        j=days.index(k[2])
        mats[0,j,k[4],a[k]]+=1
        mats[1,j,k[4],b[k]]+=1
    delta=paired(*mats)
    weights=np.random.default_rng(42).multinomial(79,np.full(79,1/79),size=10000)
    by_day={k[2]:k[3] for k in a}
    require(all(by_day[k[2]]==k[3] for k in a),"Fold leakage")
    ids=np.array([by_day[d] for d in days])
    worst=[]
    for c in mats:
        group_scores=[]
        for i in range(1,5):
            w=weights*(ids==i)
            n=w@c.sum((1,2))
            group_scores.append(w@c.trace(axis1=1,axis2=2)/np.where(n>0,n,np.nan))
        worst.append(np.min(group_scores,axis=0))
    changes=mats[1].trace(axis1=1,axis2=2)-mats[0].trace(axis1=1,axis2=2)
    return mats,dict(metrics=delta,worst_fold_accuracy_ci=np.nanquantile(worst[1]-worst[0],[.025,.975]).tolist(),
                     net_by_day=dict(zip(days,changes.tolist())),improved=sum(a[k]!=k[4]==b[k] for k in a),
                     worsened=sum(a[k]==k[4]!=b[k] for k in a))


def run():
    selected=choices()
    OUT.mkdir()
    t.save_json(OUT/"choices.json",selected)
    cfg,expected=pool()
    a=results(E0)
    rows,zs,folds=[],[],[]
    mu,sd=[torch.tensor(v,device="cuda") for v in (PRE.mean,PRE.std)]
    net=model(False).to("cuda",memory_format=torch.channels_last)
    for rec in selected:
        i=rec["fold"]
        path=BASE/f"F{i}"
        ck=torch.load(path/rec["selection"]["path"],map_location="cpu",weights_only=True)
        require(ck["config"]==read(path/"config.json") and ck["config"]["classes"]==cfg["classes"]
                and ck["epoch"]==rec["selection"]["epoch"],"Checkpoint")
        net.load_state_dict(ck["model_state"],strict=True)
        samples=read(FOLDS/f"F{i}/outer.json")
        x,y=data(samples,cfg["classes"])
        scores,z=evaluate(net,x,y,mu,sd)
        folds.append(dict(fold=i,n=len(samples),**scores))
        zs.append(z.numpy())
        rows.extend(dict(r,fold=i) for r in samples)
        del x,y
    coverage(rows,expected)
    logits=np.concatenate(zs)
    pooled=t.metrics(np.array([r["label"] for r in rows]),logits)
    pooled["minimum_recall"]=min(pooled["recall"])
    fields=["path","sha256","day","fold","label"]
    b={tuple(r[k] for k in fields):int(p) for r,p in zip(rows,logits.argmax(1),strict=True)}
    days=sorted({k[2] for k in b})
    mats,diff=compare(a,b,days)
    require(mats[1].sum(0).tolist()==pooled["confusion"] and
            mats[0].sum(0).tolist()==read(E0/"evaluation/metrics.json")["pooled"]["confusion"],"Confusion")
    with (OUT/"predictions.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields+["prediction"])
        w.writerows([*k,v] for k,v in b.items())
    np.save(OUT/"logits.npy",logits)
    np.save(OUT/"day_matrices.npy",mats)
    t.save_json(OUT/"paired.json",diff)
    t.save_json(OUT/"metrics.json",dict(pooled=pooled,classes=cfg["classes"],folds=folds,
                days=days,**grouped(mats[1])))
    t.save_json(OUT/"identity.json",dict(pin=PIN,weights=DIGEST,source={p:t.sha(t.ROOT/p)
           for p in ("train_v2_e2.py","evaluate_v2_e2.py","compare_v2_e1.py","evaluate_v2_e0.py")},
           files={p.name:t.sha(p) for p in OUT.iterdir()}))
    print("OOF",len(b),pooled["accuracy"])


if __name__=="__main__":
    run()
