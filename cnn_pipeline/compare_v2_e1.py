"""Paired evaluation from fixed day-fold predictions. No retraining."""
import csv
import numpy as np
from train_v2_e1 import BASE,E0,FOLDS,read,t,require
from evaluate_v2_e0 import batch_metrics

OUT=BASE/"comparison"
KEYS=["accuracy","macro_recall","macro_f1","minimum_recall","day_accuracy","bug_daily"]


def paired(c0,c1):
    require(c0.shape==c1.shape and np.array_equal(c0.sum(2),c1.sum(2)),"Unpaired")
    n=len(c0)
    draws=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=10000)
    w=np.vstack([np.ones(n),draws])
    def scores(c):
        total=(w@c.reshape(n,-1)).reshape(-1,10,10)
        day=c.trace(axis1=1,axis2=2)/c.sum((1,2))
        bugs=c[:,3,:].sum(1)
        weights=w@(bugs>0)
        rate=(w@(c[:,3,3]/np.maximum(bugs,1)))/np.where(weights>0,weights,np.nan)
        pooled=batch_metrics(total)
        pooled[(total.sum(2)==0).any(1),1:]=np.nan
        return np.column_stack((pooled,w@day/n,rate))
    a,b=scores(c0),scores(c1)
    d=b-a
    return {k:dict(e0=a[0,j],e1=b[0,j],delta=d[0,j],
                  interval=np.nanquantile(d[1:,j],[.025,.975]).tolist(),
                  valid=int(np.isfinite(d[1:,j]).sum())) for j,k in enumerate(KEYS)}


def results(root):
    path=root/"evaluation"
    for name,h in read(path/"identity.json")["files"].items():
        require(t.sha(path/name)==h,name)
    with (path/"predictions.csv").open() as f:
        items=list(csv.DictReader(f))
    rows={(r["path"],r["sha256"],r["day"],int(r["fold"]),int(r["label"])):int(r["prediction"]) for r in items}
    require(len(rows)==len(items)==9071,"OOF")
    return rows


def exposure(i):
    path=BASE/f"F{i}"
    rows=read(FOLDS/f"F{i}/train_v2.json")["train"]
    require(t.sha(path/"exposures.npy")==read(path/"selected.json")["exposure_sha256"],"Counters")
    counts=np.load(path/"exposures.npy")
    require(counts.shape==(60,len(rows)) and np.all(counts.sum(1)==len(rows)),"Draws")
    unique=(counts>0).sum(1)
    all_groups=[]
    labels=np.array([r["label"] for r in rows])
    days=np.array([r["day"] for r in rows])
    for c in range(10):
        require((counts[:,labels==c].sum(1)==(labels==c).sum()).all(),"Count drift")
        for day in np.unique(days[labels==c]):
            mask=(labels==c)&(days==day)
            x=counts[:,mask]
            all_groups.append(dict(fold=i,label=c,day=str(day),size=int(mask.sum()),draws=int(x.sum()),
                                   ratio=float(x.mean()),peak=int(x.max())))
    return dict(size=len(rows),unique_mean=float(unique.mean()),coverage=float(unique.mean()/len(rows)),
                seen_60=int((counts.sum(0)>0).sum()),max_60=int(counts.sum(0).max()),
                histogram=np.bincount(counts.ravel()).tolist(),groups=all_groups)


def run():
    a,b=results(E0),results(BASE)
    require(a.keys()==b.keys(),"Sample identity mismatch")
    days=sorted({k[2] for k in a})
    require(len(days)==79,"Days")
    mats=np.zeros((2,79,10,10),dtype=np.int64)
    for k in a:
        for j,p in enumerate((a[k],b[k])):
            mats[j,days.index(k[2]),k[4],p]+=1
    m0,m1=mats
    stats=paired(m0,m1)
    OUT.mkdir()
    changes=[]
    with (OUT/"days.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["day","n","accuracy0","accuracy1","net_correct","fly_sarco0","fly_sarco1",
                         "bug_n","bug_correct0","bug_correct1"])
        for day,x,y in zip(days,m0,m1):
            delta=int(y.trace()-x.trace())
            writer.writerow([day,x.sum(),x.trace()/x.sum(),y.trace()/y.sum(),delta,
                             x[4,5],y[4,5],x[3].sum(),x[3,3],y[3,3]])
            changes.append(delta)
    t.save_json(OUT/"exposure.json",[exposure(i) for i in range(1,5)])
    np.save(OUT/"day_matrices.npy",mats)
    t.save_json(OUT/"paired.json",dict(metrics=stats,days=days,changes=changes,
              without_july19=[batch_metrics(c[np.array(days)!="20230719"].sum(0)).tolist() for c in mats],
              transitions=dict(improved=sum(a[k]!=k[4]==b[k] for k in a),
                               worsened=sum(a[k]==k[4]!=b[k] for k in a))))





def worst_fold_ci():
    reference=results(E0)
    order=read(OUT/"paired.json")["days"]
    fold_by_day={k[2]:k[3] for k in reference}
    require(all(fold_by_day[k[2]]==k[3] for k in reference),"Fold leakage")
    folds=np.array([fold_by_day[d] for d in order])
    a,b=np.load(OUT/"day_matrices.npy")
    w=np.random.default_rng(42).multinomial(len(order),np.full(len(order),1/len(order)),size=10000)
    def worst(c):
        numer=c.trace(axis1=1,axis2=2)
        denom=c.sum((1,2))
        rates=[]
        for i in range(1,5):
            weights=w*(folds==i)
            n=weights@denom
            rates.append(weights@numer/np.where(n>0,n,np.nan))
        return np.min(rates,axis=0)
    delta=worst(b)-worst(a)
    return dict(interval=np.nanquantile(delta,[.025,.975]).tolist(),valid=int(np.isfinite(delta).sum()))


if __name__=="__main__":
    run()
    t.save_json(OUT/"worst.json",worst_fold_ci())
