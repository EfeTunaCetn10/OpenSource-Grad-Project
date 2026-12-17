"""Reuse E0 evaluation after all four KD selections. Explicit E0/E2/E3 names."""
from unittest.mock import patch
from pathlib import Path
import numpy as np
import evaluate_v2_e0 as e0
import train_v2_e3 as kd
from train_v2_e3 import BASE,E0,t,read,require,teacher_choices,torch
from compare_v2_e1 import results
from evaluate_v2_e2 import compare

E2=kd.teacher.BASE
OUT=BASE/"comparison"


def verify_students():
    teachers=teacher_choices()
    with patch.object(e0,"BASE",BASE):
        selections=e0.selection()
    for s,teacher in zip(selections,teachers,strict=True):
        i=s["fold"]
        d=BASE/f"F{i}"
        rows,_,cfg=kd.split(i)
        target=teacher["selection"]["sha256"]
        meta=dict(fold=i,teacher=target,classes=cfg["classes"],manifest=cfg["manifest"],pin=kd.PIN)
        require(t.sha(d/"teacher_train.pt")==s["cache"] and s["runner"]==t.sha(Path(kd.__file__))
                and s["updates"]==read(E0/f"F{i}/selected.json")["updates"],"Identity")
        kd.validate_cache(torch.load(d/"teacher_train.pt",map_location="cpu",weights_only=True),rows,meta)
        ck=torch.load(d/"V4-A"/s["selection"]["path"],map_location="cpu",weights_only=True)
        require(ck["config"]==read(d/"V4-A/config.json") and ck["config"]["teacher"]==meta and
                ck["config"]["cache_sha256"]==s["cache"] and ck["epoch"]==s["selection"]["epoch"] and
                all(ck["config"][k]==v for k,v in cfg.items() if k!="loss"),"Student config")


def renamed(raw,left,right):
    output=dict(raw)
    output["metrics"]={}
    for name,row in raw["metrics"].items():
        r=dict(row)
        a,b=r.pop("e0"),r.pop("e1")
        r[left],r[right]=a,b
        output["metrics"][name]=r
    output["direction"]=right+" minus "+left
    return output


def inheritance(a,b,c):
    require(a.keys()==b.keys()==c.keys(),"Identity mismatch")
    counts={}
    for k in a:
        y=k[4]
        state=("both_correct" if a[k]==y else "teacher_only_correct") if b[k]==y else (
               "teacher_only_wrong" if a[k]==y else "both_wrong")
        r=counts.setdefault(state,dict(n=0,correct=0,same_wrong=0,other_wrong=0))
        r["n"]+=1
        r["correct" if c[k]==y else "same_wrong" if c[k]==b[k] else "other_wrong"]+=1
    return counts


def report():
    a,b,c=map(results,(E0,E2,BASE))
    days=sorted({k[2] for k in a})
    OUT.mkdir()
    original=read(E2/"evaluation/paired.json")
    clarified=renamed(original,"E0","E2")
    clarified.update(legacy_field="e1 denotes the E2 teacher, not the E1 sampler",
                     original_sha256=t.sha(E2/"evaluation/paired.json"))
    t.save_json(OUT/"E2_minus_E0.json",clarified)
    for left,base in [("E0",a),("E2",b)]:
        mats,diff=compare(base,c,days)
        require(mats[1].sum(0).tolist()==read(BASE/"evaluation/metrics.json")["pooled"]["confusion"],
                "OOF matrix")
        t.save_json(OUT/f"E3_minus_{left}.json",renamed(diff,left,"E3"))
    select=lambda x:{k:v for k,v in x.items() if k[4]==3}
    t.save_json(OUT/"inheritance.json",dict(all=inheritance(a,b,c),bug=inheritance(*map(select,(a,b,c)))))
    t.save_json(OUT/"identity.json",dict(script=t.sha(Path(__file__)),teacher_pin=kd.E2_PIN,
                evaluation=t.sha(BASE/"evaluation/identity.json"),files={p.name:t.sha(p) for p in OUT.iterdir()}))


if __name__=="__main__":
    verify_students()
    with patch.object(e0,"BASE",BASE):
        e0.run()
    report()
