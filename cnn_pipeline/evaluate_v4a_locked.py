"""Single-use CPU evaluation. Requires the externally recorded freeze digest."""
import argparse
from collections import Counter, defaultdict
import csv

import torch
from torchvision.datasets.folder import pil_loader

from freeze_v4a import (ROOT, LOCK, DATA, TARGETS, Q, check, digest, infer, models,
                         ptq, read, require, save_json, setup, train, versions)

OUT = ROOT/"outputs/v4a_locked_v1"


def verify_lock(expected):
    check(LOCK,expected)
    lock = read(LOCK)
    require(lock["versions"]==versions() and lock["test_targets"]==TARGETS and
            lock["candidate"]=="V4-A.seed123.S3.e23.PTQ.v1", "Wrong candidate or runtime")
    for path,h in lock["sha256"].items():
        check(ROOT.parent/path,h)
    for path,h in lock["stage2_readonly"].items():
        check(ptq.STAGE/path,h)
    check(ptq.SOURCE,ptq.DIGEST)
    check(DATA/"split_manifest.json",train.SPLIT_SHA)
    return lock["config"]


def inventory(cfg):
    manifest = read(DATA/"split_manifest.json")
    summary = read(ROOT/"docs/insect_detect_split_summary.json")
    require(all(summary[k]==manifest[k] for k in ("archive_sha256","class_to_idx","groups","classes")),
            "Split summary")
    check(DATA.parent/"source"/manifest["archive"],manifest["archive_sha256"])
    classes = cfg["classes"]
    require(manifest["class_to_idx"]=={c:i for i,c in enumerate(classes)}, "Class order")
    declared = {}
    splits = {"train":7297,"val":1774,"test":1624}
    owners = {}
    counts = Counter()
    for r in manifest["samples"]:
        split,name,day = r["split"],r["class"],r["day"]
        key = r["destination"]
        path = DATA/key
        group = manifest["groups"][r["group"]]
        require(split in splits and name in classes and group["split"]==split and day in group["days"]
                and path.name[:8]==day and path.parent==DATA/split/name and key not in declared,
                "Invalid membership "+key)
        for field in ("source","sha256","day","group"):
            require(owners.setdefault((field,r[field]),split)==split, "Split leakage "+field)
        check(path,r["sha256"])
        counts[split,name]+=1
        declared[key]=r
    for split,n in splits.items():
        actual = {str(p.relative_to(DATA)) for p in (DATA/split).rglob("*") if p.is_file()}
        require(len(actual)==n and actual=={k for k,r in declared.items() if r["split"]==split},
                "Inventory "+split)
        require(all(counts[split,c]==manifest["classes"][c][split]>0 for c in classes),
                "Class counts")
    for split,rows in [("train",read(train.OUT/"train_v2.json")["train"]),
                       ("val",read(train.OUT/"val_samples.json"))]:
        require(len(set(r["path"] for r in rows))==len(rows)==splits[split], "V2 count")
        for r in rows:
            ref = declared[r["path"]]
            require((ref["split"],ref["class"],ref["day"],ref["sha256"])==
                    (split,classes[r["label"]],r["day"],r["sha256"]), "V2 alignment")
    records = [declared[k] for k in sorted(declared) if declared[k]["split"]=="test"]
    return records,dict(counts=splits,archive=manifest["archive_sha256"],split=train.SPLIT_SHA,
                        days=len({r["day"] for r in records}),groups=len({r["group"] for r in records}),
                        cross_split_overlap=0,files_verified=len(declared))


def transitions(y,a,b):
    return dict(agreement=int((a==b).sum()),changed=int((a!=b).sum()),
                lost=int(((a==y)&(b!=y)).sum()),gained=int(((a!=y)&(b==y)).sum()),
                wrong_to_wrong=int(((a!=b)&(a!=y)&(b!=y)).sum()))


def summarize(y,z):
    r = ptq.scores(y,z)
    pred = z.argmax(1)
    independent = torch.bincount(y*10+pred,minlength=100).view(10,10)
    require(independent.tolist()==r["confusion"],"Confusion mismatch")
    r["support"]=independent.sum(1).tolist()
    r["correct"]=int((y==pred).sum())
    return r


def evaluate(expected):
    require(not OUT.exists(),"Evaluation already reserved")
    setup()
    cfg = verify_lock(expected)
    model_cfg,net,params = models()
    require(cfg==read(train.OUT/"V4-A/config.json") and
            all(cfg[k]==model_cfg[k] for k in ("seed","classes","mean","std","size")), "Config")
    OUT.mkdir()
    save_json(OUT/"reservation.json",dict(identity=expected,targets=TARGETS))
    records,integrity = inventory(cfg)
    save_json(OUT/"integrity.json",integrity)
    print("Inventory verified",integrity,flush=True)
    transform = ptq.build_insect_eval_transform(cfg["mean"],cfg["std"],32)
    images = torch.stack([transform(pil_loader(DATA/r["destination"])) for r in records])
    y = torch.tensor([cfg["classes"].index(r["class"]) for r in records])
    fp,integer = infer(net,params,images)
    a,b = fp.argmax(1),integer.argmax(1)
    report = dict(identity=expected,classes=cfg["classes"],fp32=summarize(y,fp),
                  int8=summarize(y,integer),transitions=transitions(y,a,b))
    report["acceptance"] = {k:report["int8"][k]>=v for k,v in TARGETS.items()}
    val = read(Q/"validation.json")
    report["test_minus_validation"] = {k:{m:report[k][m]-val[source][m] for m in
        ("accuracy","macro_recall","macro_precision","macro_f1","minimum_recall")}
        for k,source in [("fp32","cpu"),("int8","int8")]}
    days = defaultdict(list)
    with (OUT/"predictions.csv").open("x",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["path","image_sha256","day","group","label","class_name",
                    "fp32_prediction","int8_prediction"])
        for i,r in enumerate(records):
            days[r["day"]].append(i)
            w.writerow([r["destination"],r["sha256"],r["day"],r["group"],int(y[i]),
                        r["class"],int(a[i]),int(b[i])])
    report["days"] = {d:dict(n=len(ids),support=torch.bincount(y[ids],minlength=10).tolist(),
                            fp32=int((a[ids]==y[ids]).sum()),int8=int((b[ids]==y[ids]).sum()))
                      for d,ids in sorted(days.items())}
    verify_lock(expected)
    save_json(OUT/"metrics.json",report)
    save_json(OUT/"final.json",dict(candidate=expected,sha256={p.name:digest(p) for p in OUT.iterdir()}))
    print("Evaluation sealed",digest(OUT/"final.json"),report["acceptance"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest_sha256")
    evaluate(parser.parse_args().manifest_sha256)
