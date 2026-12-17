"""Run only the two approved model seeds, one fresh CUDA process per seed."""
import json
from pathlib import Path
import sys
import time
import torch
from torchvision.datasets import ImageFolder
import train_v4 as t
import prune_v4a as p
import ptq_v4a as q

read = lambda path: json.loads(path.read_text())
base = Path(__file__).resolve().parents[1]
original = t.OUT/"V4-A"


def selected(folder, epochs, parent):
    stage = read(folder/"stage.json")
    assert (stage["epochs"],stage["parent"],stage["lr"],stage["eta_min"],stage["weight_decay"]) == (
        epochs,parent,.0003,.00001,.0001)
    records = [read(folder/f"epoch_{i:02}.json") for i in range(1,epochs+1)]
    best = max(records, key=lambda r:(p.accepted(r),r["macro_f1"]))
    assert best == read(folder/"best.json")
    assert t.sha(folder/best["checkpoint"]) == best["sha256"]
    return best


def verify(folder, parent):
    for i,(widths,n) in enumerate(p.PLAN,1):
        sub = folder/f"stage{i}"
        assert read(sub/"stage.json")["widths"] == list(widths)
        best = selected(sub,n,parent)
        parent = best["sha256"]
    return best


def preflight():
    cfg = read(original/"config.json")
    identity = read(q.DEST/"identity.json")
    assert cfg["device"]=="cuda" and cfg["gpu"]==torch.cuda.get_device_name()
    assert cfg["torch"] == str(torch.__version__) and cfg["seed"]==123
    assert cfg["shuffle_seed"]==42 and cfg["augmentation_seed"]==123
    assert cfg["epochs"]==sum(n for _,n in p.PLAN)==60
    for k,h in {**cfg["sources"],**identity["sources"]}.items():
        assert t.sha(t.ROOT/k)==h
    for k,h in identity["hashes"].items():
        assert t.sha(q.DEST/k)==h
    assert q.CAL_SHA==identity["selection"]==t.sha(q.CAL)
    assert read(original/"best.json")["macro_f1"]["sha256"]==p.SOURCE_SHA==t.sha(p.SOURCE)
    assert verify(p.DEST,p.SOURCE_SHA)["sha256"]==q.DIGEST==identity["checkpoint"]==t.sha(q.SOURCE)
    assert read(p.DEST/"baseline.json")["config"]==cfg
    return cfg


def folder(cfg,split):
    assert split in ("train","val")
    rows = (q.checked_json(t.OUT/"train_v2.json",cfg["manifest"])["train"] if split=="train"
            else q.checked_json(t.OUT/"val_samples.json",cfg["validation"]))
    root = t.ROOT/"data/insects"
    ds = ImageFolder(root/split)
    assert ds.classes==cfg["classes"] and len(ds)==len(rows)
    for (name,y),r in zip(ds.samples,rows,strict=True):
        path = Path(name)
        assert path==root/r["path"]==path.resolve() and y==r["label"] and t.sha(path)==r["sha256"]
    if split=="train":
        mu,sd=t.normalize_stats(t.pixels(ds,32))
        assert mu.tolist()==cfg["mean"] and sd.tolist()==cfg["std"]
    return ds


def run(seed):
    if seed not in (42,456) or not __debug__:
        raise ValueError("Invalid run")
    cfg = preflight()
    tr,va = folder(cfg,"train"),folder(cfg,"val")
    dest=base/f"seed{seed}"
    dest.mkdir()
    print("Preflight PASS",seed,len(tr),len(va),flush=True)
    t.train_one(tr,va,32,torch.device("cuda"),seed,dest)
    a=dest/"V4-A"
    actual=read(a/"config.json")
    assert actual==dict(cfg,seed=seed,sources={**cfg["sources"],"train_v4.py":t.sha(Path(t.__file__))})
    hist=read(a/"history.json")
    assert len(hist)==60
    assert all(x["schedule_sha256"]==y["schedule_sha256"]
               for x,y in zip(hist,read(original/"history.json"),strict=True))
    best=read(a/"best.json")["macro_f1"]
    assert best["epoch"]==max(hist,key=lambda r:r["macro_f1"])["epoch"]
    pruning=dest/"prune"
    p.run(a/best["path"],best["sha256"],pruning,seed)
    final=verify(pruning,best["sha256"])
    start=time.monotonic()
    ptq=dest/"ptq_v1"
    q.run(pruning/"stage3"/final["checkpoint"],final["sha256"],ptq,seed,final)
    assert t.sha(ptq/"calibration.json")==t.sha(q.DEST/"calibration.json")
    t.save_json(dest/"complete.json",dict(seed=seed,epochs=120,ptq_seconds=time.monotonic()-start,
        runner=t.sha(Path(__file__)),identity=t.sha(ptq/"identity.json")))
    print("Completed",seed,read(ptq/"validation.json")["int8"]["accuracy"])


if __name__=="__main__":
    run(int(sys.argv[1]))
