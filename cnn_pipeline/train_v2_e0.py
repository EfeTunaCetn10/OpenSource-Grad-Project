"""One 60-epoch V4-A run per sealed fold. No outer evaluation here."""
import shutil
from unittest.mock import patch
from pathlib import Path
import torch
from v2_groups import t, BASE, FOLDS, DEV, Folder, read, require

PIN="59db7afa10ba4b49021e7d5f5e8afa9f57c1be9f8ba7c91e037957b3893e2f68"


def verify():
    require(t.sha(FOLDS/"identity.json")==PIN,"Fold pin")
    identity=read(FOLDS/"identity.json")
    for root,k in [(FOLDS,"files"),(t.ROOT,"sources")]:
        for name,h in identity[k].items():
            require(t.sha(root/name)==h,name)
    require(t.sha(BASE/"scan.json")==identity["scan"],"Scan")


def train_fold(i):
    require(i in range(1,5),"Invalid fold")
    verify()
    src=FOLDS/f"F{i}"
    dest=BASE/f"F{i}"
    data=read(src/"train_v2.json")
    cfg=read(DEV/"V4-A/config.json")
    stats=read(src/"stats.json")
    require(data["classes"]==cfg["classes"] and torch.cuda.is_available() and
            torch.cuda.get_device_name()==cfg["gpu"] and str(torch.__version__)==cfg["torch"],"Backend")
    tr=Folder(data["train"],data["classes"])
    val=Folder(read(src/"val_samples.json"),data["classes"])
    dest.mkdir()
    for name in ("train_v2.json","val_samples.json"):
        shutil.copyfile(src/name,dest/name)
    print("Starting fold",i,len(tr),len(val),flush=True)
    with patch.object(t,"OUT",dest):
        t.train_one(tr,val,32,torch.device("cuda"))
    path=dest/"V4-A"
    actual=read(path/"config.json")
    expected=dict(cfg,mean=stats["mean"],std=stats["std"],manifest=t.sha(src/"train_v2.json"),
                  validation=t.sha(src/"val_samples.json"))
    require(actual==expected,"Protocol drift")
    history=read(path/"history.json")
    best=read(path/"best.json")["macro_f1"]
    require(len(history)==60 and max(history,key=lambda r:r["macro_f1"])["epoch"]==best["epoch"]
            and best["sha256"]==t.sha(path/best["path"]),"Selection")
    t.save_json(dest/"selected.json",dict(fold=i,selection=best,pin=PIN,epochs=len(history),
                seconds=history[-1]["elapsed"],updates=60*((len(tr)+127)//128),
                runner=t.sha(Path(__file__))))
    print("Selected",i,best,flush=True)


if __name__=="__main__":
    import sys
    train_fold(int(sys.argv[1]))
