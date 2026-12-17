"""E0 train_one with only its training order replaced. No writes under E0."""
from pathlib import Path
from types import FunctionType
import shutil
import numpy as np
import torch
from train_v2_e0 import verify, PIN
from v2_groups import BASE as E0, FOLDS, Folder, t, require, read

BASE=t.ROOT/"outputs/v4a_v2_e1"


class DaySampler:
    def __init__(self,rows,seed=42):
        self.rng=torch.Generator().manual_seed(seed)
        self.labels=np.asarray([r["label"] for r in rows])
        self.groups={}
        for idx,r in enumerate(rows):
            self.groups.setdefault(r["label"],{}).setdefault(r["day"],[]).append(idx)
        self.counts=np.bincount(self.labels)
        self.exposures=[]

    def draw(self):
        indices=[]
        for c,by_day in sorted(self.groups.items()):
            days=sorted(by_day)
            assignments=torch.randint(len(days),(int(self.counts[c]),),generator=self.rng)
            counts=torch.bincount(assignments,minlength=len(days)).tolist()
            for day,count in zip(days,counts,strict=True):
                # Uniform random cycles: exhaust each group before repeating.
                pool=by_day[day]
                while count:
                    n=min(count,len(pool))
                    perm=torch.randperm(len(pool),generator=self.rng)[:n]
                    indices.extend(pool[k] for k in perm.tolist())
                    count-=n
        order=torch.tensor(indices)[torch.randperm(len(indices),generator=self.rng)]
        require(np.array_equal(np.bincount(self.labels[order.numpy()]),self.counts),"Class drift")
        self.exposures.append(np.bincount(order.numpy(),minlength=len(self.labels)))
        return order


class TrainingOrder:
    """Local binding for train_one only. Augmentation and model RNGs stay intact."""
    def __init__(self,sampler):
        self.sampler=sampler

    def __getattr__(self,name):
        return getattr(torch,name)

    def randperm(self,n,*,generator):
        require(n==len(self.sampler.labels) and generator.initial_seed()==42,"Unexpected ordering call")
        return self.sampler.draw()


def fold_data(i):
    require(i in range(1,5),"Invalid fold")
    verify()
    src=FOLDS/f"F{i}"
    train=read(src/"train_v2.json")["train"]
    val=read(src/"val_samples.json")
    require(not {r["day"] for r in train}.intersection(r["day"] for r in val),"Split overlap")
    return train,val


def train_fold(i):
    rows,val=fold_data(i)
    cfg=read(E0/f"F{i}/V4-A/config.json")
    require(torch.cuda.get_device_name()==cfg["gpu"] and str(torch.__version__)==cfg["torch"],"Backend")
    tr,va=Folder(rows,cfg["classes"]),Folder(val,cfg["classes"])
    sampler=DaySampler(rows)
    dest=BASE/f"F{i}"
    dest.mkdir()
    for name in ("train_v2.json","val_samples.json"):
        shutil.copyfile(FOLDS/f"F{i}"/name,dest/name)
    runner=t.sha(Path(__file__))
    t.save_json(dest/"sampling.json",dict(pin=PIN,runner=runner,seed=42,
                policy="independent uniform day draws within label, shuffled image cycles, global shuffle"))
    train=FunctionType(t.train_one.__code__,dict(vars(t),OUT=dest,torch=TrainingOrder(sampler)))
    train(tr,va,32,torch.device("cuda"))
    path=dest/"V4-A"
    require(read(path/"config.json")==cfg,"Protocol drift")
    history=read(path/"history.json")
    item=read(path/"best.json")["macro_f1"]
    require(len(history)==len(sampler.exposures)==60 and
            max(history,key=lambda r:r["macro_f1"])["epoch"]==item["epoch"] and
            t.sha(path/item["path"])==item["sha256"],"Selection")
    exposure=np.array(sampler.exposures,dtype=np.int32)
    require(np.all(exposure.sum(1)==len(rows)),"Draw count")
    np.save(dest/"exposures.npy",exposure)
    t.save_json(dest/"selected.json",dict(fold=i,pin=PIN,selection=item,epochs=60,runner=runner,
                seconds=history[-1]["elapsed"],updates=60*((len(rows)+127)//128),
                exposure_sha256=t.sha(dest/"exposures.npy")))
    print("Selected",i,item,flush=True)


if __name__=="__main__":
    import sys
    train_fold(int(sys.argv[1]))
