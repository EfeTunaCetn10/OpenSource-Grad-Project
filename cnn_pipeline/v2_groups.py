"""Development-only nested day splits. No access to the historical holdout."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import train_v4 as t

BASE=t.ROOT/"outputs/v4a_v2_e0"
DATA=t.ROOT/"data/insects"
DEV=t.ROOT/"outputs/v4_20261216"
FOLDS=BASE/"folds"
DCT=np.cos(np.pi/32*np.outer(np.arange(8),np.arange(32)+.5))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def phash(im):
    gray=np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS))
    z=(DCT@gray@DCT.T).ravel()
    return int.from_bytes(np.packbits(z>np.median(z[1:])).tobytes(),"big")


def checked(row,classes):
    split=row["path"].split("/")[0]
    p=DATA/row["path"]
    require(split in ("train","val") and p.parent==DATA/split/classes[row["label"]]
            and p.name[:8]==row["day"] and p.resolve()==p and t.sha(p)==row["sha256"],"Sample")
    return p


def pool():
    cfg=read(DEV/"V4-A/config.json")
    for path,k in [("train_v2.json","manifest"),("val_samples.json","validation")]:
        require(t.sha(DEV/path)==cfg[k],"Manifest hash")
    rows=read(DEV/"train_v2.json")["train"]+read(DEV/"val_samples.json")
    require(len(rows)==len({r["sha256"] for r in rows})==9071,"Unique inventory")
    return cfg,rows


def scan():
    cfg,rows=pool()
    hashes=[]
    for r in rows:
        with Image.open(checked(r,cfg["classes"])) as im:
            hashes.append(phash(im))
    h=np.asarray(hashes,dtype=np.uint64)
    days=np.array([int(r["day"]) for r in rows])
    pairs=[]
    for i in range(len(h)):
        dist=np.bitwise_count(h[:i]^h[i])
        for j in np.flatnonzero((dist<=4)&(days[:i]!=days[i])):
            pairs.append([i,int(j),int(dist[j])])
    print("Cross-day pHash <=4",len(pairs),pairs[:12])
    BASE.mkdir()
    t.save_json(BASE/"scan.json",dict(phash=hashes,cross_day=pairs))


def partition(m):
    rng=np.random.default_rng(42)
    best=float("inf")
    for _ in range(4096):
        g=rng.permutation(len(m))%4
        n=np.stack([m[g==i].sum(0) for i in range(4)])
        k=np.stack([(m[g==i]>0).sum(0) for i in range(4)])
        if n.min()<25 or k.min()<2:
            continue
        score=(np.mean((n*4/m.sum(0)-1)**2)+np.mean((n.sum(1)*4/m.sum()-1)**2)
               +.25*np.mean((k*4/(m>0).sum(0)-1)**2))
        if score<best:
            best=score
            sel=g
    require(np.isfinite(best),"No outer allocation")
    for f in range(4):
        z=m[sel!=f]
        rng=np.random.default_rng(123+f)
        best=float("inf")
        for _ in range(8192):
            mask=rng.permutation(len(z))<12
            n=z[mask].sum(0)
            if n.min()<25 or (z[mask]>0).sum(0).min()<3 or (z[~mask]>0).sum(0).min()<5:
                continue
            cost=np.mean((n/z.sum(0)-.2)**2)+(n.sum()/z.sum()-.2)**2
            if cost<best:
                best=cost
                val=mask
        require(np.isfinite(best),"No inner allocation")
        groups=np.full(len(m),2)
        groups[sel!=f]=val.astype(int)
        yield groups


def validate(parts):
    seen=set()
    hashes=set()
    stats=[]
    for part,limit,minimum in zip(parts,[10,3,3],[25,36,25],strict=True):
        days={r["day"] for r in part}
        ids={r["sha256"] for r in part}
        require(not (seen & days or hashes & ids) and len(ids)==len(part),"Overlap")
        seen.update(days)
        hashes.update(ids)
        supports=[sum(r["label"]==i for r in part) for i in range(10)]
        counts=[len({r["day"] for r in part if r["label"]==i}) for i in range(10)]
        require(min(counts)>=limit and min(supports)>=minimum,"Coverage")
        stats.append(dict(n=len(part),days=len(days),support=supports,class_days=counts))
    require(len(hashes)==9071 and len(seen)==79,"Incomplete split")
    return stats


class Folder:
    def __init__(self,rows,classes):
        self.classes=classes
        self.targets=[r["label"] for r in rows]
        self.samples=[(checked(r,classes),r["label"]) for r in rows]

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def loader(path):
        with Image.open(path) as im:
            return im.convert("RGB")


def freeze():
    cfg,rows=pool()
    days=sorted(set(r["day"] for r in rows))
    m=np.zeros((len(days),10),int)
    for r in rows:
        m[days.index(r["day"]),r["label"]]+=1
    require(len(days)==79,"Day count")
    scan_data=read(BASE/"scan.json")
    reviewed=[[4676,4594,4],[5429,787,4],[5654,4961,4],[6146,5936,4],[6174,5319,4],[6196,5791,4],[6509,2662,4],[6941,5425,4],[8408,603,4],[8419,7177,4]]
    require(scan_data["cross_day"]==reviewed,"Unreviewed cross-day pairs")
    FOLDS.mkdir()
    outer=[]
    for i,g in enumerate(partition(m),1):
        path=FOLDS/f"F{i}"
        path.mkdir()
        assignment=dict(zip(days,g))
        parts=[[r for r in rows if assignment[r["day"]]==j] for j in range(3)]
        stats=validate(parts)
        outer.extend(r["sha256"] for r in parts[2])
        mu,sd=t.normalize_stats(t.pixels(Folder(parts[0],cfg["classes"]),32))
        t.save_json(path/"train_v2.json",dict(classes=cfg["classes"],train=parts[0]))
        t.save_json(path/"val_samples.json",parts[1])
        t.save_json(path/"outer.json",parts[2])
        t.save_json(path/"stats.json",dict(mean=mu.tolist(),std=sd.tolist(),partitions=stats))
        print(i,[a["n"] for a in stats])
    require(Counter(outer)==Counter(r["sha256"] for r in rows),"Outer coverage")
    t.save_json(FOLDS/"identity.json",dict(sources={p:t.sha(t.ROOT/p) for p in
                ["v2_groups.py","train_v4.py","train.py","train_e0_e1.py"]},
                scan=t.sha(BASE/"scan.json"),files={str(p.relative_to(FOLDS)):t.sha(p)
                for p in sorted(FOLDS.glob("F*/*.json"))}))
    print(t.sha(FOLDS/"identity.json"))


if __name__=="__main__":
    import sys
    {"scan":scan,"freeze":freeze}[sys.argv[1]]()
