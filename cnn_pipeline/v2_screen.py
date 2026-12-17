"""Screen external members in quarantine, never import into the training pool."""
import hashlib
import re
import sys
from collections import Counter
from PIL import Image,ImageOps,ImageDraw
import numpy as np
from v2_groups import BASE,read,phash,require,pool,t
from v2_acquire import EX,URL


def group(r):
    name=r["member"].split("/")[-1]
    if r["source"]=="NI2":
        m=re.match(r"(\d\d_\d\d)-([^-]+)-",name)
        return "NI2:"+m[1] if m else None
    if r["source"]=="Orchard":
        m=re.match(r"pi\d+_(\d{4}_\d\d_\d\d)",name)
        return "Orchard:"+m[1] if m else None
    if r["source"]=="GBIF":
        return "GBIF:"+r["date"][:10]
    return None


def image_path(r):
    return EX/("gbif" if r["source"]=="GBIF" else "insectdct")/(r["sha256"]+".jpg")


def screen():
    rows=[]
    for p in sorted((EX/"insectdct").glob("*.json")):
        for r in read(p):
            r.update(archive=URL,license="CC-BY-4.0 (archive)",doi="10.5281/zenodo.21154490")
            rows.append(r)
    rows.extend(read(p) for p in sorted((EX/"gbif").glob("*.json")))
    dev=read(BASE/"scan.json")["phash"]
    train_hashes={r["sha256"] for r in pool()[1]}
    seen=set()
    for r in rows:
        p=image_path(r)
        require(t.sha(p)==r["sha256"],"File hash")
        with Image.open(p) as src:
            im=ImageOps.exif_transpose(src).convert("RGB")
            g=np.array(im.convert("L").resize((64,64)),dtype=float)
            r.update(width=im.width,height=im.height,phash=phash(im),group=group(r),
                     contrast=float(g.std()),edge=float(np.abs(np.diff(g)).mean()),
                     exact_dev=r["sha256"] in train_hashes,duplicate=r["sha256"] in seen)
            seen.add(r["sha256"])
    h=np.array(dev+[r["phash"] for r in rows],dtype=np.uint64)
    for i,r in enumerate(rows):
        d=np.bitwise_count(h^h[len(dev)+i])
        d[len(dev)+i]=65
        r.update(near_dev=int(d[:len(dev)].min()),near_external=int(d[len(dev):].min()))
        r["eligible_for_review"]=bool(r["candidate"] and r["group"] and not r["duplicate"]
            and not r["exact_dev"] and min(r["near_dev"],r["near_external"])>6 and
            min(r["width"],r["height"])>=48 and r["contrast"]>=15 and r["edge"]>=3)
    t.save_json(EX/"screened.json",rows)
    print("members, unique, exact dev, near dev, near external",
          len(rows),len(seen),sum(r["exact_dev"] for r in rows),
          sum(r["near_dev"]<=6 for r in rows),sum(r["near_external"]<=6 for r in rows))
    samples=[]
    for c in ("bug","beetle","fly_sarco","hfly_sphaero"):
        group_seen=set()
        candidates=[i for i,r in enumerate(rows) if r["candidate"]==c and r["eligible_for_review"]]
        for i in sorted(candidates,key=lambda i:-rows[i]["edge"]):
            r=rows[i]
            if r["group"] not in group_seen and len(group_seen)<14:
                samples.append(i)
                group_seen.add(r["group"])
        print(c,len(candidates),len({rows[i]["group"] for i in candidates}),len(group_seen))
    sheet=Image.new("RGB",(7*138,((len(samples)+6)//7)*153))
    draw=ImageDraw.Draw(sheet)
    for a,i in enumerate(samples):
        x,y=a%7*138,a//7*153
        r=rows[i]
        with Image.open(image_path(r)) as src:
            sheet.paste(ImageOps.contain(ImageOps.exif_transpose(src).convert("RGB"),(136,131)),(x,y))
        draw.text((x,y+131),str(i)+" "+r["candidate"],fill="white")
    sheet.save(EX/"review.jpg",quality=94)
    t.save_json(EX/"review_ids.json",samples)


if __name__=="__main__":
    screen()
