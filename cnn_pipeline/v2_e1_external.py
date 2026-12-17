"""Read E0 provenance without changing source files or the Orchard reservation."""
from v2_screen import EX,read,image_path,t,require,Image,ImageDraw,ImageOps,np
from collections import defaultdict,Counter
import re

OUT=t.ROOT/"outputs/v4a_v2_e1/external"
CAM=re.compile(r"^(\d\d_\d\d)-((?:NAIM|BOR)\d+)(?:_\d+)?-")
CLASSES=["beetle","fly_sarco","hfly_sphaero"]


def contact(rows,ids,side,cols,name):
    page=Image.new("RGB",(cols*side,((len(ids)+cols-1)//cols)*(side+13)))
    draw=ImageDraw.Draw(page)
    for i,idx in enumerate(ids):
        x,y=i%cols*side,i//cols*(side+13)
        with Image.open(image_path(rows[idx])) as im:
            page.paste(ImageOps.contain(im.convert("RGB"),(side-1,side-1)),(x,y))
        draw.text((x,y+side),str(idx))
    page.save(OUT/name)


def inspect(rows):
    OUT.mkdir()
    exact=defaultdict(list)
    for i,r in enumerate(rows):
        p=image_path(r)
        require(t.sha(p)==r["sha256"],"Image hash")
        exact[r["sha256"]].append(i)
    aliases={}
    for ids in exact.values():
        canonical=min(ids,key=lambda i:"Kopie" in rows[i]["member"])
        aliases.update({i:canonical for i in ids if i!=canonical})
    h=np.array([r["phash"] for r in rows],dtype=np.uint64)
    links=[]
    for i in range(len(rows)):
        dist=np.bitwise_count(h[:i]^h[i])
        for j in np.flatnonzero(dist<=6):
            links.append((i,int(j),int(dist[j])))
    flagged=sorted({k for i,j,d in links for k in (i,j)})
    require(flagged==[i for i,r in enumerate(rows) if r["near_external"]<=6],"Warning set")
    t.save_json(OUT/"duplicates.json",dict(aliases=aliases,edges=links,quarantine=flagged))
    contact(rows,flagged,53,16,"warnings.png")
    shortlist=[]
    for c in CLASSES:
        cameras=defaultdict(list)
        for i,r in enumerate(rows):
            m=CAM.match(r["member"].split("/")[-1])
            if r["source"]=="NI2" and r["candidate"]==c and m and r["eligible_for_review"]:
                cameras[m.groups()].append(i)
        choices=[]
        for day in sorted({d for d,_ in cameras}):
            by_camera=[max(group,key=lambda i:rows[i]["edge"]) for (d,cam),group in cameras.items() if d==day]
            choices.extend(sorted(by_camera,key=lambda i:-rows[i]["edge"])[:6])
        print(c,len(cameras),len(choices),len({d for d,_ in cameras}))
        shortlist.extend(choices)
    print(len(links),len(flagged),len(shortlist))
    t.save_json(OUT/"shortlist.json",shortlist)
    contact(rows,shortlist,100,6,"candidates.png")





def close_review():
    rows=read(EX/"provenance.json")
    for path,h in read(EX/"identity.json").items():
        require(t.sha(EX/path)==h,path)
    require(read(EX/"21154490.json")["metadata"]["license"]["id"]=="cc-by-4.0","License")
    # Retain one visually supported, single-subject representative per class and date code.
    keep=[2085,2429,2440,2441,2596,2732,2791,2862,2950]
    accepted=read(EX/"verified.json")
    for i in keep:
        a=rows[i]
        require(i in read(OUT/"shortlist.json") and a["source"]=="NI2" and
                i not in read(OUT/"duplicates.json")["quarantine"] and a["eligible_for_review"],"Review")
        day,cam=CAM.match(a["member"].split("/")[-1]).groups()
        accepted.append(dict(a,camera=cam,source_day_code=day,review_index=i,
                     status="verified_external_pilot",track_id=None,individual_verified=False,
                     credit="Kim Bjerge et al., InsectDCT v1, 10.5281/zenodo.21154490, unmodified crop",
                     license_url="https://creativecommons.org/licenses/by/4.0/",
                     review="Archive label and visible morphology consistent at target class level"))
    require(not {a["sha256"] for a in accepted}.intersection(read(EX/"holdout_candidates.json")["members"]),
            "Reserved overlap")
    for a in accepted:
        require(t.sha(image_path(a))==a["sha256"] and not a["training"],"Identity")
    t.save_json(OUT/"pilot.json",accepted)
    t.save_json(OUT/"identity.json",dict(parent=t.sha(EX/"identity.json"),
                holdout=t.sha(EX/"holdout_candidates.json"),pilot=t.sha(OUT/"pilot.json"),
                source=t.sha(t.ROOT/"v2_e1_external.py")))


if __name__=="__main__":
    inspect(read(EX/"provenance.json"))
    close_review()
