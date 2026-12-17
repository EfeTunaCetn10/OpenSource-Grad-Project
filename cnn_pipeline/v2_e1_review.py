"""Inspect only train/val crops. No predictions used to choose examples."""
from v2_groups import t, pool, checked, Counter, Image, np
from PIL import ImageDraw
from datetime import datetime

OUT=t.ROOT/"outputs/v4a_v2_e1/inspection"


def sheet(name, rows, classes, cols):
    ims=[Image.open(checked(r,classes)).convert("RGB") for r in rows]
    idx=[dict(path=r["path"],size=list(im.size)) for r,im in zip(rows,ims)]
    t.save_json(OUT/(name+".json"),idx)
    for mode in ("native","32"):
        w=max(96,max(im.width for im in ims)) if mode=="native" else 96
        h=max(im.height for im in ims) if mode=="native" else 32
        page=Image.new("RGB",(cols*(w+2),((len(rows)+cols-1)//cols)*(h+19)),(29,29,29))
        draw=ImageDraw.Draw(page)
        for i,(im,r) in enumerate(zip(ims,rows)):
            if mode=="32":
                im=im.resize((32,32),Image.Resampling.BILINEAR)
            x,y=(i%cols)*(w+2),(i//cols)*(h+19)
            page.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
            draw.text((x,y+h),f"{i:03} {r['day'][4:]} {r['label']}",fill="white")
        page.save(OUT/f"{name}_{mode}.png")


def stats(rows,classes):
    vals=[]
    for r in rows:
        im=Image.open(checked(r,classes)).convert("RGB")
        g=np.array(im.convert("L"),float)
        border=np.concatenate([np.array(im)[[0,-1]].reshape(-1,3),np.array(im)[:,[0,-1]].reshape(-1,3)])
        lap=g[1:-1,1:-1]*4-g[2:,1:-1]-g[:-2,1:-1]-g[1:-1,2:]-g[1:-1,:-2]
        vals.append([im.width,g.mean(),g.std(),lap.var(),*border.mean(0)])
    return dict(n=len(rows),median_width_luma_contrast_laplacian_borderRGB=np.median(vals,0).round(2).tolist())


if __name__=="__main__":
    cfg,rows=pool()
    c=cfg["classes"]
    OUT.mkdir(parents=True)
    fly=sorted([r for r in rows if r["label"]==4 and r["day"]=="20230719"],key=lambda r:r["path"])
    sample=[]
    result={}
    for label in [4,5]:
        other=[r for r in rows if r["day"]!="20230719" and r["label"]==label]
        result[c[label]]=stats(other,c)
        for day,_ in Counter(r["day"] for r in other).most_common(6):
            group=[r for r in other if r["day"]==day]
            sample.extend(group[j] for j in np.linspace(0,len(group)-1,4,dtype=int))
    result["focus"]=stats(fly,c)
    secs=[datetime.strptime(r["path"].split("/")[-1].split("_")[1],"%H-%M-%S.%f") for r in fly]
    result["intervals_le_5s"]=sum((b-a).total_seconds()<=5 for a,b in zip(secs,secs[1:]))
    for j in range(0,len(fly),81):
        sheet(f"fly{j}",fly[j:j+81],c,9)
    sheet("other_days",sample,c,8)
    mixed=[r for r in rows if r["day"]=="20230719" and r["label"]!=4]
    sheet("other_labels",mixed[::5],c,8)
    t.save_json(OUT/"summary.json",result)
    print(result)
