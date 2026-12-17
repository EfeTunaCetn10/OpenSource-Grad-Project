"""Final single V4-B absmax PTQ, CPU. No program or fixture export."""
import sys
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets.folder import pil_loader
from data import build_insect_eval_transform
from train_v4 import ROOT, OUT, sha, save_json
from final_v2 import BASE, read
from final_prune import dense, geometry, fold, PLAN
from experimental_v3_ptq import observe, prepare
from ptq_v4a import (CAL, CAL_SHA, NAMES, STAGE, POLICY, require, checked_json,
                     topology, compare_fold, integer_eval, scores, row_check)

DEST=BASE/'ptq'
WIDTHS=PLAN[-1][0]


def dataset(cfg, split):
    require(split in ("train","val"), "Development data only")
    if split == "train":
        inventory = checked_json(BASE/"train.json", cfg["manifest"])
        train = {r["path"]:r for r in inventory["train"]}
        rows = []
        for item in checked_json(CAL, CAL_SHA)["samples"]:
            r = train[item["path"].removeprefix("cnn_pipeline/data/insects/")]
            require((r["label"],r["day"],r["sha256"]) ==
                    (item["label"],item["capture_day"],item["sha256"]), "Calibration membership")
            rows.append(r)
        require(Counter(r["label"] for r in rows) == Counter({i:100 for i in range(10)}),
                "Calibration class counts")
    else:
        rows = checked_json(OUT/"val_samples.json",cfg["validation"])
    require(len(rows) == len({r["sha256"] for r in rows}) ==
            (1000 if split=="train" else 1774), "Unexpected sample count")
    transform = build_insect_eval_transform(cfg["mean"],cfg["std"],48)
    images = []
    root = ROOT/"data/insects"
    for r in rows:
        p = root/r["path"]
        require(p.parent == root/split/cfg["classes"][r["label"]] and
                p.resolve() == p and sha(p) == r["sha256"], "Invalid sample")
        images.append(transform(pil_loader(p)))
    return TensorDataset(torch.stack(images), torch.tensor([r["label"] for r in rows])), rows


def packing(layers):
    sys.path.insert(0,str(STAGE/"cnn_pipeline"))
    try:
        from fpga_model import netprog
    finally:
        sys.path.pop(0)
    require(Path(netprog.__file__).resolve()==STAGE/"fpga/model/netprog.py","Wrong packer")
    spec = []
    for name,p in zip(NAMES,layers,strict=True):
        w = p["weights"]
        require(w.dtype==torch.int8 and list(w.shape)==p["shape"], "Weight type/shape")
        if name=="FC1":
            w = w.reshape(64,40,3,3).permute(0,2,3,1)
        conv = w.ndim==4 and name!="FC1"
        spec.append(dict(name=name,kind="conv" if conv else "fc",c_in=p["shape"][1],
                         c_out=len(w),kh=3 if conv else 1,kw=3 if conv else 1,
                         pad=int(conv),pool=p["pool_after"],weights=w.flatten(1).tolist(),
                         bias_q=p["bias_q"],m0=p["M0"],n=p["n"],relu=[int(p["relu"])]*len(w)))
    packed = netprog.pack_model(dict(name="v4b",input=dict(h=48,w=48,c=3),layers=spec))
    result = []
    for p,l in zip(layers,packed["layers"],strict=True):
        width = l["out_w"]
        row = row_check(width,l["c_phys"])
        weights = p["weights"].flatten(1).tolist()
        k = l["k_len"]
        for tile in range(l["tiles"]):
            netprog.config_words(l,tile)
            for lane in range(8):
                oc = tile*8+lane
                start = l["w_base"]+tile*k
                for i in range(k):
                    src = (i%40)*9+i//40 if l["name"]=="FC1" else i
                    ref = weights[oc][src] if oc<len(weights) else 0
                    require(packed["banks"][lane][start+i]==ref%256,"Bank mismatch")
                if oc>=len(weights):
                    require([l[key][oc] for key in ("bias_q","m0","n","relu")]==[0,65536,1,0],
                            "Invalid padded lane")
        require(l["tiles"]<=16 and p["accumulator_safety"]["safe"],"Hardware limits")
        result.append(dict(name=l["name"],row=row,physical=l["c_phys"],K=k,
                           words=l["tiles"]*l["stored_h"]*l["stored_w"],
                           base=l["w_base"],tiles=l["tiles"],last=l["last_rows"]))
    require(packed["weight_end"]==6203 and result[-1]["last"]==2,"Packing mismatch")
    return result


@torch.inference_mode()
def run():
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    stage=BASE/'prune/stage3'
    require(read(BASE/'prune/complete.json')['epochs']==60,'Incomplete pruning')
    best=read(stage/'best.json')
    SOURCE=stage/best['checkpoint']
    DIGEST=best['sha256']
    require(sha(SOURCE)==DIGEST,"Checkpoint hash")
    ck = torch.load(SOURCE,map_location="cpu",weights_only=True)
    cfg = ck["config"]
    require((ck["stage"],ck["epoch"],tuple(ck["widths"]),cfg["size"]) ==
            (3,best["epoch"],WIDTHS,48),"Checkpoint identity")
    original = dense(WIDTHS).eval()
    original.load_state_dict(ck["model_state"],strict=True)
    geom = geometry(original)
    require((geom["folded"],geom["mac"],geom["bank"])==(49450,7903360,6203),"Geometry")
    fused = fold(original)
    rows = topology(fused)
    val, paths = dataset(cfg,"val")
    x,y = val.tensors
    fp, folded, equivalence = compare_fold(original,fused,x)
    cuda = ck["val_logits"]
    changed = (fp.argmax(1)!=cuda.argmax(1)).nonzero().flatten().tolist()
    require(torch.equal(fp.argmax(1),folded.argmax(1)), "Fold decisions")
    require(abs(scores(y,cuda)['macro_f1']-best['macro_f1'])<1e-10, "Validation identity")
    torch.testing.assert_close(fp,cuda,rtol=.005,atol=.02)
    report = {k:scores(y,z) for k,z in (("cuda",cuda),("cpu",fp),("folded",folded))}
    print("FP32 verified",changed,report["cpu"]["macro_f1"],flush=True)
    cal, selection = dataset(cfg,"train")
    require(not ({r["day"] for r in paths} & {r["day"] for r in selection}),"Day overlap")
    statistics = observe(fused,DataLoader(cal,batch_size=32),rows)
    prepared = prepare(fused,statistics,rows)
    hw = packing(prepared["layers"])
    require(max(l['words'] for l in hw)==2304 and max(l['row'] for l in hw)==384
            and max(l['physical'] for l in hw)==360 and max(l['K'] for l in hw)==360,'Geometry')
    quant,errors,clipping = integer_eval(fused,prepared,x)
    report["int8"] = scores(y,quant)
    a,b = fp.argmax(1),quant.argmax(1)
    ties = (quant==quant.amax(1,keepdim=True)).sum(1)>1
    report.update(folding=equivalence,hardware=hw,errors=errors,input_clipped=clipping,
                  cuda_changes=changed,agreement=int((a==b).sum()),
                  lost=int(((a==y)&(b!=y)).sum()),gained=int(((a!=y)&(b==y)).sum()),
                  ties=int(ties.sum()),tie_changes=int((ties&(a!=b)).sum()),
                  tie_lost=int((ties&(a==y)&(b!=y)).sum()),
                  tie_gained=int((ties&(a!=y)&(b==y)).sum()))
    DEST.mkdir()
    weights = {p["name"]+".weight":p.pop("weights") for p in prepared["layers"]}
    torch.save(weights,DEST/"weights_int8.pt")
    torch.save(dict(labels=y,cpu=fp,folded=folded,int8=quant.to(torch.int8)),DEST/"validation_logits.pt")
    save_json(DEST/"qparams.json",dict(prepared,policy=POLICY,geometry=geom,
              mean=cfg["mean"],std=cfg["std"],classes=cfg["classes"]))
    save_json(DEST/"statistics.json",statistics)
    save_json(DEST/"calibration.json",selection)
    save_json(DEST/"validation.json",report)
    save_json(DEST/"identity.json",dict(checkpoint=DIGEST,selection=CAL_SHA,
              validation=cfg["validation"],train=cfg["manifest"],torch=str(torch.__version__),
              sources={k:sha(ROOT/k) for k in ("final_ptq.py","final_prune.py","final_v2.py","ptq_v4a.py","prune_v4a.py","train_v4.py",
                       "experimental_v3_ptq.py","experimental_v3_48_deep_ptq.py","quantization.py")},
              hashes={p.name:sha(p) for p in DEST.iterdir()}))


if __name__=="__main__":
    run()
