"""One CPU absmax PTQ policy for the pinned stage-3 V4-A. No RTL export."""
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets.folder import pil_loader

from data import build_insect_eval_transform
from train_v4 import ROOT, OUT, sha, save_json, metrics
from prune_v4a import dense, fold, geometry
from experimental_v3_ptq import observe, prepare
import experimental_v3_48_deep_ptq as oracle
from quantization import POLICY

SOURCE = ROOT/"outputs/prune_v4a_20261217/stage3/epoch_23.pt"
DIGEST = "15ba5ffa6cd2c12e857e00239190ae7d7f1a10a3b54968e91a0bf80f4a99fc37"
CAL = ROOT/"outputs/calibration/seed42_100perclass_20260924/selection_manifest.json"
CAL_SHA = "a741a55b8bb754c73e8a8b43e11851011a1dda2f3841bb07b3460477e68aef3e"
DEST = ROOT/"outputs/v4a_ptq_v1"
WIDTHS = (16,24,32,32,40,40)
NAMES = ("C1","C2","C3","C4","C5","C6","FC1","FC2")
STAGE = ROOT.parents[1]/"OpenSource-Grad-Project-stage2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_json(path, digest):
    require(sha(path) == digest, str(path))
    return json.loads(path.read_text())


def dataset(cfg, split):
    require(split in ("train","val"), "Development data only")
    if split == "train":
        inventory = checked_json(OUT/"train_v2.json", cfg["manifest"])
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
    transform = build_insect_eval_transform(cfg["mean"],cfg["std"],32)
    images = []
    root = ROOT/"data/insects"
    for r in rows:
        p = root/r["path"]
        require(p.parent == root/split/cfg["classes"][r["label"]] and
                p.resolve() == p and sha(p) == r["sha256"], "Invalid sample")
        images.append(transform(pil_loader(p)))
    return TensorDataset(torch.stack(images), torch.tensor([r["label"] for r in rows])), rows


def topology(net):
    rows = []
    previous = "input"
    for i,m in enumerate(net):
        if not isinstance(m,(nn.Conv2d,nn.Linear)):
            continue
        conv = isinstance(m, nn.Conv2d)
        relu = i+1<len(net) and isinstance(net[i+1],nn.ReLU)
        pool = i+2<len(net) and isinstance(net[i+2],nn.MaxPool2d)
        key = str(i+int(relu))
        rows.append(dict(name=str(i),shape=list(m.weight.shape),kind="conv" if conv else "linear",
                         input_key=previous,output_key=key,relu=relu,pool_after=pool))
        previous = key
    require([r["pool_after"] for r in rows]==[False,True,False,True,True,True,False,False]
            and [r["relu"] for r in rows]==[True]*7+[False], "Topology mismatch")
    return rows


def trace(net, x):
    tensors = []
    for m in net:
        x = m(x)
        if not isinstance(m,(nn.Dropout, nn.BatchNorm2d)):
            tensors.append(x)
        elif isinstance(m, nn.BatchNorm2d):
            tensors[-1] = x
    return tensors


def update_error(totals, ref, actual):
    error = (ref-actual).abs()
    totals["max"] = max(totals["max"],error.max().item())
    totals.update(count=ref.numel(), absolute=error.double().sum().item(),
                  square=error.square().double().sum().item(), energy=ref.square().double().sum().item())


def finish(totals):
    for r in totals:
        r["mae"] = r["absolute"]/r["count"]
        r["relative_l2"] = (r["square"]/max(r["energy"],1e-30))**.5


def compare_fold(original, fused, images):
    errors = [Counter() for _ in fused]
    original_z, folded_z = [], []
    for x in images.split(128):
        a,b = trace(original,x),trace(fused,x)
        for i,(u,v) in enumerate(zip(a,b,strict=True)):
            torch.testing.assert_close(u,v,atol=5e-5,rtol=1e-4)
            update_error(errors[i],u,v)
        original_z.append(a[-1])
        folded_z.append(b[-1])
    finish(errors)
    return torch.cat(original_z),torch.cat(folded_z),errors


def integer_eval(net, prepared, images):
    errors = [Counter() for _ in NAMES]
    logits, clipped = [], 0
    requant = oracle.requant_tensor
    for x in images.split(32):
        reference = trace(net,x)
        index = 0

        def monitor(mac,bias,M0,n,*,relu):
            nonlocal index
            y,clamps = requant(mac,bias,M0,n,relu=relu)
            layer = prepared["layers"][index]
            t = errors[index]
            update_error(t, reference[int(layer["output_key"])], y.float()*layer["s_y"])
            # Separate true upper clipping from values exactly at +127.
            ix = (y==127).nonzero(as_tuple=True)
            b,m,s = [torch.tensor(v,dtype=torch.long)[ix[1]] for v in (bias,M0,n)]
            raw = ((mac[ix]+b)*m + ((1<<s)>>1)) >> s
            high = int((raw>127).sum())
            t.update(upper=high, lower=0 if relu else clamps-high,
                     relu_floor=clamps-high if relu else 0, plus127=len(b),
                     minus128=int((y==-128).sum()), zeros=int((y==0).sum()))
            index += 1
            return y,clamps

        with patch.object(oracle,"requant_tensor",monitor):
            y,diag = oracle.integer_forward(x,prepared)
        require(index==8,"Incomplete integer pass")
        clipped += diag["input_clipping_count"]
        logits.append(y)
    finish(errors)
    return torch.cat(logits),errors,clipped


def row_check(width, channels):
    require(1 <= width <= 48 and 1 <= channels <= 511 and width*channels <= 512,
            "Invalid row geometry")
    return width*channels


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
            w = w.reshape(64,40,2,2).permute(0,2,3,1)
        conv = w.ndim==4 and name!="FC1"
        spec.append(dict(name=name,kind="conv" if conv else "fc",c_in=p["shape"][1],
                         c_out=len(w),kh=3 if conv else 1,kw=3 if conv else 1,
                         pad=int(conv),pool=p["pool_after"],weights=w.flatten(1).tolist(),
                         bias_q=p["bias_q"],m0=p["M0"],n=p["n"],relu=[int(p["relu"])]*len(w)))
    packed = netprog.pack_model(dict(name="v4a",input=dict(h=32,w=32,c=3),layers=spec))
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
                    src = (i%40)*4+i//40 if l["name"]=="FC1" else i
                    ref = weights[oc][src] if oc<len(weights) else 0
                    require(packed["banks"][lane][start+i]==ref%256,"Bank mismatch")
                if oc>=len(weights):
                    require([l[key][oc] for key in ("bias_q","m0","n","relu")]==[0,65536,1,0],
                            "Invalid padded lane")
        require(l["tiles"]<=16 and p["accumulator_safety"]["safe"],"Hardware limits")
        result.append(dict(name=l["name"],row=row,physical=l["c_phys"],K=k,
                           words=l["tiles"]*l["stored_h"]*l["stored_w"],
                           base=l["w_base"],tiles=l["tiles"],last=l["last_rows"]))
    require(packed["weight_end"]==7150 and result[-1]["last"]==2,"Packing mismatch")
    return result


def scores(labels, logits):
    z = metrics(labels.numpy(),logits.numpy())
    return dict(z, minimum_recall=min(z["recall"]))


@torch.inference_mode()
def run(SOURCE, DIGEST, DEST, seed, best):
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    require(sha(SOURCE)==DIGEST,"Checkpoint hash")
    ck = torch.load(SOURCE,map_location="cpu",weights_only=True)
    cfg = ck["config"]
    require((ck["stage"],ck["epoch"],tuple(ck["widths"]),cfg["size"]) ==
            (3,best["epoch"],WIDTHS,32) and cfg["seed"]==seed,"Checkpoint identity")
    original = dense(WIDTHS).eval()
    original.load_state_dict(ck["model_state"],strict=True)
    geom = geometry(original)
    require((geom["folded"],geom["mac"],geom["bank"])==(57074,9088640,7150),"Geometry")
    fused = fold(original)
    rows = topology(fused)
    val, paths = dataset(cfg,"val")
    x,y = val.tensors
    fp, folded, equivalence = compare_fold(original,fused,x)
    cuda = ck["val_logits"]
    changed = (fp.argmax(1)!=cuda.argmax(1)).nonzero().flatten().tolist()
    require(torch.equal(fp.argmax(1),folded.argmax(1)) and
            scores(y,cuda)["confusion"]==best["confusion"],"FP32 baseline mismatch")
    report = {k:scores(y,z) for k,z in (("cuda",cuda),("cpu",fp),("folded",folded))}
    print("FP32 verified",changed,report["cpu"]["macro_f1"],flush=True)
    cal, selection = dataset(cfg,"train")
    require(not ({r["day"] for r in paths} & {r["day"] for r in selection}),"Day overlap")
    statistics = observe(fused,DataLoader(cal,batch_size=32),rows)
    prepared = prepare(fused,statistics,rows)
    hw = packing(prepared["layers"])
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
              sources={k:sha(Path(__file__).with_name(k) if k in ("train_v4.py","prune_v4a.py","ptq_v4a.py") else ROOT/k) for k in ("ptq_v4a.py","prune_v4a.py","train_v4.py",
                       "experimental_v3_ptq.py","experimental_v3_48_deep_ptq.py","quantization.py")},
              hashes={p.name:sha(p) for p in DEST.iterdir()}))
