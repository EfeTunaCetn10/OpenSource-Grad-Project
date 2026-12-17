"""Seal the single approved candidate. No test image or historical prediction IO."""
import hashlib
import json
from pathlib import Path
import sys

import PIL
import torch
import torchvision

import train_v4 as train
import prune_v4a as prune
import ptq_v4a as ptq
from ptq_v4a import ROOT, require, save_json, sha

LOCK = ROOT/"v4a_seed123_v1.json"
DATA = ROOT/"data/insects"
Q = ptq.DEST
REPRO = ROOT/"outputs/v4a_repro_v1"
ARCHIVE = ROOT/"repro_v1/code"
TARGETS = dict(accuracy=.80, macro_recall=.72, minimum_recall=.40)
IDENTITY = "359169ce5a224027c0b0efed62ef5d9581f47a269e3f1065975512153622da22"


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def check(path, expected):
    require(path.resolve() == path and digest(path) == expected, str(path))


def versions():
    return dict(torch=str(torch.__version__), torchvision=torchvision.__version__,
                pillow=PIL.__version__, python=sys.version.split()[0])


def verify_seed(seed, files):
    primary = seed == 123
    base = REPRO/f"seed{seed}"
    a = train.OUT/"V4-A" if primary else base/"V4-A"
    p = prune.DEST if primary else base/"prune"
    q = Q if primary else base/"ptq_v1"
    identity = read(q/"identity.json")
    if primary:
        check(q/"identity.json", IDENTITY)
    else:
        receipt = read(base/"complete.json")
        require(receipt["seed"] == seed and receipt["epochs"] == 120, "Reproduction budget")
        check(q/"identity.json", receipt["identity"])
        check(ARCHIVE/"confirm.py", receipt["runner"])
        files.add(base/"complete.json")
    cfg = read(a/"config.json")
    require(cfg["seed"] == seed and cfg["epochs"] == 60 and cfg["size"] == 32, "Config")
    for name,h in {**cfg["sources"], **identity["sources"]}.items():
        path = ARCHIVE/name if not primary and (ARCHIVE/name).exists() else ROOT/name
        check(path,h)
        files.add(path)
    for name,h in identity["hashes"].items():
        check(q/name,h)
        files.add(q/name)
    for key,field,path in [("train","manifest",train.OUT/"train_v2.json"),
                           ("validation","validation",train.OUT/"val_samples.json")]:
        require(identity[key] == cfg[field], key)
        check(path,cfg[field])
        files.add(path)
    require(identity["selection"] == ptq.CAL_SHA and
            sha(q/"calibration.json") == sha(Q/"calibration.json"), "Calibration")
    best = read(a/"best.json")
    history = read(a/"history.json")
    require(len(history)==60, "History")
    for name,r in best.items():
        require(max(history,key=lambda x:x[name])["epoch"] == r["epoch"], name)
        check(a/r["path"],r["sha256"])
    chosen = best["macro_f1"]
    parent = chosen["sha256"]
    baseline = read(p/"baseline.json")
    require(baseline["source"] == parent and baseline["config"] == cfg and
            baseline["script_sha256"] == identity["sources"]["prune_v4a.py"], "Parent")
    files.update([a/"config.json",a/"best.json",a/"history.json",a/chosen["path"],
                  p/"baseline.json",q/"identity.json"])
    for i,(widths,n) in enumerate(prune.PLAN,1):
        sub = p/f"stage{i}"
        meta = read(sub/"stage.json")
        require((meta["parent"],meta["widths"],meta["epochs"]) ==
                (parent,list(widths),n), "Prune lineage")
        records = []
        for epoch in range(n+1):
            r = read(sub/f"epoch_{epoch:02}.json")
            check(sub/r["checkpoint"],r["sha256"])
            records.append(r)
        win = max(records[1:], key=lambda r:(prune.accepted(r),r["macro_f1"]))
        require(win == read(sub/"best.json"), "Stage selection")
        files.update([sub/"stage.json",sub/"best.json",sub/win["checkpoint"]])
        parent = win["sha256"]
    require(parent == identity["checkpoint"], "PTQ lineage")
    if primary:
        require(chosen["epoch"]==45 and chosen["sha256"]==prune.SOURCE_SHA and
                win["epoch"]==23 and parent==ptq.DIGEST, "Primary identity")
    v = read(q/"validation.json")["int8"]
    return dict(seed=seed,checkpoint=parent,ptq=sha(q/"identity.json"),
                minimum_recall=v["minimum_recall"],passed=v["minimum_recall"]>=.55 and
                v["accuracy"]>=.82 and v["macro_recall"]>=.75 and v["macro_f1"]>=.76)


def models():
    ck = load(ptq.SOURCE)
    net = prune.dense(ptq.WIDTHS).eval()
    net.load_state_dict(ck["model_state"],strict=True)
    params = read(Q/"qparams.json")
    weights = load(Q/"weights_int8.pt")
    cfg = ck["config"]
    require((ck["stage"],ck["epoch"],cfg["seed"])==(3,23,123) and all(
        cfg[k]==params[k] for k in ("mean","std","classes")), "Model metadata")
    require(prune.geometry(net)==params["geometry"], "Shape")
    for row,layer in zip(ptq.topology(prune.fold(net)),params["layers"],strict=True):
        require(all(layer[k]==v for k,v in row.items()), "Topology")
        layer["weights"] = weights.pop(layer["name"]+".weight")
    require(not weights and ptq.packing(params["layers"]) ==
            read(Q/"validation.json")["hardware"], "Weight layout")
    return cfg,net,params


@torch.inference_mode()
def infer(net,params,x):
    fp = torch.cat([net(b) for b in x.split(128)])
    integer = torch.cat([ptq.oracle.integer_forward(b,params)[0] for b in x.split(32)])
    require(fp.shape==integer.shape==(len(x),10) and torch.isfinite(fp).all().item()
            and integer.dtype==torch.int64 and integer.min()>=-128 and integer.max()<=127,
            "Logit domain")
    return fp,integer.to(torch.int8)


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def freeze():
    require(not LOCK.exists(), "Already sealed")
    setup()
    files = {ptq.CAL, DATA/"split_manifest.json",ROOT/"docs/insect_detect_split_summary.json",
             ROOT/"evaluate_v4a_locked.py",ROOT/"freeze_v4a.py",ROOT/"docs/contract_sync/README.md"}
    for n in ("003","014","016"):
        files.add(next((ROOT.parent/"Kontratlar").glob(f"ADR-{n} *")))
    for path in (REPRO/"code").glob("*.py"):
        check(ARCHIVE/path.name,sha(path))
        files.add(ARCHIVE/path.name)
    results = [verify_seed(s,files) for s in (123,42,456)]
    require([r["passed"] for r in results]==[True,False,False], "Reproducibility")
    check(ptq.CAL,ptq.CAL_SHA)
    check(DATA/"split_manifest.json",train.SPLIT_SHA)
    cfg,net,params = models()
    require(json.loads(json.dumps(cfg)) == read(train.OUT/"V4-A/config.json"), "Training record")
    cal = read(ptq.CAL)
    require(cal["class_names"]==cfg["classes"] and cal["selection"]["seed"]==42, "Selection")
    for a,b in zip(cal["samples"],read(Q/"calibration.json"),strict=True):
        require(a["sha256"]==b["sha256"] and a["label"]==b["label"] and
                a["capture_day"]==b["day"] and a["path"]=="cnn_pipeline/data/insects/"+b["path"],
                "Calibration sample")
    val,_ = ptq.dataset(cfg,"val")
    saved = load(Q/"validation_logits.pt")
    fp,integer = infer(net,params,val.tensors[0])
    require(torch.equal(val.tensors[1],saved["labels"]) and torch.equal(fp,saved["cpu"])
            and torch.equal(integer,saved["int8"]), "Validation replay")
    print("Exact validation replay PASS",flush=True)
    for mod in list(sys.modules.values()):
        name = getattr(mod,"__file__",None)
        if name and Path(name).is_absolute() and Path(name).resolve().parent==ROOT:
            files.add(Path(name).resolve())
    stage = ptq.STAGE
    links = ["cnn_pipeline/fpga_model/__init__.py","fpga/model/netprog.py","fpga/model/v3_ref.py",
             "fpga/model/requant_ref.py","fpga/sw/common/accel_regs.py"]
    save_json(LOCK,dict(candidate="V4-A.seed123.S3.e23.PTQ.v1",schema=1,
        checkpoints=[str(p.relative_to(ROOT)) for p in (prune.SOURCE,ptq.SOURCE)],
        ptq=str(Q.relative_to(ROOT)),config=cfg,versions=versions(),reproduction=results,
        architecture=dict(original=train.WIDTHS,pools_after=[2,4,5,6],kernel=3,stride=1,
            padding=1,batchnorm="folded for PTQ",relu="except FC2",fc=[160,64,10],
            dropout_train=.25,flatten="CHW",geometry=params["geometry"]),
        pruning=dict(stages=prune.PLAN,score="2 rank(abs gamma) + rank(filter L2) + rank(outgoing L2)",
                     selection="FP32 gates, macro F1, earliest",lr=.0003,eta_min=.00001),
        preprocessing="PIL RGB, bilinear 32x32 antialias, ToTensor /255, config mean/std, no augmentation",
        calibration=cal["selection"],policy=params["policy"],
        arithmetic="INT32 wrap MAC and bias; signed64 M0 product + half ulp >> n; ReLU 0..127, FC2 -128..127, first argmax",
        validation_replay="1774 exact FP32 CPU and INT8 logits",test_targets=TARGETS,
        stage2_readonly={k:sha(stage/k) for k in links},
        sha256={str(p.relative_to(ROOT.parent)):digest(p) for p in sorted(files)}))
    print(sha(LOCK))


if __name__=="__main__":
    freeze()
