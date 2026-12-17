"""V4-A only: physical channel removal and three bounded CUDA recovery stages."""
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torchvision.datasets.folder import pil_loader

from train_v4 import (ROOT, OUT, TARGETS, augment, metrics, model, pixels,
                      run_epoch, save_json, set_seed, sha)

SOURCE = OUT / "V4-A/epoch_45.pt"
SOURCE_SHA = "85c6854b69ac64460a6b197830e82fc7f982e0b3f6fee7981d6f15259135144d"
DEST = ROOT / "outputs/prune_v4a_20261217"
PLAN = (((24, 32, 48, 48, 72, 72), 15),
        ((24, 24, 40, 40, 56, 56), 18),
        ((16, 24, 32, 32, 40, 40), 27))


def dense(widths):
    net = model(32)
    c = 3
    for i, width in zip([i for i, m in enumerate(net) if isinstance(m, nn.Conv2d)],
                        widths, strict=True):
        net[i] = nn.Conv2d(c, width, 3, padding=1, bias=False)
        net[i+1] = nn.BatchNorm2d(width)
        c = width
    net[-4] = nn.Linear(4*c, 64)
    return net


def rank(x):
    return x.argsort(stable=True).argsort(stable=True).float()


@torch.no_grad()
def prune(parent, widths):
    """Score within each layer, then slice both ends of every channel dependency."""
    child = dense(widths)
    indices = [i for i, layer in enumerate(parent) if isinstance(layer, nn.Conv2d)]
    previous = torch.arange(3)
    kept = []
    for j, i in enumerate(indices):
        conv, bn = parent[i], parent[i+1]
        n = conv.out_channels
        if not 0 < widths[j] <= n:
            raise ValueError("Invalid pruning width")
        if j + 1 < len(indices):
            outgoing = parent[indices[j+1]].weight.transpose(0, 1).flatten(1)
        else:
            outgoing = parent[-4].weight.view(64, n, 4).transpose(0, 1).flatten(1)
        score = (2 * rank(bn.weight.abs()) + rank(conv.weight.flatten(1).norm(dim=1))
                 + rank(outgoing.norm(dim=1)))
        ids = score.argsort(descending=True, stable=True)[:widths[j]].sort().values
        child[i].weight.copy_(conv.weight[ids][:, previous])
        child[i+1].load_state_dict({k: v[ids] if v.ndim else v
                                    for k, v in bn.state_dict().items()}, strict=True)
        kept.append(ids.tolist())
        previous = ids
    # Flatten in PyTorch CHW order: each retained channel owns four adjacent columns.
    columns = (previous[:, None]*4 + torch.arange(4)).flatten()
    child[-4].weight.copy_(parent[-4].weight[:, columns])
    child[-4].bias.copy_(parent[-4].bias)
    child[-1].load_state_dict(parent[-1].state_dict(), strict=True)
    return child, kept


def fold(net):
    layers = []
    for m in copy.deepcopy(net).eval():
        if isinstance(m, nn.BatchNorm2d):
            layers[-1] = nn.utils.fusion.fuse_conv_bn_eval(layers[-1], m)
        elif not isinstance(m, nn.Dropout):
            layers.append(m)
    return nn.Sequential(*layers).eval()


def geometry(net):
    folded = fold(net).cpu()
    x = torch.zeros(1, 3, 32, 32)
    mac = bank = 0
    shapes = []
    with torch.no_grad():
        for m in folded:
            x = m(x)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w = m.weight
                shapes.append(list(w.shape))
                k = w[0].numel()
                mac += k*x.numel()
                bank += ((len(w)+7)//8)*k
    return dict(shapes=shapes, mac=mac, bank=bank,
                trainable=sum(p.numel() for p in net.parameters()),
                folded=sum(p.numel() for p in folded.parameters()))


def development_data(cfg, split):
    if split not in ("train", "val"):
        raise ValueError("Only train and val allowed")
    path, key = (("train_v2.json", "manifest") if split == "train"
                 else ("val_samples.json", "validation"))
    path = OUT / path
    if sha(path) != cfg[key]:
        raise ValueError("Dataset V2 identity mismatch")
    data = json.loads(path.read_text())
    rows = data["train"] if split == "train" else data
    root = ROOT / "data/insects"
    samples = []
    for row in rows:
        p = root / row["path"]
        label = row["label"]
        if (p.parent != root / split / cfg["classes"][label] or
                p.resolve() != p or sha(p) != row["sha256"]):
            raise ValueError("Invalid input")
        samples.append((p, label))
    images = pixels(SimpleNamespace(samples=samples, loader=pil_loader), 32)
    return images.cuda(), torch.tensor([y for _, y in samples], device="cuda")


@torch.inference_mode()
def evaluate(net, val, truth):
    net.eval()
    logits = torch.cat([net(x) for x in val.split(128)])
    scores = metrics(truth.cpu().numpy(), logits.cpu().numpy())
    scores["minimum_recall"] = min(scores["recall"])
    return scores, logits.cpu()


def accepted(r):
    return (r["accuracy"] >= .83 and r["macro_recall"] >= .76 and
            r["macro_f1"] >= .77 and r["minimum_recall"] >= .45)


def run(SOURCE, SOURCE_SHA, DEST, seed):
    if not torch.cuda.is_available() or sha(SOURCE) != SOURCE_SHA:
        raise RuntimeError("CUDA or trusted source unavailable")
    start = time.monotonic()
    set_seed(seed)
    ck = torch.load(SOURCE, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if any(sha(Path(__file__).with_name(k) if k=="train_v4.py" else ROOT / k) != v for k, v in cfg["sources"].items()):
        raise ValueError("Protocol source changed")
    parent = model(32)
    parent.load_state_dict(ck["model_state"], strict=True)
    images, labels = development_data(cfg, "train")
    val, truth = development_data(cfg, "val")
    mu, sd = (torch.tensor(cfg[k], device="cuda") for k in ("mean","std"))
    val = ((val.float()/255-mu)/sd).permute(0,3,1,2)
    target = torch.tensor([c in TARGETS for c in cfg["classes"]], device="cuda")[labels]
    rng = torch.Generator().manual_seed(42)
    aug_rng = torch.Generator().manual_seed(123)
    base, logits = evaluate(parent.cuda(), val, truth)
    if not torch.equal(logits.argmax(1), ck["val_logits"].argmax(1)):
        raise ValueError("Baseline replay mismatch")
    parent.cpu()
    DEST.mkdir(exist_ok=False)
    save_json(DEST/"baseline.json", dict(config=cfg, source=SOURCE_SHA, plan=PLAN,
              script_sha256=sha(Path(__file__)), geometry=geometry(parent), metrics=base))
    parent_hash = SOURCE_SHA
    for stage, (widths, epochs) in enumerate(PLAN, 1):
        tick = time.monotonic()
        out = DEST/f"stage{stage}"
        out.mkdir()
        net, kept = prune(parent, widths)
        meta = dict(widths=widths, kept=kept, parent=parent_hash, geometry=geometry(net),
                    epochs=epochs, lr=.0003, eta_min=.00001, weight_decay=.0001)
        save_json(out/"stage.json", meta)
        net.cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00001)
        history = []
        for epoch in range(epochs+1):
            training = {}
            if epoch:
                order = torch.randperm(len(labels), generator=rng).cuda()
                draws = torch.rand(len(labels), 5, 1, 1, 1, generator=aug_rng).cuda()

                def batches():
                    for idx, params in zip(order.split(128), draws.split(128)):
                        x = augment(images[idx].float()/255, params, target[idx])
                        yield ((x-mu)/sd).permute(0,3,1,2), labels[idx]

                training = run_epoch(net, batches(), nn.CrossEntropyLoss(), torch.device("cuda"), opt)
                training["lr"] = opt.param_groups[0]["lr"]
                scheduler.step()
            scores, logits = evaluate(net, val, truth)
            path = out/f"epoch_{epoch:02}.pt"
            torch.save(dict(model_state=net.state_dict(), widths=widths, epoch=epoch,
                            stage=stage, config=cfg, parent_sha256=parent_hash,
                            val_logits=logits), path)
            rec = dict(scores, epoch=epoch, training=training, checkpoint=path.name,
                       sha256=sha(path), elapsed=time.monotonic()-tick, accepted=accepted(scores))
            history.append(rec)
            save_json(path.with_suffix(".json"), rec)
            print(stage, epoch, *(round(scores[k],4) for k in
                  ("accuracy","macro_recall","macro_f1","minimum_recall")), flush=True)
        # Prefer a checkpoint meeting all four gates, then macro F1, then earliest.
        best = max(history[1:], key=lambda r: (r["accepted"], r["macro_f1"]))
        save_json(out/"best.json", best)
        parent_hash = best["sha256"]
        parent = dense(widths)
        saved = torch.load(out/best["checkpoint"], map_location="cpu", weights_only=True)
        parent.load_state_dict(saved["model_state"], strict=True)
    save_json(DEST/"complete.json", dict(seconds=time.monotonic()-start,
              epochs=sum(n for _, n in PLAN), gpu=torch.cuda.get_device_name()))
