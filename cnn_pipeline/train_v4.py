"""Two fixed resolution runs. No test loader or export path."""
import argparse
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import Resize

from train import run_epoch, set_seed
from train_e0_e1 import ROOT, SPLIT_SHA, checked_folder, metrics, save_json, sha

WIDTHS = (32, 32, 64, 64, 96, 96)
POOLS = (1, 3, 4, 5)
TARGETS = ("beetle", "bug", "fly_sarco", "hfly_sphaero")
OUT = ROOT / "outputs/v4_20261216"


def model(size):
    layers, c = [], 3
    for i, width in enumerate(WIDTHS):
        layers.extend([nn.Conv2d(c, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU()])
        if i in POOLS:
            layers.append(nn.MaxPool2d(2))
        c = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(c * (size // 16)**2, 64),
                         nn.ReLU(), nn.Dropout(.25), nn.Linear(64, 10))


def prepare():
    root = ROOT / "data/insects"
    path = root / "split_manifest.json"
    if sha(path) != SPLIT_SHA:
        raise ValueError("Unexpected split")
    manifest = json.loads(path.read_text())
    tr, rows = checked_folder(root, "train", manifest)
    va, val = checked_folder(root, "val", manifest)
    days = {r["day"] for r in rows}
    if days & {r["day"] for r in val} or len({r["sha256"] for r in rows + val}) != len(rows + val):
        raise ValueError("Duplicate or group overlap")
    excluded = {}
    source = root.parent / "source" / manifest["archive"]
    with zipfile.ZipFile(source) as archive:
        for name in ("beetle_oedem", "bug_grapho", "other"):
            hashes, dates = [], Counter()
            for key in archive.namelist():
                day = Path(key).name[:8]
                if key.startswith(name + "/") and day in days:
                    raw = archive.read(key)
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                    hashes.append(hashlib.sha256(raw).hexdigest())
                    dates[day] += 1
            excluded[name] = dict(count=len(hashes), days=len(dates), unique=len(set(hashes)),
                                  overlap=len(set(hashes) & {r["sha256"] for r in rows + val}),
                                  reason="No verified mapping to the ten labels")
    save_json(OUT / "train_v2.json", dict(version=2, parent_sha256=SPLIT_SHA,
              classes=tr.classes, train=rows, excluded=excluded, added_originals=0))
    save_json(OUT / "val_samples.json", val)
    print(excluded, flush=True)
    return tr, va


def pixels(folder, size):
    resize = Resize((size, size))
    return torch.from_numpy(np.stack([np.asarray(resize(folder.loader(p))) for p, _ in folder.samples]))


def normalize_stats(images):
    x = images.double().div_(255)
    return x.mean((0, 1, 2)).float(), x.std((0, 1, 2), unbiased=False).float()


def augment(x, params, targeted):
    # Per-image random draws shared across resolutions, independent of model RNG.
    h, v, brightness, contrast, saturation = params.unbind(1)
    x = torch.where(h < .5, x.flip(2), x)
    x = torch.where((v < .5) & targeted[:, None, None, None], x.flip(1), x)
    x = (x * (.90 + .20 * brightness)).clamp_(0, 1)
    gray = .2989*x[..., :1] + .587*x[..., 1:2] + .114*x[..., 2:]
    center = gray.mean((1, 2), keepdim=True)
    x = ((x - center) * (.90 + .20 * contrast) + center).clamp_(0, 1)
    gray = .2989*x[..., :1] + .587*x[..., 1:2] + .114*x[..., 2:]
    return ((x - gray) * (.95 + .10 * saturation) + gray).clamp_(0, 1)


def train_one(tr, va, size, device):
    start = time.monotonic()
    out = OUT / ("V4-A" if size == 32 else "V4-B")
    out.mkdir()
    set_seed(123)
    rng = torch.Generator().manual_seed(42)
    aug_rng = torch.Generator().manual_seed(123)
    images = pixels(tr, size)
    mu, sd = normalize_stats(images)
    net = model(size).to(device)
    config = dict(size=size, seed=123, device=str(device), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  mean=mu.tolist(), std=sd.tolist(), classes=tr.classes,
                  parameters=sum(p.numel() for p in net.parameters()), epochs=60,
                  batch_size=128, loss="CE", optimizer="AdamW", lr=.001, weight_decay=.0001,
                  scheduler="cosine", eta_min=.00001, shuffle_seed=42, augmentation_seed=123,
                  augmentation="H flip .5, targeted V flip .5, B/C/S .10/.10/.05",
                  targeted=TARGETS, manifest=sha(OUT / "train_v2.json"),
                  validation=sha(OUT / "val_samples.json"),
                  sources={k:sha(ROOT/k) for k in ("train_v4.py","train_e0_e1.py","train.py")})
    save_json(out / "config.json", config)
    mu, sd = mu.to(device), sd.to(device)
    images = images.to(device)
    val = ((pixels(va, size).to(device).float()/255 - mu)/sd).permute(0, 3, 1, 2)
    labels = torch.tensor(tr.targets, device=device)
    truth = torch.tensor(va.targets, device=device)
    targeted = torch.tensor([c in TARGETS for c in tr.classes], device=device)[labels]
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60, eta_min=.00001)
    ce = nn.CrossEntropyLoss()
    best, history = {}, []
    vertical = Counter()
    for epoch in range(1, 61):
        order = torch.randperm(len(tr), generator=rng)
        draws = torch.rand(len(tr), 5, 1, 1, 1, generator=aug_rng)
        for i in order[draws[:, 1, 0, 0, 0] < .5].tolist():
            cls = tr.classes[tr.targets[i]]
            if cls in TARGETS:
                vertical[cls] += 1

        def batches():
            for idx, params in zip(order.to(device).split(128), draws.to(device).split(128)):
                x = augment(images[idx].float()/255, params, targeted[idx])
                yield ((x-mu)/sd).permute(0, 3, 1, 2), labels[idx]

        lr = opt.param_groups[0]["lr"]
        train_stats = run_epoch(net, batches(), ce, device, opt)
        sched.step()
        net.eval()
        with torch.inference_mode():
            logits = torch.cat([net(x) for x in val.split(128)])
            loss = ce(logits, truth).item()
        scores = metrics(np.array(va.targets), logits.cpu().numpy())
        record = dict(epoch=epoch, train_accuracy=train_stats["accuracy"],
                      train_loss=train_stats["loss"], lr=lr, val_loss=loss, **scores,
                      minimum_recall=min(scores["recall"]), elapsed=time.monotonic()-start,
                      vertical_total=dict(vertical),
                      schedule_sha256=hashlib.sha256(order.numpy().tobytes()+draws.numpy().tobytes()).hexdigest())
        improved = [k for k in ("accuracy","macro_recall","macro_f1")
                    if k not in best or scores[k] > best[k]["score"]]
        if improved:
            ck = out / f"epoch_{epoch:02}.pt"
            torch.save(dict(model_state=net.state_dict(), config=config, epoch=epoch,
                            val_logits=logits.cpu()), ck)
            digest = sha(ck)
            for key in improved:
                best[key] = dict(epoch=epoch, score=scores[key], path=ck.name, sha256=digest)
        history.append(record)
        save_json(out / f"epoch_{epoch:02}.json", record)
        print(size, epoch, *(round(scores[k], 4) for k in ("accuracy","macro_recall","macro_f1")),
              round(record["elapsed"], 1), flush=True)
    save_json(out / "history.json", history)
    save_json(out / "best.json", best)


def smoke(device):
    for size, expected in [(32,229674),(48,260394)]:
        net = model(size).to(device)
        assert sum(p.numel() for p in net.parameters()) == expected
        x = torch.rand(128, size, size, 3, device=device)
        y = augment(x, torch.rand(128,5,1,1,1,device=device),
                    torch.arange(128,device=device)%2 == 0)
        z = net(y.permute(0,3,1,2))
        nn.functional.cross_entropy(z, torch.arange(128,device=device)%10).backward()
        assert z.shape == (128,10) and all(torch.isfinite(p.grad).all() for p in net.parameters())
        print("smoke PASS", device, size, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda","cpu"), required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.smoke:
        smoke(device)
    else:
        OUT.mkdir(exist_ok=False)
        tr, va = prepare()
        for size in (32, 48):
            train_one(tr, va, size, device)
