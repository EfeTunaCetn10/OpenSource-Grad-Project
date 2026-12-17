"""FP32 E0/E1 training or opt-in E2 targeted CE, retaining all 60 epochs."""
import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from torchvision import datasets, transforms

from data import _loader, _read_stats, build_insect_eval_transform
from train import build_loss_functions, build_model, run_epoch, set_seed, targeted_class_weights

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 456)
EPOCHS = 60
VERSION = "v3_48_deep_pool_refine"
SPLIT_SHA = "fd7fbe0b975f2c792cce5795836fd2708f66b1ff822759616e512dda4ffece7a"
STATS_SHA = "45f73d632d62a11e2a8698d3f3280dda96ed20e0ed960de89c95bedea5c8cfab"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def metrics(labels, logits):
    if logits.shape != (len(labels), 10) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits for all ten classes")
    if np.any((labels < 0) | (labels >= 10)):
        raise ValueError("Invalid class index")
    matrix = np.bincount(labels * 10 + logits.argmax(1), minlength=100).reshape(10, 10)
    n, predicted, tp = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    if not n.all():
        raise ValueError("Validation missing a class")
    precision = tp / np.maximum(predicted, 1)
    recall = tp / n
    f1 = 2 * tp / (n + predicted)
    return dict(accuracy=float(tp.sum() / n.sum()), macro_recall=float(recall.mean()),
                macro_f1=float(f1.mean()), macro_precision=float(precision.mean()),
                recall=recall.tolist(), precision=precision.tolist(), f1=f1.tolist(),
                confusion=matrix.tolist())


class ResizedTrainingSet(torch.utils.data.Dataset):
    """Cache only deterministic RGB decode/resize. Draw augmentation anew at each access."""
    def __init__(self, folder, mean, std):
        resize = transforms.Resize((48, 48))
        self.images = [(resize(folder.loader(path)), y) for path, y in folder.samples]
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, target = self.images[i]
        return self.augment(image), target


def checked_folder(root, split, manifest):
    if split not in ("train", "val"):
        raise ValueError("Only development splits are allowed")
    folder = datasets.ImageFolder(root / split)
    if folder.class_to_idx != manifest["class_to_idx"] or len(folder.classes) != 10:
        raise ValueError("Class ordering differs from manifest")
    expected = {r["destination"]: r for r in manifest["samples"] if r["split"] == split}
    rows = []
    for path, label in folder.samples:
        p = Path(path)
        key = p.relative_to(root).as_posix()
        row = expected.pop(key)
        if (not p.resolve().is_relative_to(root.resolve() / split)
                or folder.classes[label] != row["class"] or sha(p) != row["sha256"]):
            raise ValueError(f"Unexpected sample: {key}")
        rows.append(dict(path=key, label=label, day=row["day"], sha256=row["sha256"]))
    if expected:
        raise ValueError("Incomplete development split")
    return folder, rows


def experiment_losses(classes, targeted):
    weights = targeted_class_weights(classes) if targeted else None
    return build_loss_functions(0.0, weights)


def train(seed, out, *, targeted=False):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    set_seed(seed)
    torch.set_num_threads(4)
    root = ROOT / "data/insects"
    stats, split = root / "stats.json", root / "split_manifest.json"
    if sha(stats) != STATS_SHA or sha(split) != SPLIT_SHA:
        raise ValueError("Development dataset identity changed")
    manifest = json.loads(split.read_text())
    mean, std = _read_stats(stats)
    train_set, train_rows = checked_folder(root, "train", manifest)
    val_set, val_rows = checked_folder(root, "val", manifest)
    if {r["day"] for r in train_rows} & {r["day"] for r in val_rows}:
        raise ValueError("Capture day overlap")
    save_json(out / "val_samples.json", val_rows)
    val_set.transform = build_insect_eval_transform(mean, std, 48)
    train_loader = _loader(ResizedTrainingSet(train_set, mean, std), 128, True, 0, False)
    val_loader = _loader(val_set, 128, False, 0, False)
    model = build_model(VERSION, 3, 10).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5)
    train_criterion, val_criterion = experiment_losses(val_set.classes, targeted)
    sources = [Path(__file__).name, "train.py", "data.py", "model.py", "model_v3.py",
               "model_v3_48.py", "model_v3_48_deep.py", "model_v3_48_deep_pool.py",
               "model_v3_48_deep_pool_refine.py"]
    snapshot = out / "source"
    snapshot.mkdir()
    for name in sources:
        (snapshot / name).write_bytes((ROOT / name).read_bytes())
    config = dict(seed=seed, model_version=VERSION, dataset="insects", epochs=EPOCHS,
                  input_channels=3, image_size=[48, 48], class_names=val_set.classes,
                  mean=mean, std=std, split_sha256=SPLIT_SHA, stats_sha256=STATS_SHA,
                  train_samples=len(train_set), val_samples=len(val_set),
                  val_samples_sha256=sha(out / "val_samples.json"),
                  device="cpu", threads=torch.get_num_threads(), workers=0,
                  shuffle_seed=42, skip_test=True, batch_size=128, optimizer="AdamW",
                  learning_rate=0.001, weight_decay=0.0001, scheduler="cosine", eta_min=1e-5,
                  loss="ordinary CE", augmentation="full resize 48, flip .5, jitter .15/.15/.10",
                  source_sha256={name: sha(snapshot / name) for name in sources},
                  python=platform.python_version(), torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), pillow=PIL.__version__,
                  numpy=np.__version__, platform=platform.platform(),
                  omp_wait_policy=os.getenv("OMP_WAIT_POLICY"))
    if targeted:
        config.update(loss="targeted weighted CE", class_weights=train_criterion.weight.tolist(),
                      validation_loss="unweighted cross entropy")
    save_json(out / "run_config.json", config)
    torch.save(dict(torch=torch.get_rng_state(), python=random.getstate(),
                    train=train_loader.generator.get_state(), val=val_loader.generator.get_state()),
               out / "initial_rng.pt")
    print(f"seed={seed} ready train={len(train_set)} val={len(val_set)}", flush=True)
    history = []
    for epoch in range(1, EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, train_criterion, torch.device("cpu"), optimizer)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(x) for x, _ in val_loader])
            labels = torch.tensor(val_set.targets)
            loss = val_criterion(logits, labels).item()
        schedule.step()
        scores = metrics(labels.numpy(), logits.numpy())
        checkpoint = out / f"epoch_{epoch:02}.pt"
        torch.save(dict(model_state=model.state_dict(), seed=seed, epoch=epoch,
                        training_config=config, model_name=type(model).__name__,
                        class_names=val_set.classes, mean=mean, std=std,
                        image_size=[48, 48], input_channels=3, val_logits=logits), checkpoint)
        record = dict(epoch=epoch, train_loss=tr["loss"], train_accuracy=tr["accuracy"],
                      learning_rate=lr, val_loss=loss, **scores,
                      checkpoint=checkpoint.name, sha256=sha(checkpoint),
                      elapsed_s=round(time.monotonic() - start, 2))
        save_json(checkpoint.with_suffix(".json"), record)
        history.append(record)
        print(f"{seed} epoch={epoch:02} acc={scores['accuracy']:.5f} "
              f"MR={scores['macro_recall']:.5f} F1={scores['macro_f1']:.5f} "
              f"elapsed={record['elapsed_s']}s", flush=True)
    save_json(out / "history.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targeted-class-weighted", action="store_true",
                        help="E2: fixed 1.15 class weights in training only")
    args = parser.parse_args()
    train(args.seed, args.output_dir, targeted=args.targeted_class_weighted)
