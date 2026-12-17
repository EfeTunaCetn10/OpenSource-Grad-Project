"""Compare predeclared E0/E1 policies on identical validation logits, without training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_e0_e1 import EPOCHS, SEEDS, SPLIT_SHA, STATS_SHA, metrics, save_json, sha

KEYS = ("accuracy", "macro_recall", "macro_f1")
POLICIES = (*KEYS, "pareto")
MINORITY = [1, 3, 5, 9]
REPLICATES = 10000
BOOT_SEED = 123


def day_draws(n_days):
    return np.random.default_rng(BOOT_SEED).multinomial(
        n_days, np.full(n_days, 1 / n_days), REPLICATES)


def select(scores, difference_se):
    """Return zero-based epoch indices. Ties on a single metric retain the earlier epoch."""
    if scores.shape != (len(difference_se), 3) or not np.isfinite(scores).all():
        raise ValueError("Invalid epoch scores")
    best = dict(zip(KEYS, scores.argmax(0).tolist()))
    ref = scores[best["accuracy"]]
    frontier = []
    for i, row in enumerate(scores):
        if not np.any((scores >= row).all(1) & (scores > row).any(1)):
            frontier.append(i)
    eligible = [i for i in frontier if ref[0] - scores[i, 0] <= difference_se[i]
                and scores[i, 2] >= ref[2]]
    best["pareto"] = max(eligible, key=lambda i: (*scores[i, [1, 0, 2]], -i),
                         default=best["accuracy"])
    return best, frontier, eligible


def load_run(folder, seed, labels):
    config = json.loads((folder / "run_config.json").read_text())
    rows = json.loads((folder / "history.json").read_text())
    if (len(rows) != EPOCHS or config["seed"] != seed or
            config["stats_sha256"] != STATS_SHA or config["split_sha256"] != SPLIT_SHA or
            config["val_samples_sha256"] != sha(folder / "val_samples.json") or
            config["val_samples"] != len(labels)):
        raise ValueError("Incomplete or mismatched experiment")
    for name, expected in config["source_sha256"].items():
        if sha(folder / "source" / name) != expected:
            raise ValueError("Training source snapshot changed")
    predictions = []
    for epoch, row in enumerate(rows, 1):
        path = folder / f"epoch_{epoch:02}.pt"
        if (row["epoch"] != epoch or row["checkpoint"] != path.name or
                sha(path) != row["sha256"] or row != json.loads(path.with_suffix(".json").read_text())):
            raise ValueError(f"History mismatch for {path}")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["epoch"] != epoch or ck["seed"] != seed or ck["training_config"] != config:
            raise ValueError(f"Checkpoint identity mismatch for {path}")
        logits = ck["val_logits"].numpy()
        for key, value in metrics(labels, logits).items():
            if row[key] != value:
                raise ValueError(f"{path}: metric mismatch for {key}")
        predictions.append(logits.argmax(1))
    return rows, np.stack(predictions), {k: v for k, v in config.items() if k != "seed"}


def by_day(y, p, days, n_days):
    return np.bincount(100 * days + 10 * y + p, minlength=n_days * 100).reshape(n_days, 10, 10)


def compare_seed(rows, preds, labels, days, draws):
    n_days = draws.shape[1]
    scores = np.array([[r[k] for k in KEYS] for r in rows])
    correct = np.stack([np.bincount(days[p == labels], minlength=n_days) for p in preds])
    differences = correct - correct[scores[:, 0].argmax()]
    sample_sizes = draws @ np.bincount(days)
    paired_se = ((draws @ differences.T) / sample_sizes[:, None]).std(0, ddof=1)
    best, frontier, eligible = select(scores, paired_se)
    chosen = {}
    matrices = {}
    for policy, i in best.items():
        r = rows[i]
        matrices[policy] = by_day(labels, preds[i], days, n_days)
        chosen[policy] = dict(r, paired_accuracy_se=float(paired_se[i]),
                              minority_recall=float(np.mean(np.array(r["recall"])[MINORITY])),
                              daily_confusion=matrices[policy].tolist())
    return dict(selected=chosen, pareto_epochs=[i + 1 for i in frontier],
                eligible_epochs=[i + 1 for i in eligible],
                paired_accuracy_se=paired_se.tolist()), matrices


def resample_counts(matrices, weights):
    """Shape [draw,seed,metric]. Preserve the ten-class denominator or flag missing support."""
    tp = weights @ matrices.diagonal(axis1=2, axis2=3)
    actual = weights @ matrices.sum(3)
    predicted = weights @ matrices.sum(2)
    complete = actual.min(2) > 0
    recall = tp / np.maximum(actual, 1)
    f1 = 2 * tp / np.maximum(actual + predicted, 1)
    results = np.stack([tp.sum(2) / actual.sum(2), recall.mean(2), f1.mean(2),
                        recall[:, :, MINORITY].mean(2)], axis=2)
    results[~complete, 1:] = np.nan
    return results.transpose(1, 0, 2)


def aggregate(matrices, draws):
    n_seeds, n_days = matrices["accuracy"].shape[:2]
    seed_weights = np.random.default_rng(BOOT_SEED + 1).multinomial(
        n_seeds, np.full(n_seeds, 1 / n_seeds), len(draws)) / n_seeds
    weights = np.vstack([np.ones((1, n_days), dtype=int),
                         1 - np.eye(n_days, dtype=int), draws])
    scores = {k: resample_counts(m, weights) for k, m in matrices.items()}
    summary = {}
    for policy, values in scores.items():
        paired = values - scores["accuracy"]
        draws_delta = (paired[1 + n_days:] * seed_weights[:, :, None]).sum(1)
        leave_seed = (paired[0].sum(0) - paired[0]) / (n_seeds - 1)
        leave_day = paired[1:1 + n_days].mean(1)
        summary[policy] = {}
        for i, key in enumerate((*KEYS, "minority_recall")):
            b = draws_delta[:, i]
            valid = np.isfinite(b)
            summary[policy][key] = dict(
                mean=float(values[0, :, i].mean()), sd=float(values[0, :, i].std(ddof=1)),
                paired_mean=float(paired[0, :, i].mean()),
                paired_sd=float(paired[0, :, i].std(ddof=1)),
                paired_ci95=np.percentile(b[valid], [2.5, 97.5]).tolist(),
                valid_replicates=int(valid.sum()), leave_seed_out=leave_seed[:, i].tolist(),
                leave_day_out=[float(x) if np.isfinite(x) else None for x in leave_day[:, i]])
    return summary


def compare(root):
    samples = json.loads((root / f"seed{SEEDS[0]}" / "val_samples.json").read_text())
    labels = np.array([r["label"] for r in samples])
    names, days = np.unique([r["day"] for r in samples], return_inverse=True)
    draws = day_draws(len(names))
    results = {}
    all_matrices = {p: [] for p in POLICIES}
    reference = None
    for seed in SEEDS:
        rows, predictions, config = load_run(root / f"seed{seed}", seed, labels)
        if reference is not None and reference != config:
            raise ValueError("Non-seed parameters differ")
        reference = config
        results[seed], matrices = compare_seed(rows, predictions, labels, days, draws)
        for p in POLICIES:
            all_matrices[p].append(matrices[p])
    summary = aggregate({k: np.stack(v) for k, v in all_matrices.items()}, draws)
    return dict(seeds=list(SEEDS), days=names.tolist(), class_names=reference["class_names"],
                minority_indices=MINORITY, boot_seed=BOOT_SEED, replicates=REPLICATES,
                analyzer_sha256=sha(Path(__file__)), runs=results, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    root = parser.parse_args().experiment
    result = compare(root)
    save_json(root / "comparison.json", result)
    for policy, stats in result["summary"].items():
        print(policy, *(f"{key}={row['mean']:.5f}±{row['sd']:.5f}" for key, row in stats.items()))
