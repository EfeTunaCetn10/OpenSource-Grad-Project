"""Paired FP32 validation comparison of targeted CE against the E0/E1 runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_e0_e1 import MINORITY, POLICIES, aggregate, compare, day_draws
from train_e0_e1 import SEEDS, save_json, sha, targeted_class_weights


def check_pair(base, weighted):
    """Require identical data, environment, model, training schedule and RNG starts."""
    a = json.loads((base / "run_config.json").read_text())
    b = json.loads((weighted / "run_config.json").read_text())
    if a["loss"] != "ordinary CE" or a.get("class_weights") is not None:
        raise ValueError("Expected an ordinary CE control")
    expected = targeted_class_weights(a["class_names"]).tolist()
    if [i for i, w in enumerate(expected) if w > 1] != MINORITY:
        raise ValueError("Unexpected class order")
    a.update(loss="targeted weighted CE", validation_loss="unweighted cross entropy",
             class_weights=expected)
    for cfg in (a, b):
        cfg["source_sha256"].pop("train_e0_e1.py")
    if a != b:
        raise ValueError(f"Unmatched configuration for {weighted}")
    for name in ("initial_rng.pt", "val_samples.json"):
        if sha(base / name) != sha(weighted / name):
            raise ValueError(f"Mismatched {name} for {weighted}")


def counts(report, policy):
    return np.array([report["runs"][s]["selected"][policy]["daily_confusion"]
                     for s in SEEDS])


def paired_summary(control, candidate):
    for field in ("seeds", "days", "class_names", "minority_indices", "boot_seed", "replicates"):
        if control[field] != candidate[field]:
            raise ValueError(f"Unmatched {field}")
    draws = day_draws(len(control["days"]))
    result = {}
    for policy in POLICIES:
        # The existing paired estimator uses the 'accuracy' slot as its reference.
        ref = counts(control, policy)
        comparisons = {"accuracy": ref, "e2_accuracy": counts(candidate, "accuracy")}
        if policy != "accuracy":
            comparisons["e2_same_policy"] = counts(candidate, policy)
        stats = aggregate(comparisons, draws)
        stats.pop("accuracy")
        result[policy] = stats
    return result


def compare_experiments(base, weighted):
    for seed in SEEDS:
        check_pair(base / f"seed{seed}", weighted / f"seed{seed}")
    # Recompute both sets of selections and all epoch metrics from stored logits.
    control = compare(base)
    prior = base / "comparison.json"
    if json.loads(json.dumps(control)) != json.loads(prior.read_text()):
        raise ValueError("Could not reproduce archived E0/E1 comparison")
    candidate = compare(weighted)
    candidate["vs_control"] = paired_summary(control, candidate)
    candidate["control_sha256"] = sha(prior)
    candidate["paired_analyzer_sha256"] = sha(Path(__file__))
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("weighted", type=Path)
    args = parser.parse_args()
    report = compare_experiments(args.control, args.weighted)
    save_json(args.weighted / "comparison.json", report)
    for key, item in report["vs_control"]["accuracy"]["e2_accuracy"].items():
        print(f"{key}: E2 {item['mean']:.5f}, E2 minus E0 {item['paired_mean']:+.5f}")
