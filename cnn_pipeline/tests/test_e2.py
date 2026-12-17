import json

import numpy as np
import pytest
import torch

from compare_e2 import check_pair, paired_summary
from compare_e0_e1 import POLICIES
from train_e0_e1 import SEEDS, experiment_losses

CLASSES = ["bee", "beetle", "beetle_cocci", "bug", "fly", "fly_sarco", "fly_small",
           "hfly_episyr", "hfly_eupeo", "hfly_sphaero"]


def test_only_training_loss_changes_and_preserves_rng():
    rng = torch.get_rng_state()
    control, validation = experiment_losses(CLASSES, False)
    weighted, validation2 = experiment_losses(CLASSES, True)
    assert torch.equal(rng, torch.get_rng_state())
    assert control.weight is validation.weight is validation2.weight is None
    weights = torch.tensor([1., 1.15, 1., 1.15, 1., 1.15, 1., 1., 1., 1.15])
    assert torch.equal(weighted.weight, weights)
    assert torch.equal(experiment_losses(CLASSES[::-1], True)[0].weight, weights.flip(0))
    x = torch.eye(10) * torch.arange(10)
    y = torch.arange(10)
    nll = -x.log_softmax(1).diagonal()
    assert torch.allclose(weighted(x, y), (nll * weights).sum() / weights.sum())
    assert torch.equal(validation(x, y), validation2(x, y))
    assert not torch.equal(validation2(x, y), weighted(x, y))


def test_unmatched_controls_rejected(tmp_path):
    a, b = tmp_path / "ordinary", tmp_path / "targeted"
    for folder in (a, b):
        folder.mkdir()
        for name in ("val_samples.json", "initial_rng.pt"):
            (folder / name).write_bytes(b"identical")
    cfg = dict(loss="ordinary CE", class_names=CLASSES, batch_size=128,
               source_sha256={"train_e0_e1.py": "original", "train.py": "same"})
    (a / "run_config.json").write_text(json.dumps(cfg))
    cfg["source_sha256"]["train_e0_e1.py"] = "updated"
    cfg.update(loss="targeted weighted CE", validation_loss="unweighted cross entropy",
               class_weights=experiment_losses(CLASSES, True)[0].weight.tolist())
    path = b / "run_config.json"
    path.write_text(json.dumps(cfg))
    check_pair(a, b)
    for change in (dict(batch_size=64), dict(validation_loss="weighted"),
                   dict(class_weights=[1] * 10)):
        path.write_text(json.dumps({**cfg, **change}))
        with pytest.raises(ValueError, match="configuration"):
            check_pair(a, b)
    path.write_text(json.dumps(cfg))
    (b / "initial_rng.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="initial_rng"):
        check_pair(a, b)


def test_cross_experiment_direction_and_matched_f1():
    def report(acc_matrix, f1_matrix):
        selected = {k: {"daily_confusion": [f1_matrix if k == "macro_f1" else acc_matrix] * 2}
                    for k in POLICIES}
        return dict(seeds=SEEDS, days=[1, 2], class_names=CLASSES,
                    minority_indices=[1, 3, 5, 9], boot_seed=123, replicates=10000,
                    runs={s: {"selected": selected} for s in SEEDS})
    a = np.eye(10, dtype=int)
    b = a.copy()
    b[1, 1], b[1, 0] = 0, 1
    result = paired_summary(report(a, b), report(b, a))
    assert result["accuracy"]["e2_accuracy"]["accuracy"]["paired_mean"] == pytest.approx(-.1)
    assert result["macro_f1"]["e2_accuracy"]["accuracy"]["paired_mean"] == 0
    assert result["macro_f1"]["e2_same_policy"]["minority_recall"]["paired_mean"] == .25
