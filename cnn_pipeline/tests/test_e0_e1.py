import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

import train_e0_e1 as e0
from compare_e0_e1 import aggregate, by_day, day_draws, resample_counts, select


def test_tied_logits_and_unpredicted_classes():
    m = e0.metrics(np.arange(10), np.zeros((10, 10)))
    assert m["accuracy"] == m["macro_recall"] == .1
    assert m["precision"] == [.1] + [0.] * 9
    assert m["macro_f1"] == pytest.approx(2 / 11 / 10)
    assert m["confusion"] == [[1] + [0] * 9] * 10


def test_reject_missing_class_and_nonfinite_logits():
    with pytest.raises(ValueError, match="missing"):
        e0.metrics(np.arange(9), np.zeros((9, 10)))
    with pytest.raises(ValueError, match="finite"):
        e0.metrics(np.arange(10), np.full((10, 10), np.nan))


def test_reject_test_split_before_constructing_folder(monkeypatch):
    def unexpected(*args):
        pytest.fail("Unexpected dataset access")
    monkeypatch.setattr(e0.datasets, "ImageFolder", unexpected)
    with pytest.raises(ValueError, match="development"):
        e0.checked_folder(None, "test", None)


def test_class_order_and_file_identity(tmp_path):
    entries = []
    for i in range(10):
        p = tmp_path / "val" / str(i) / "x.jpg"
        p.parent.mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(p)
        entries.append(dict(split="val", destination=f"val/{i}/x.jpg",
                            sha256=e0.sha(p), day="20240101", **{"class": str(i)}))
    manifest = dict(class_to_idx={str(i): i for i in range(10)}, samples=entries)
    _, rows = e0.checked_folder(tmp_path, "val", manifest)
    assert [r["label"] for r in rows] == list(range(10))
    manifest["class_to_idx"]["0"] = 1
    with pytest.raises(ValueError, match="ordering"):
        e0.checked_folder(tmp_path, "val", manifest)
    manifest["class_to_idx"]["0"] = 0
    entries[0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="Unexpected sample"):
        e0.checked_folder(tmp_path, "val", manifest)


def test_cache_retains_fresh_augmentation_and_rng():
    image = Image.fromarray(np.arange(33 * 37 * 3, dtype=np.uint8).reshape(33, 37, 3))
    folder = SimpleNamespace(loader=lambda path: image, samples=[("one", 3)])
    cached = e0.ResizedTrainingSet(folder, [.4] * 3, [.2] * 3)
    original = transforms.Compose([transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(), transforms.ColorJitter(.15, .15, .10),
        transforms.ToTensor(), transforms.Normalize([.4] * 3, [.2] * 3)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        expected = [original(image) for _ in range(5)]
        rng = torch.get_rng_state()
        torch.manual_seed(123)
        assert all(torch.equal(cached[0][0], x) for x in expected)
        assert torch.equal(rng, torch.get_rng_state())


def test_exclusive_output(tmp_path):
    e0.save_json(tmp_path / "a.json", [1])
    with pytest.raises(FileExistsError):
        e0.save_json(tmp_path / "a.json", [2])
    assert json.loads((tmp_path / "a.json").read_text()) == [1]
    with pytest.raises(FileExistsError):
        e0.train(42, tmp_path)


def test_pareto_frontier_se_f1_and_ties():
    scores = np.array([[.70, .55, .57], [.70, .55, .57], [.69, .59, .59],
                       [.68, .60, .60], [.69, .61, .56], [.68, .57, .57]])
    best, frontier, eligible = select(scores, np.array([0, 0, .012, .005, .02, .03]))
    assert best == dict(accuracy=0, macro_recall=4, macro_f1=3, pareto=2)
    assert frontier == [0, 1, 2, 3, 4] and eligible == [0, 1, 2]
    assert select(scores, np.zeros(6))[0]["pareto"] == 0


def test_paired_bootstrap_counts_and_missing_support():
    y = np.tile(np.arange(10), 3)
    d = np.repeat(np.arange(3), 10)
    p = y.copy()
    p[:5] = 9
    a = by_day(y, p, d, 3)
    b = by_day(y, y, d, 3)
    matrices = np.stack([a, b, b])
    weights = np.array([[1, 1, 1], [2, 0, 1]])
    r = resample_counts(matrices, weights)
    assert r.shape == (2, 3, 4)
    assert np.allclose(r[:, 0, 0], [25 / 30, 20 / 30])
    assert np.allclose(r[:, 1:, :], 1)
    assert r[0, 0, 2] == pytest.approx(e0.metrics(y, np.eye(10)[p])["macro_f1"])
    assert r[0, 0, 3] == pytest.approx((2/3 + 2/3 + 1 + 1) / 4)
    matrices[0, :, 0, :] = 0
    assert np.isnan(resample_counts(matrices, weights)[:, 0, 1:]).all()


def test_identical_selection_has_zero_paired_interval():
    y = np.tile(np.arange(10), 3)
    a = by_day(y, y, np.repeat(np.arange(3), 10), 3)
    repeated = np.stack([a, a, a])
    summary = aggregate(dict(accuracy=repeated, pareto=repeated), day_draws(3))
    for row in summary["pareto"].values():
        assert row["paired_ci95"] == [0, 0]
        assert row["mean"] == 1 and row["sd"] == 0
