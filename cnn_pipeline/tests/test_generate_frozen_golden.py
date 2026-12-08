"""Focused selection, layout and exact signed comparison tests."""

import json
from PIL import Image
from calibration import sha256
from generate_frozen_golden import run as golden_run

import pytest
import torch

from generate_frozen_golden import (POOL_SHAPES, capture_netprog, capture_oracle,
                                    compare_layer, normalize, select_samples)
from frozen_ptq_to_netprog import convert
from fpga_model.netprog import pack_model
from test_inspect_frozen_artifacts import artifacts  # noqa: F401


def test_deterministic_selection():
    samples = [{"path": str(i)} for i in range(9)]
    assert [s["path"] for s in select_samples(samples)] == ["0", "4", "8"]
    assert select_samples(samples) == select_samples(samples)
    with pytest.raises(ValueError, match="at least three"):
        select_samples(samples[:2])


def test_conv_layout_and_exact_comparator():
    canonical = torch.tensor([[[-128, 7], [2, 3]], [[10, 20], [30, 40]]], dtype=torch.int8)
    hwc = canonical.permute(1, 2, 0).tolist()
    deployed = normalize(hwc, channels=2, linear=False)
    assert torch.equal(deployed, canonical)
    assert compare_layer("conv1", canonical, deployed) == {
        "layer": "conv1", "shape": [2, 2, 2], "dtype": "int8", "mismatches": 0,
        "max_abs_error": 0, "first_mismatch": None}
    deployed[1, 0, 1] = 18
    result = compare_layer("conv1", canonical, deployed)
    assert (result["mismatches"], result["max_abs_error"], result["first_mismatch"]) == (
        1, 2, [1, 0, 1])


def test_signed_fc2_logits_and_bad_shape():
    logits = [-128, -5, -1, -30, -50, -60, -70, -80, -90, -100]
    actual = normalize([[logits]], channels=10, linear=True)
    expected = torch.tensor(logits, dtype=torch.int8)
    assert compare_layer("fc2", expected, actual)["mismatches"] == 0
    assert int(actual.argmax()) == 2
    with pytest.raises(ValueError, match="FC output shape"):
        normalize([logits], channels=10, linear=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_layer("fc2", expected[:-1], actual)


def test_netprog_capture_uses_fpga_requant_reference(artifacts):
    root, ptq, *_ = artifacts
    packed = pack_model(convert(ptq, source_root=root))
    logits, stages, pools = capture_netprog(packed, torch.zeros((3, 48, 48), dtype=torch.int8))
    assert len(stages) == 7
    assert len(pools) == 4
    assert len(logits) == 10


def test_post_pool_capture_and_exact_comparison(artifacts):
    root, ptq, _, weights, _ = artifacts
    q = json.loads((ptq / "qparams.json").read_text())
    prepared = {"activation_scales": q["activation_scales"],
                "layers": [{**row, "weights": weights[row["name"] + ".weight"]}
                           for row in q["layers"]]}
    image = torch.zeros((3, 48, 48), dtype=torch.float32)
    _, _, canonical_pool = capture_oracle(image, prepared)
    packed = pack_model(convert(ptq, source_root=root))
    _, _, deployed_pool = capture_netprog(packed, torch.zeros((3, 48, 48), dtype=torch.int8))
    assert len(canonical_pool) == len(deployed_pool) == 4
    for (name, shape), expected, actual in zip(POOL_SHAPES.items(), canonical_pool,
                                                deployed_pool, strict=True):
        normalized = normalize(actual, channels=shape[0], linear=False)
        assert tuple(expected.shape) == shape
        assert compare_layer(name + ".post_pool", expected.to(torch.int8),
                             normalized)["mismatches"] == 0
    changed = normalize(deployed_pool[0], channels=16, linear=False)
    changed[0, 0, 0] = 1
    result = compare_layer("conv1.post_pool", canonical_pool[0].to(torch.int8), changed)
    assert result["mismatches"] == 1
    assert result["first_mismatch"] == [0, 0, 0]

def test_golden_symlink_and_late_invalid_destination(artifacts, tmp_path):
    root, ptq, q, _, save = artifacts
    val = root / 'cnn_pipeline/data/insects/val'
    val.mkdir(parents=True)
    samples = []
    for i in range(3):
        path = val / f'{i}.png'
        Image.new('RGB', (48, 48)).save(path)
        samples.append({'path': str(path.relative_to(root)), 'label': 0, 'sha256': sha256(path)})
    (ptq / 'validation_metrics.json').write_text(json.dumps({
        'split': 'val', 'class_names': [f'class_{i}' for i in range(10)], 'samples': samples}))
    save(q)
    output = tmp_path / 'golden'
    output.mkdir()
    source = ptq / 'statistics.json'
    (output / 'sample_0.json').symlink_to(source)
    before = sha256(source)
    with pytest.raises(ValueError, match='aliases protected input'):
        golden_run(ptq, root, output)
    assert sha256(source) == before
    (output / 'sample_0.json').unlink()
    (output / 'sample_0.json').write_text('existing')
    (output / 'sample_2.json').symlink_to(source)
    with pytest.raises(ValueError, match='aliases protected input'):
        golden_run(ptq, root, output)
    assert (output / 'sample_0.json').read_text() == 'existing'
