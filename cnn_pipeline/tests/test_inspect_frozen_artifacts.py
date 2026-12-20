"""Small synthetic files exercise the frozen-artifact inspection gate."""

import copy
import json
from pathlib import Path

import pytest
import torch

import inspect_frozen_artifacts as inspector
from calibration import json_bytes, sha256
from quantization import POLICY


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    root = tmp_path
    ptq = root / "cnn_pipeline/outputs/frozen/insects/ptq"
    ptq.mkdir(parents=True)
    source = root / "cnn_pipeline" / "source.py"
    source.write_text("# frozen fixture\n")
    names = [f"class_{i}" for i in range(10)]
    checkpoint = root / "cnn_pipeline/outputs/frozen/insects/best.pt"
    mean, std = [0.4, 0.5, 0.2], [0.2, 0.2, 0.2]
    torch.save({"model_name": "CompactCNNV3_48DeepPoolRefine", "seed": 123,
                "best_epoch": 57, "training_config": {"model_version": inspector.MODEL},
                "image_size": [48, 48], "input_channels": 3,
                "class_names": names, "mean": mean, "std": std}, checkpoint)
    cp_hash = sha256(checkpoint)
    monkeypatch.setattr(inspector, "CHECKPOINT_SHA256", cp_hash)
    calibration = root / "cnn_pipeline/outputs/calibration/selection_manifest.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_bytes(json_bytes({"class_names": names}))
    pre = {"resize": [48, 48], "color": "RGB", "layout": "NCHW",
           "random_augmentation": False, "mean": mean, "std": std,
           "interpolation": "bilinear", "antialias": True,
           "dtype": "float32", "to_tensor_range": [0, 1]}
    scales = {"input": 0.25}
    rows, weights = [], {}
    previous = "input"
    keys = ("features.1", "features.4", "features.7", "features.9",
            "features.12", "classifier.2", "classifier.3")
    for (name, shape, relu, pool), output in zip(inspector.LAYERS, keys):
        scales[output] = 0.5
        rows.append({"name": name, "kind": "conv" if len(shape) == 4 else "linear",
                     "shape": list(shape), "relu": relu, "pool_after": pool,
                     "input_key": previous, "output_key": output,
                     "bias_q": [0] * shape[0], "M0": [65536] * shape[0],
                     "n": [1] * shape[0], "s_x": scales[previous], "s_y": 0.5,
                     "s_w": [0.125] * shape[0]})
        weights[name + ".weight"] = torch.zeros(shape, dtype=torch.int8)
        previous = output
    q = {"model_version": inspector.MODEL, "policy": POLICY,
         "scale_transfer": "Pool/Flatten preserve scale and zero point; CHW flatten",
         "arithmetic": "INT32 wrap; signed64 half-up; requant clamp [0,127] or [-128,127]",
         "checkpoint": {"path": str(checkpoint.relative_to(root)), "sha256": cp_hash, "epoch": 57},
         "input_sha256": {str(checkpoint): cp_hash},
         "source_sha256": {source.name: sha256(source)},
         "calibration": {"source_manifest": str(calibration.relative_to(root)),
                         "sha256": sha256(calibration), "preprocessing": pre},
         "activation_scales": scales, "layers": rows}
    (ptq / "statistics.json").write_bytes(json_bytes({}))
    (ptq / "validation_metrics.json").write_bytes(json_bytes({"class_names": names}))
    (ptq / "calibration_selection_manifest.json").write_bytes(json_bytes({"class_names": names}))
    torch.save(weights, ptq / "weights_int8.pt")

    def save(qvalue=q, wvalue=None):
        (ptq / "qparams.json").write_bytes(json_bytes(qvalue))
        if wvalue is not None:
            torch.save(wvalue, ptq / "weights_int8.pt")
        hashes = {name: sha256(ptq / name) for name in inspector.PAYLOADS}
        (ptq / "artifact_manifest.json").write_bytes(json_bytes({
            "model_version": inspector.MODEL, "checkpoint_sha256": cp_hash,
            "files": hashes}))

    save()
    # Existing synthetic topology/layout tests intentionally vary qparams and
    # weights independently. Their local trust anchor tracks those mutations;
    # dedicated real-artifact tests exercise the immutable production anchor.
    def synthetic_trust():
        current = json.loads((ptq / "qparams.json").read_text())
        manifest = json.loads((ptq / "artifact_manifest.json").read_text())
        return {"model_version": inspector.MODEL, "checkpoint_sha256": cp_hash,
                "payload_sha256": manifest["files"],
                "source_sha256": current["source_sha256"],
                "input_sha256": {inspector.provenance_key(k): v
                                 for k, v in current["input_sha256"].items()},
                "class_names": names,
                "calibration_manifest_sha256": current["calibration"]["sha256"]}
    monkeypatch.setattr(inspector, "trusted_identity", synthetic_trust)
    monkeypatch.setattr(inspector, "validate_semantics", lambda *args: None)
    return root, ptq, q, weights, save


def test_valid_metadata_and_repeatability(artifacts):
    root, ptq, *_ = artifacts
    first = inspector.inspect(ptq, source_root=root)
    assert first == inspector.inspect(ptq, source_root=root)
    assert [row["K"] for row in first["layers"]] == [27, 144, 216, 288, 288, 288, 64]
    assert len(first["classes"]) == 10


@pytest.mark.parametrize("change, expected", [
    (lambda q: q["layers"][0].update(shape=[16, 3, 1, 1]), "topology"),
    (lambda q: q["layers"][0].pop("bias_q"), "bias_q"),
    (lambda q: q["layers"][0]["bias_q"].__setitem__(0, 1 << 31), "bias_q"),
    (lambda q: q["layers"][0]["M0"].__setitem__(0, 65535), "M0"),
    (lambda q: q["layers"][0]["n"].__setitem__(0, 64), "invalid n"),
    (lambda q: q["layers"][0]["s_w"].__setitem__(0, 0), "positive scale"),
])
def test_bad_metadata(artifacts, change, expected):
    root, ptq, q, _, save = artifacts
    altered = copy.deepcopy(q)
    change(altered)
    save(altered)
    with pytest.raises(ValueError, match=expected):
        inspector.inspect(ptq, source_root=root)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16])
def test_bad_weight_dtype(artifacts, dtype):
    root, ptq, q, weights, save = artifacts
    changed = dict(weights)
    changed["features.0.weight"] = weights["features.0.weight"].to(dtype)
    save(q, changed)
    with pytest.raises(ValueError, match="weight dtype/shape"):
        inspector.inspect(ptq, source_root=root)


def test_missing_weight(artifacts):
    root, ptq, q, weights, save = artifacts
    changed = dict(weights)
    changed.pop("features.0.weight")
    save(q, changed)
    with pytest.raises(ValueError, match="weight tensor names"):
        inspector.inspect(ptq, source_root=root)


def test_provenance_hash_mismatch(artifacts):
    root, ptq, *_ = artifacts
    (ptq / "statistics.json").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        inspector.inspect(ptq, source_root=root)


def test_relocated_absolute_input_provenance(artifacts):
    root, ptq, q, _, save = artifacts
    altered = copy.deepcopy(q)
    old_path, digest = next(iter(altered["input_sha256"].items()))
    relocated = "/obsolete/repository/cnn_pipeline/" + Path(old_path).relative_to(root / "cnn_pipeline").as_posix()
    altered["input_sha256"] = {relocated: digest}
    save(altered)
    assert inspector.inspect(ptq, source_root=root)["checkpoint_sha256"] == digest
    altered["input_sha256"] = {relocated: "0" * 64, old_path: digest}
    save(altered)
    with pytest.raises(ValueError, match="input provenance set mismatch"):
        inspector.inspect(ptq, source_root=root)
