"""Read-only inspection of the frozen seed123 v3-48 PTQ artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from calibration import load_checkpoint, sha256
from quantization import POLICY


MODEL = "v3_48_deep_pool_refine"
CHECKPOINT_SHA256 = "660903e3d514893f7891be493a5ea9df0163eab94a5c7c07fe1ff79ba165a8ee"
LAYERS = (
    ("features.0", (16, 3, 3, 3), True, True),
    ("features.3", (24, 16, 3, 3), True, True),
    ("features.6", (32, 24, 3, 3), True, False),
    ("features.8", (32, 32, 3, 3), True, True),
    ("features.11", (32, 32, 3, 3), True, True),
    ("classifier.1", (64, 288), True, False),
    ("classifier.3", (10, 64), False, False),
)
PAYLOADS = ("qparams.json", "weights_int8.pt", "statistics.json",
            "validation_metrics.json", "calibration_selection_manifest.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            f"{label}: expected finite positive scale")


def check_hash(path, expected, label):
    require(isinstance(expected, str) and len(expected) == 64, f"{label}: missing SHA-256")
    require(sha256(path) == expected, f"{label}: hash mismatch: {path}")


def find_source_root(artifact_root):
    for parent in (artifact_root, *artifact_root.parents):
        if (parent / "cnn_pipeline").is_dir():
            return parent
    raise ValueError("Cannot infer source root; pass --source-root")


def inspect(artifact_root, *, source_root=None, qparams=None, weights=None,
            manifest=None, checkpoint=None):
    artifact_root = Path(artifact_root)
    source_root = Path(source_root) if source_root is not None else find_source_root(artifact_root)
    qpath = Path(qparams) if qparams is not None else artifact_root / "qparams.json"
    wpath = Path(weights) if weights is not None else artifact_root / "weights_int8.pt"
    mpath = Path(manifest) if manifest is not None else artifact_root / "artifact_manifest.json"
    q = json.loads(qpath.read_text())
    m = json.loads(mpath.read_text())
    require(q.get("model_version") == MODEL and m.get("model_version") == MODEL,
            "model identity mismatch")
    require(q.get("policy") == POLICY, "quantization policy mismatch")
    require(q.get("scale_transfer") == "Pool/Flatten preserve scale and zero point; CHW flatten",
            "canonical layout/scale transfer mismatch")
    require(q.get("arithmetic") == "INT32 wrap; signed64 half-up; requant clamp [0,127] or [-128,127]",
            "arithmetic contract mismatch")
    require(m.get("checkpoint_sha256") == CHECKPOINT_SHA256, "manifest checkpoint mismatch")
    cp_info = q.get("checkpoint", {})
    require(cp_info.get("sha256") == CHECKPOINT_SHA256 and cp_info.get("epoch") == 57,
            "frozen checkpoint identity mismatch")
    cpath = Path(checkpoint) if checkpoint is not None else source_root / cp_info["path"]

    files = m.get("files", {})
    require(set(files) == set(PAYLOADS), "artifact manifest payload set mismatch")
    for name in PAYLOADS:
        path = qpath if name == "qparams.json" else wpath if name == "weights_int8.pt" else artifact_root / name
        check_hash(path, files[name], name)
    check_hash(cpath, CHECKPOINT_SHA256, "checkpoint")
    inputs = q.get("input_sha256")
    require(isinstance(inputs, dict) and inputs, "missing input provenance")
    require(CHECKPOINT_SHA256 in inputs.values(), "checkpoint missing from input provenance")
    for name, digest in inputs.items():
        path = Path(name)
        if path.is_absolute() and not path.exists() and "cnn_pipeline" in path.parts:
            # Frozen provenance may retain the repository's previous absolute root.
            path = source_root.joinpath(*path.parts[path.parts.index("cnn_pipeline"):])
        check_hash(path if path.is_absolute() else source_root / path, digest, "input provenance")
    sources = q.get("source_sha256")
    require(isinstance(sources, dict) and sources, "missing source provenance")
    for name, digest in sources.items():
        require(Path(name).name == name, "source provenance path must be a filename")
        check_hash(source_root / "cnn_pipeline" / name, digest, "source provenance")

    cp, cp_digest = load_checkpoint(cpath)
    require(cp_digest == CHECKPOINT_SHA256 and cp.get("model_name") == "CompactCNNV3_48DeepPoolRefine"
            and cp.get("seed") == 123 and cp.get("best_epoch") == 57
            and cp.get("training_config", {}).get("model_version") == MODEL
            and cp.get("image_size") == [48, 48] and cp.get("input_channels") == 3,
            "checkpoint metadata mismatch")
    classes = cp.get("class_names")
    require(isinstance(classes, list) and len(classes) == 10
            and len(set(classes)) == 10 and all(isinstance(c, str) and c for c in classes),
            "invalid class mapping")
    validation = json.loads((artifact_root / "validation_metrics.json").read_text())
    selection = json.loads((artifact_root / "calibration_selection_manifest.json").read_text())
    require(validation.get("class_names") == classes and selection.get("class_names") == classes,
            "class order mismatch")
    calibration = q.get("calibration", {})
    source_manifest = source_root / calibration.get("source_manifest", "")
    check_hash(source_manifest, calibration.get("sha256"), "calibration manifest")
    pre = calibration.get("preprocessing", {})
    require(pre.get("resize") == [48, 48] and pre.get("color") == "RGB"
            and pre.get("layout") == "NCHW" and pre.get("random_augmentation") is False
            and pre.get("mean") == cp.get("mean") and pre.get("std") == cp.get("std"),
            "preprocessing mismatch")
    for key in ("mean", "std"):
        require(isinstance(pre.get(key), list) and len(pre[key]) == 3, f"invalid {key}")
        for value in pre[key]:
            require(type(value) in (int, float) and math.isfinite(value), f"non-finite {key}")
            if key == "std": positive(value, "std")
    require(q.get("policy", {}).get("symmetric") is True
            and q["policy"].get("zero_point") == 0
            and q["policy"].get("qmin") == -127 and q["policy"].get("qmax") == 127,
            "frozen symmetric quantization mismatch")

    scales = q.get("activation_scales", {})
    require(isinstance(scales, dict) and scales, "missing activation scales")
    for name, value in scales.items(): positive(value, f"activation {name}")
    rows = q.get("layers")
    require(isinstance(rows, list) and len(rows) == len(LAYERS), "layer count mismatch")
    tensors = torch.load(wpath, map_location="cpu", weights_only=True)
    require(isinstance(tensors, dict)
            and set(tensors) == {name + ".weight" for name, *_ in LAYERS},
            "weight tensor names mismatch")
    summary = []
    for row, (name, shape, relu, pool) in zip(rows, LAYERS):
        require(row.get("name") == name and row.get("shape") == list(shape)
                and row.get("kind") == ("conv" if len(shape) == 4 else "linear")
                and row.get("relu") is relu and row.get("pool_after") is pool,
                f"{name}: layer topology mismatch")
        tensor = tensors[name + ".weight"]
        require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.int8
                and tuple(tensor.shape) == shape, f"{name}: weight dtype/shape mismatch")
        require(bool(((tensor >= -127) & (tensor <= 127)).all()), f"{name}: weight range mismatch")
        count = shape[0]
        for field, low, high in (("bias_q", -(1 << 31), (1 << 31) - 1),
                                 ("M0", 65536, 131071), ("n", 0, 63)):
            values = row.get(field)
            require(isinstance(values, list) and len(values) == count
                    and all(type(v) is int and low <= v <= high for v in values),
                    f"{name}: invalid {field}")
        require(isinstance(row.get("s_w"), list) and len(row["s_w"]) == count,
                f"{name}: invalid weight scales")
        for value in row["s_w"]: positive(value, f"{name} weight")
        for key in ("s_x", "s_y"):
            positive(row.get(key), f"{name} {key}")
            require(scales.get(row["input_key" if key == "s_x" else "output_key"]) == row[key],
                    f"{name}: activation scale linkage mismatch")
        summary.append({"name": name, "shape": list(shape), "K": math.prod(shape[1:]),
                        "weight_dtype": "int8", "bias_min": min(row["bias_q"]),
                        "bias_max": max(row["bias_q"]), "M0_min": min(row["M0"]),
                        "M0_max": max(row["M0"]), "n_min": min(row["n"]),
                        "n_max": max(row["n"]), "relu": relu, "pool": pool})
    return {"model": MODEL, "checkpoint_sha256": CHECKPOINT_SHA256,
            "artifact_hashes": {name: files[name] for name in PAYLOADS},
            "checkpoint": str(cpath), "artifact_root": str(artifact_root),
            "preprocessing": pre, "classes": classes, "layers": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    for name in ("qparams", "weights", "manifest", "checkpoint"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    try:
        result = inspect(args.artifact_root, source_root=args.source_root,
                         qparams=args.qparams, weights=args.weights,
                         manifest=args.manifest, checkpoint=args.checkpoint)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"INVALID frozen artifacts: {exc}\n")
    print(f"PASS {result['model']} checkpoint={result['checkpoint_sha256']}")
    for row in result["layers"]:
        print(f"{row['name']:14} {str(row['shape']):21} K={row['K']:3} "
              f"bias=[{row['bias_min']},{row['bias_max']}] "
              f"M0=[{row['M0_min']},{row['M0_max']}] n=[{row['n_min']},{row['n_max']}] "
              f"relu={int(row['relu'])} pool={int(row['pool'])}")
    print("classes:", ", ".join(result["classes"]))


if __name__ == "__main__":
    main()
