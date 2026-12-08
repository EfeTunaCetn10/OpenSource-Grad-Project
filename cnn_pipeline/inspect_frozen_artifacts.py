"""Read-only inspection of the frozen seed123 v3-48 PTQ artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from calibration import load_checkpoint, sha256
from quantization import POLICY, quantize_int8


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
ACTIVATION_SHAPES = {
    "input": ["N", 3, 48, 48], "features.1": ["N", 16, 48, 48],
    "features.4": ["N", 24, 24, 24], "features.7": ["N", 32, 12, 12],
    "features.9": ["N", 32, 12, 12], "features.12": ["N", 32, 6, 6],
    "classifier.2": ["N", 64], "classifier.3": ["N", 10],
}
PAYLOADS = ("qparams.json", "weights_int8.pt", "statistics.json",
            "validation_metrics.json", "calibration_selection_manifest.json")
TRUST_PATH = Path(__file__).with_name("frozen_seed123_identity.json")


def trusted_identity():
    """Version-controlled audit anchor, independent of the adjacent PTQ manifest."""
    return json.loads(TRUST_PATH.read_text())


def provenance_key(name):
    parts = Path(name).parts
    require("cnn_pipeline" in parts, "input provenance outside cnn_pipeline")
    return "/".join(parts[parts.index("cnn_pipeline"):])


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
    trust = trusted_identity()
    require(q.get("model_version") == MODEL and m.get("model_version") == MODEL,
            "model identity mismatch")
    require(trust["model_version"] == MODEL and trust["checkpoint_sha256"] == CHECKPOINT_SHA256,
            "trusted identity mismatch")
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
    require(files == trust["payload_sha256"], "trusted payload identity mismatch")
    for name in PAYLOADS:
        path = qpath if name == "qparams.json" else wpath if name == "weights_int8.pt" else artifact_root / name
        check_hash(path, files[name], name)
    check_hash(cpath, CHECKPOINT_SHA256, "checkpoint")
    inputs = q.get("input_sha256")
    require(isinstance(inputs, dict) and inputs, "missing input provenance")
    require(len(inputs) == len(trust["input_sha256"])
            and {provenance_key(k): v for k, v in inputs.items()} == trust["input_sha256"],
            "input provenance set mismatch")
    require(CHECKPOINT_SHA256 in inputs.values(), "checkpoint missing from input provenance")
    for name, digest in inputs.items():
        path = Path(name)
        if path.is_absolute() and not path.exists() and "cnn_pipeline" in path.parts:
            # Frozen provenance may retain the repository's previous absolute root.
            path = source_root.joinpath(*path.parts[path.parts.index("cnn_pipeline"):])
        check_hash(path if path.is_absolute() else source_root / path, digest, "input provenance")
    sources = q.get("source_sha256")
    require(isinstance(sources, dict) and sources, "missing source provenance")
    require(sources == trust["source_sha256"], "source provenance set mismatch")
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
    require(classes == trust["class_names"], "trusted class order mismatch")
    validation = json.loads((artifact_root / "validation_metrics.json").read_text())
    selection = json.loads((artifact_root / "calibration_selection_manifest.json").read_text())
    require(validation.get("class_names") == classes and selection.get("class_names") == classes,
            "class order mismatch")
    calibration = q.get("calibration", {})
    source_manifest = source_root / calibration.get("source_manifest", "")
    check_hash(source_manifest, calibration.get("sha256"), "calibration manifest")
    require(calibration.get("sha256") == trust["calibration_manifest_sha256"],
            "trusted calibration identity mismatch")
    pre = calibration.get("preprocessing", {})
    require(pre.get("resize") == [48, 48] and pre.get("color") == "RGB"
            and pre.get("layout") == "NCHW" and pre.get("random_augmentation") is False
            and pre.get("interpolation") == "bilinear" and pre.get("antialias") is True
            and pre.get("dtype") == "float32" and pre.get("to_tensor_range") == [0, 1]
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
    previous = "input"
    for row, (name, shape, relu, pool) in zip(rows, LAYERS):
        output_key = {"features.0": "features.1", "features.3": "features.4",
                      "features.6": "features.7", "features.8": "features.9",
                      "features.11": "features.12", "classifier.1": "classifier.2",
                      "classifier.3": "classifier.3"}[name]
        require(row.get("name") == name and row.get("shape") == list(shape)
                and row.get("kind") == ("conv" if len(shape) == 4 else "linear")
                and row.get("relu") is relu and row.get("pool_after") is pool
                and row.get("input_key") == previous and row.get("output_key") == output_key,
                f"{name}: layer topology mismatch")
        previous = output_key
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
    validate_semantics(artifact_root, q, cp, tensors, scales)
    return {"model": MODEL, "checkpoint_sha256": CHECKPOINT_SHA256,
            "artifact_hashes": {name: files[name] for name in PAYLOADS},
            "checkpoint": str(cpath), "artifact_root": str(artifact_root),
            "preprocessing": pre, "classes": classes, "layers": summary}


def validate_semantics(artifact_root, q, cp, tensors, scales):
    rows = q["layers"]
    statistics = json.loads((artifact_root / "statistics.json").read_text())
    require(isinstance(statistics, dict) and set(statistics) == {"activations", "weights"}
            and isinstance(statistics["activations"], dict)
            and isinstance(statistics["weights"], dict), "statistics schema mismatch")
    require(set(statistics["weights"]) == {name for name, *_ in LAYERS},
            "statistics weight set mismatch")
    require(set(statistics["activations"]) == set(scales),
            "statistics activation set mismatch")
    require(set(scales) == set(ACTIVATION_SHAPES), "activation scale set mismatch")
    for key, scale in scales.items():
        stat = statistics["activations"][key]
        require(isinstance(stat, dict) and stat.get("dtype") == "float32"
                and stat.get("granularity") == "per_tensor"
                and stat.get("samples") == 1000 and type(stat.get("elements")) is int
                and stat.get("tensor_shape") == ACTIVATION_SHAPES[key]
                and stat["elements"] == 1000 * math.prod(ACTIVATION_SHAPES[key][1:])
                and type(stat.get("updates")) is int and stat["updates"] > 0,
                f"{key}: invalid activation statistics")
        for field in ("min", "max", "absmax"):
            require(type(stat.get(field)) in (int, float) and math.isfinite(stat[field]),
                    f"{key}: invalid {field} statistics")
        require(stat["min"] <= stat["max"]
                and stat["absmax"] == max(abs(stat["min"]), abs(stat["max"]))
                and scale == stat["absmax"] / 127,
                f"{key}: activation scale/statistics mismatch")
        require(type(stat.get("zero_range")) is bool
                and stat["zero_range"] == (stat["min"] == stat["max"])
                and type(stat.get("all_zero")) is bool
                and stat["all_zero"] == (stat["min"] == stat["max"] == 0)
                and type(stat.get("negative_elements")) is int
                and 0 <= stat["negative_elements"] <= stat["elements"],
                f"{key}: invalid activation statistics flags")
    for row, (name, shape, relu, pool) in zip(rows, LAYERS):
        diagnostic = row.get("requant_diagnostic")
        require(isinstance(diagnostic, dict)
                and diagnostic.get("M0") == row["M0"]
                and diagnostic.get("n") == row["n"]
                and isinstance(diagnostic.get("channels"), list)
                and len(diagnostic["channels"]) == shape[0],
                f"{name}: requant diagnostic mismatch")
        weight_stat = statistics["weights"][name]
        require(isinstance(weight_stat, dict) and weight_stat.get("tensor_shape") == list(shape),
                f"{name}: weight statistics shape mismatch")
        require(weight_stat.get("dtype") == "float32"
                and weight_stat.get("granularity") == "per_output_channel"
                and weight_stat.get("channel_axis") == 0,
                f"{name}: invalid weight statistics policy")
        fp_weight = cp["model_state"][name + ".weight"]
        fp_bias = cp["model_state"][name + ".bias"]
        require(tuple(fp_weight.shape) == shape and tuple(fp_bias.shape) == (shape[0],),
                f"{name}: checkpoint tensor shape mismatch")
        for field in ("min", "max", "absmax", "bias_fp32"):
            values = weight_stat.get(field)
            require(isinstance(values, list) and len(values) == shape[0]
                    and all(type(v) in (int, float) and math.isfinite(v) for v in values),
                    f"{name}: invalid {field} statistics")
        require(isinstance(weight_stat.get("zero_range_channels"), list)
                and isinstance(weight_stat.get("all_zero_channels"), list)
                and all(type(v) is int and 0 <= v < shape[0]
                        for v in weight_stat["zero_range_channels"] +
                        weight_stat["all_zero_channels"]),
                f"{name}: invalid weight statistics flags")
        zero_range_channels = []
        all_zero_channels = []
        for channel in range(shape[0]):
            flat = fp_weight[channel].flatten()
            low, high = float(flat.min()), float(flat.max())
            require(weight_stat["min"][channel] == low
                    and weight_stat["max"][channel] == high
                    and weight_stat["absmax"][channel] == max(abs(low), abs(high))
                    and weight_stat["bias_fp32"][channel] == float(fp_bias[channel]),
                    f"{name}: statistics/checkpoint mismatch")
            if low == high:
                zero_range_channels.append(channel)
            if low == high == 0:
                all_zero_channels.append(channel)
        require(weight_stat["zero_range_channels"] == zero_range_channels
                and weight_stat["all_zero_channels"] == all_zero_channels,
                f"{name}: weight statistics flags mismatch")
        require(torch.equal(quantize_int8(fp_weight, row["s_w"], axis=0),
                            tensors[name + ".weight"]),
                f"{name}: quantized weight/checkpoint mismatch")
        for channel, sw in enumerate(row["s_w"]):
            require(sw == weight_stat["absmax"][channel] / 127,
                    f"{name}: weight scale/statistics mismatch")
            multiplier = row["s_x"] * sw / row["s_y"]
            diag = diagnostic["channels"][channel]
            require(isinstance(diag, dict) and diag.get("channel") == channel
                    and diag.get("M") == multiplier
                    and diag.get("M0") == row["M0"][channel]
                    and diag.get("n") == row["n"][channel],
                    f"{name}: requant diagnostic channel mismatch")
            candidates = []
            for shift in range(1, 50):
                scaled = math.ldexp(multiplier, shift)
                if not math.isfinite(scaled):
                    continue
                floor = math.floor(scaled)
                m0 = floor + int(scaled - floor >= .5)
                if 65536 <= m0 <= 131071:
                    candidates.append((abs(math.ldexp(m0, -shift) - multiplier), shift, m0))
            require(candidates and (row["n"][channel], row["M0"][channel]) ==
                    (min(candidates)[1], min(candidates)[2]),
                    f"{name}: requant scale linkage mismatch")
            bias = cp["model_state"][name + ".bias"][channel].item()
            scaled_bias = bias / (row["s_x"] * sw)
            floor = math.floor(scaled_bias)
            require(row["bias_q"][channel] == floor + int(scaled_bias - floor >= .5),
                    f"{name}: bias scale linkage mismatch")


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
