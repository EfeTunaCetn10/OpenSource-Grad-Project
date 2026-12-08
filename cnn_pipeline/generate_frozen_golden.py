"""Compare three frozen validation samples against independent PTQ integer forward."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.datasets.folder import pil_loader

import experimental_v3_48_deep_ptq as oracle
from calibration import sha256
from data import build_insect_eval_transform
from frozen_ptq_to_netprog import convert
from inspect_frozen_artifacts import LAYERS, inspect, require
from frozen_output_safety import preflight, protected_paths, publish_bytes, remove_success_manifest
from quantization import quantize_int8
import netprog  # frozen_ptq_to_netprog adds the existing FPGA model directory


NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2")
POOL_SHAPES = {"conv1": (16, 24, 24), "conv2": (24, 12, 12),
               "conv4": (32, 6, 6), "conv5": (32, 3, 3)}


def select_samples(samples: list[dict]) -> list[dict]:
    require(len(samples) >= 3, "validation split needs at least three samples")
    return [samples[i] for i in (0, len(samples) // 2, len(samples) - 1)]


def normalize(data, *, channels: int, linear: bool) -> torch.Tensor:
    """Netprog HWC nested lists to canonical CHW or C vector, signed INT8."""
    tensor = torch.tensor(data, dtype=torch.int64)
    if linear:
        require(tuple(tensor.shape) == (1, 1, channels), "FC output shape mismatch")
        tensor = tensor[0, 0]
    else:
        require(tensor.ndim == 3 and tensor.shape[2] == channels,
                "convolution output shape mismatch")
        tensor = tensor.permute(2, 0, 1).contiguous()
    require(bool(((tensor >= -128) & (tensor <= 127)).all()), "output outside INT8")
    return tensor.to(torch.int8)


def compare_layer(name: str, canonical: torch.Tensor, deployed: torch.Tensor) -> dict:
    require(canonical.dtype == torch.int8 and deployed.dtype == torch.int8,
            f"{name}: output dtype mismatch")
    require(tuple(canonical.shape) == tuple(deployed.shape), f"{name}: shape mismatch")
    require(bool(((canonical >= -128) & (canonical <= 127)).all()),
            f"{name}: canonical output outside INT8")
    difference = (canonical.to(torch.int16) - deployed.to(torch.int16)).abs()
    mismatch = difference != 0
    count = int(mismatch.sum())
    first = mismatch.nonzero()[0].tolist() if count else None
    return {"layer": name, "shape": list(canonical.shape), "dtype": "int8",
            "mismatches": count, "max_abs_error": int(difference.max()), "first_mismatch": first}


def capture_oracle(image: torch.Tensor, prepared: dict) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    outputs = []
    pooled = []
    original = oracle.requant_tensor
    original_mac = oracle.integer_mac
    calls = 0

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        outputs.append(result[0].detach().to(torch.int64).cpu()[0].clone())
        return result

    def capture_mac(x, weights):
        nonlocal calls
        if calls in (1, 2, 4, 5):
            value = x[0].detach().to(torch.int64).cpu().clone()
            if calls == 5:
                value = value.reshape(32, 3, 3)
            pooled.append(value)
        calls += 1
        return original_mac(x, weights)

    with patch.object(oracle, "requant_tensor", capture), patch.object(
            oracle, "integer_mac", capture_mac), torch.inference_mode():
        logits, _ = oracle.integer_forward(image.unsqueeze(0), prepared)
    return logits[0].to(torch.int64).cpu(), outputs, pooled


def capture_netprog(packed: dict, quantized_chw: torch.Tensor) -> tuple[list[int], list, list]:
    outputs = []
    pooled = []
    original = netprog.requant_layer
    original_pool = netprog.pool2x2

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        outputs.append(result)
        return result

    def capture_pool(x):
        result = original_pool(x)
        pooled.append(result)
        return result

    hwc = quantized_chw.permute(1, 2, 0).tolist()
    # ML and FPGA both have a requant_ref.py; bind the FPGA reference by file.
    ref_path = Path(netprog.__file__).with_name("requant_ref.py")
    spec = importlib.util.spec_from_file_location("stage2_fpga_requant_ref", ref_path)
    require(spec is not None and spec.loader is not None, "FPGA requant reference unavailable")
    fpga_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fpga_ref)
    import v3_ref
    with patch.object(netprog, "requant_layer", capture), patch.object(
            netprog, "pool2x2", capture_pool), patch.object(
            v3_ref, "requant_ref", fpga_ref.requant_ref):
        logits = netprog.forward(packed, hwc)
    return logits, outputs, pooled


def run(artifact_root: Path, source_root: Path, output_dir: Path) -> dict:
    artifact_root, source_root, output_dir = map(Path, (artifact_root, source_root, output_dir))
    frozen_dir = artifact_root.resolve().parent
    require(frozen_dir not in output_dir.resolve().parents and output_dir.resolve() != frozen_dir,
            "output must be outside frozen source directory")
    checked = inspect(artifact_root, source_root=source_root)
    q = json.loads((artifact_root / "qparams.json").read_text())
    report = json.loads((artifact_root / "validation_metrics.json").read_text())
    require(report.get("split") == "val" and report.get("class_names") == checked["classes"],
            "validation split/class mismatch")
    samples = select_samples(report["samples"])
    sample_paths = [(source_root / sample["path"]).resolve() for sample in samples]
    protected = protected_paths(artifact_root, checked, source_root, extra=sample_paths)
    destinations = [output_dir / f"sample_{i}.json" for i in range(3)] + [output_dir / "manifest.json"]
    preflight(destinations, protected)
    protected_before = {str(p.resolve()): sha256(p) for p in protected}
    weights = torch.load(artifact_root / "weights_int8.pt", map_location="cpu", weights_only=True)
    prepared = {"activation_scales": q["activation_scales"],
                "layers": [{**row, "weights": weights[row["name"] + ".weight"]}
                           for row in q["layers"]]}
    packed = netprog.pack_model(convert(artifact_root, source_root=source_root))
    before = {name: sha256(artifact_root / name) for name in
              ("qparams.json", "weights_int8.pt", "artifact_manifest.json")}
    records = []
    transform = build_insect_eval_transform(checked["preprocessing"]["mean"],
                                            checked["preprocessing"]["std"], image_size=48)
    for sample in samples:
        image_path = (source_root / sample["path"]).resolve()
        require(image_path.is_relative_to((source_root / "cnn_pipeline/data/insects/val").resolve()),
                "sample outside validation directory")
        require(sha256(image_path) == sample["sha256"] and
                0 <= sample["label"] < len(checked["classes"]), "sample identity mismatch")
        image = transform(pil_loader(image_path))
        quantized = quantize_int8(image, q["activation_scales"]["input"])
        input_bytes = bytes((int(v) & 255) for v in quantized.flatten().tolist())
        canonical_logits, canonical, canonical_pool = capture_oracle(image, prepared)
        deployed_logits, deployed, deployed_pool = capture_netprog(packed, quantized)
        require(len(canonical) == len(deployed) == 7
                and len(canonical_pool) == len(deployed_pool) == 4,
                "layer/pooling trace count mismatch")
        comparisons = []
        post_outputs = {}
        pool_index = 0
        for index, ((_, shape, _, _), name) in enumerate(zip(LAYERS, NAMES, strict=True)):
            ref = canonical[index]
            if len(shape) == 2:
                ref = ref.reshape(-1)
            got = normalize(deployed[index], channels=shape[0], linear=len(shape) == 2)
            require(bool(((ref >= -128) & (ref <= 127)).all()),
                    f"{name}: canonical output outside INT8")
            result = compare_layer(name, ref.to(torch.int8), got)
            comparisons.append(result)
            if result["mismatches"]:
                raise ValueError(f"{sample['path']} {name}: {result['mismatches']} mismatches, "
                                 f"max error {result['max_abs_error']}, first {result['first_mismatch']}")
            if name in POOL_SHAPES:
                post = canonical_pool[pool_index]
                require(tuple(post.shape) == POOL_SHAPES[name], f"{name}: oracle pool shape mismatch")
                require(bool(((post >= -128) & (post <= 127)).all()),
                        f"{name}: oracle pool outside INT8")
                actual = normalize(deployed_pool[pool_index], channels=shape[0], linear=False)
                pooled_result = compare_layer(name + ".post_pool", post.to(torch.int8), actual)
                comparisons.append(pooled_result)
                if pooled_result["mismatches"]:
                    raise ValueError(f"{sample['path']} {name}.post_pool: "
                                     f"{pooled_result['mismatches']} mismatches, "
                                     f"max error {pooled_result['max_abs_error']}, "
                                     f"first {pooled_result['first_mismatch']}")
                post_outputs[name] = post.flatten().tolist()
                pool_index += 1
            else:
                post_outputs[name] = ref.flatten().tolist()
        require(canonical_logits.tolist() == deployed_logits == canonical[-1].reshape(-1).tolist(),
                "signed FC2 logits mismatch")
        argmax = int(canonical_logits.argmax())
        require(argmax == max(range(10), key=lambda i: (deployed_logits[i], -i)),
                "argmax mismatch")
        records.append({"path": sample["path"], "label": sample["label"],
                        "class": checked["classes"][sample["label"]],
                        "image_sha256": sample["sha256"],
                        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
                        "input_chw_int8": quantized.flatten().tolist(),
                        "outputs_chw_int8": post_outputs,
                        "prepool_outputs_chw_int8": {name: canonical[i].flatten().tolist()
                                                      for i, name in enumerate(NAMES)
                                                      if name in POOL_SHAPES},
                        "logits": deployed_logits, "argmax": argmax,
                        "comparison": comparisons})
    require(before == {name: sha256(artifact_root / name) for name in before},
            "frozen source changed")
    compact = []
    payloads = []
    for index, record in enumerate(records):
        payload = {key: value for key, value in record.items()
                   if key in ("path", "label", "class", "image_sha256", "input_sha256",
                              "input_chw_int8", "outputs_chw_int8", "prepool_outputs_chw_int8",
                              "logits", "argmax")}
        payloads.append((json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode())
        compact.append({key: value for key, value in record.items()
                        if key not in ("input_chw_int8", "outputs_chw_int8",
                                       "prepool_outputs_chw_int8")})
    manifest = {"model": checked["model"], "checkpoint_sha256": checked["checkpoint_sha256"],
                "artifact_hashes": checked["artifact_hashes"], "samples": compact}
    payloads.append((json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode())
    preflight(destinations, protected)
    require(protected_before == {str(p.resolve()): sha256(p) for p in protected},
            "protected input changed before publication")
    # An interrupted regeneration must not leave an old success manifest beside
    # partially replaced samples. The manifest is published last.
    remove_success_manifest(destinations[-1])
    for path, payload in zip(destinations, payloads, strict=True):
        publish_bytes(path, payload)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = run(args.artifact_root, args.source_root, args.output_dir)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"INVALID golden comparison: {exc}\n")
    print(f"PASS {len(manifest['samples'])} images x 7 layers -> {args.output_dir}")


if __name__ == "__main__":
    main()
