"""Convert validated frozen seed123 PTQ parameters to netprog model JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from inspect_frozen_artifacts import LAYERS, inspect, require, find_source_root
from calibration import sha256
from frozen_output_safety import preflight, protected_paths, publish_bytes

MODEL_DIR = Path(__file__).resolve().parents[1] / "fpga" / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))
from netprog import load_model  # noqa: E402


def convert(artifact_root: Path, *, source_root: Path | None = None) -> dict:
    """Validate provenance and produce the unpadded, canonical netprog input schema."""
    artifact_root = Path(artifact_root)
    checked = inspect(artifact_root, source_root=source_root)
    q = json.loads((artifact_root / "qparams.json").read_text(encoding="utf-8"))
    weights = torch.load(artifact_root / "weights_int8.pt", map_location="cpu",
                         weights_only=True)
    names = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2")
    layers = []
    for (source_name, shape, relu, pool), target_name, params in zip(
            LAYERS, names, q["layers"], strict=True):
        weight = weights[source_name + ".weight"]
        if target_name == "fc1":
            # Source is [OC, C, H, W] flattened CHW; netprog consumes HWC.
            weight = weight.reshape(64, 32, 3, 3).permute(0, 2, 3, 1).reshape(64, 288)
        else:
            weight = weight.reshape(shape[0], -1)
        layer = {
            "name": target_name, "kind": "conv" if len(shape) == 4 else "fc",
            "c_in": shape[1], "c_out": shape[0],
            "kh": shape[2] if len(shape) == 4 else 1,
            "kw": shape[3] if len(shape) == 4 else 1,
            "pad": 1 if len(shape) == 4 else 0, "pool": pool,
            "weights": weight.tolist(), "bias_q": params["bias_q"],
            "m0": params["M0"], "n": params["n"],
            "relu": [int(relu)] * shape[0],
        }
        layers.append(layer)
    model = {"name": checked["model"], "input": {"h": 48, "w": 48, "c": 3},
             "layers": layers}
    require(len(layers) == 7, "expected seven layers")
    load_model(model)  # The existing loader is the hardware schema/envelope contract.
    return model


def write_model(artifact_root: Path, output: Path, *, source_root: Path | None = None) -> dict:
    artifact_root, output = Path(artifact_root), Path(output)
    frozen_dir = artifact_root.resolve().parent
    require(output.resolve() != frozen_dir
            and frozen_dir not in output.resolve().parents,
            "output must be outside frozen source directory")
    model = convert(artifact_root, source_root=source_root)
    checked = inspect(artifact_root, source_root=source_root)
    source_root = Path(source_root) if source_root is not None else find_source_root(artifact_root)
    protected = protected_paths(artifact_root, checked, source_root)
    preflight([output], protected)
    before = {str(p.resolve()): sha256(p) for p in protected}
    payload = json.dumps(model, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8") + b"\n"
    publish_bytes(output, payload)
    load_model(output)
    require(before == {str(p.resolve()): sha256(p) for p in protected},
            "protected input changed during publication")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    try:
        model = write_model(args.artifact_root, args.output, source_root=args.source_root)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"INVALID frozen PTQ conversion: {exc}\n")
    print(f"PASS {len(model['layers'])} layers -> {args.output}")


if __name__ == "__main__":
    main()
