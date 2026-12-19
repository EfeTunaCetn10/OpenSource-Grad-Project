"""Read pinned V2 inputs and adapt them to the logical, unpadded netprog schema."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import inspect_v2_artifacts as inspector
from fpga_model.netprog import load_model
from frozen_output_safety import require_posix_publish, sync_directory
from inspect_frozen_artifacts import require

NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "fc1", "fc2")
OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "v2"


def _fc1_rows(weight):
    # Each input row in netprog traverses y, x, channel. PyTorch flattens C,Y,X.
    require(tuple(weight.shape) == (64, 360), "invalid FC1 shape")
    return weight.reshape(64, 40, 3, 3).permute(0, 2, 3, 1).reshape(64, 360)


def _check_loader(model, checked):
    # load_model pads a deep copy. Never pass its derived rows back to the packer.
    loaded = load_model(model)
    require(loaded["_weight_end"] == checked["geometry"]["bank"], "bank depth mismatch")
    for name, logical, physical, spec in zip(
            NAMES, model["layers"], loaded["_layers"], checked["layers"], strict=True):
        count, cin = spec["shape"][:2]
        require(logical["name"] == name and logical["c_out"] == count and logical["c_in"] == cin
                and logical["pool"] is spec["pool"]
                and logical["relu"] == [int(spec["relu"])] * count, f"{name}: logical geometry")
        for field, key in (("k_len", "K"), ("w_base", "base"), ("tiles", "tiles"),
                           ("last_rows", "last"), ("c_phys", "physical")):
            require(physical[field] == spec[key], f"{name}: {field}")
        require([physical["stored_h"], physical["stored_w"]] == spec["stored_hw"],
                f"{name}: activation dimensions")
        extra = 6 if name == "fc2" else 0
        for key, pad in (("weights", [0]*spec["K"]), ("bias_q", 0), ("m0", 65536),
                         ("n", 1), ("relu", 0)):
            require(len(logical[key]) == count and physical[key] == logical[key] + [pad]*extra,
                    f"{name}: {key} lane mismatch")


def convert(ml_root: Path) -> dict:
    """Use the same verified in-memory snapshot for inspection and conversion."""
    snapshot = inspector.inputs(ml_root)
    checked = inspector.validate(*snapshot)
    _, q, _, weights, _ = snapshot
    layers = []
    for name, spec, params in zip(NAMES, checked["layers"], q["layers"], strict=True):
        shape = spec["shape"]
        conv = len(shape) == 4
        weight = weights[spec["key"] + ".weight"]
        rows = _fc1_rows(weight) if name == "fc1" else weight.flatten(1)
        layers.append(dict(name=name, kind="conv" if conv else "fc",
                           c_in=shape[1], c_out=shape[0], kh=3 if conv else 1,
                           kw=3 if conv else 1, pad=int(conv), pool=spec["pool"],
                           weights=rows.tolist(), bias_q=list(params["bias_q"]),
                           m0=list(params["M0"]), n=list(params["n"]),
                           relu=[int(spec["relu"])] * shape[0]))
    model = dict(name=checked["candidate"], input=dict(h=48, w=48, c=3), layers=layers)
    _check_loader(model, checked)
    return model


def _destination(ml_root, output):
    # Only the V2 output namespace or a standalone directory outside checkouts.
    path = Path(output).absolute()
    require(path.suffix == ".json" and path.resolve() == path and not path.is_symlink(),
            "unsafe output path")
    require(not path.is_relative_to(Path(ml_root).resolve()), "protected ML root")
    if not path.is_relative_to(OUTPUT_ROOT):
        require(not any(p.name == ".git" or (p / ".git").is_file()
                        or (p / ".git" / "HEAD").is_file() for p in path.parents),
                "protected checkout")
    if path.exists():
        raise FileExistsError(path)
    return path


def write_model(ml_root: Path, output: Path) -> dict:
    """Publish only a new model JSON, never a program. link() refuses concurrent creation."""
    require_posix_publish()
    path = _destination(ml_root, output)
    model = convert(ml_root)
    payload = json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    _destination(ml_root, path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as stream:
        stream.write(payload + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    sync_directory(path.parent)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", required=True, type=Path, help="external ML cnn_pipeline")
    parser.add_argument("--output", type=Path, help="new model JSON; omit for memory-only check")
    args = parser.parse_args()
    try:
        result = write_model(args.ml_root, args.output) if args.output else convert(args.ml_root)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        parser.exit(1, f"INVALID V2 conversion: {exc}\n")
    print(f"PASS {result['name']} ({len(result['layers'])} layers)")
