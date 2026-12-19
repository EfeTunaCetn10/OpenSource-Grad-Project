"""V2 validation-only fixtures. Independent CHW execution checked against two software paths."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import experimental_v3_48_deep_ptq as oracle
import inspect_v2_artifacts as inspector
import v2_integer_golden as golden
import v2_ptq_to_netprog as adapter
from data import build_insect_eval_transform
from fpga_model import netprog, v3_ref
from generate_frozen_golden import capture_netprog
from inspect_frozen_artifacts import require

VAL = "outputs/v4_20261216/val_samples.json"
LOGITS = inspector.PTQ + "validation_logits.pt"
VERSION = "v2-golden-v1"
SOURCES = ("inspect_v2_artifacts.py", "tests/test_inspect_v2_artifacts.py",
           "v2_ptq_to_netprog.py", "tests/test_v2_ptq_to_netprog.py",
           "generate_v2_golden.py", "v2_integer_golden.py")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def select(rows):
    chosen, days = [], set()
    for label, name in enumerate(inspector.CLASSES):
        i, row = min(((i, r) for i, r in enumerate(rows) if r["label"] == label),
                     key=lambda pair: (pair[1]["day"] in days, pair[1]["sha256"], pair[0]))
        path = Path(row["path"])
        require(path.parent == Path("val")/name and path.name.startswith(row["day"]+"_"),
                "not a validation sample")
        days.add(row["day"])
        chosen.append((i, row))
    return chosen


def equal(key, expected, actual, counts):
    other = np.asarray(actual)
    require(expected.shape == other.shape and other.dtype.kind == "i", f"{key}: shape/type")
    errors = int(np.count_nonzero(expected != other))
    require(errors == 0, f"{key}: {errors} integer mismatches")
    counts[key] = {"elements": int(expected.size), "mismatches": errors}


def canonical(image, prepared):
    # Observe the original oracle without substituting any of its arithmetic.
    inputs, outputs = [], []
    orig_mac, orig_rq = oracle.integer_mac, oracle.requant_tensor

    def capture_input(x, w):
        inputs.append(x[0].numpy().copy())
        return orig_mac(x, w)

    def capture_output(*args, **kwargs):
        result = orig_rq(*args, **kwargs)
        outputs.append(result[0][0].numpy().copy())
        return result

    with patch.object(oracle, "integer_mac", capture_input), patch.object(
            oracle, "requant_tensor", capture_output):
        logits, _ = oracle.integer_forward(image.unsqueeze(0), prepared)
    require(len(inputs) == len(outputs) == 8, "incomplete canonical trace")
    return inputs, outputs, logits[0].numpy()


def compare(raw, image, pre, post, prepared, transform, packed, stored):
    with Image.open(io.BytesIO(raw)) as src:
        ref_image = transform(src.convert("RGB"))
    ins, outs, ref = canonical(ref_image, prepared)
    scores, hw, pools = capture_netprog(packed, torch.from_numpy(image))
    require(len(hw) == 8 and len(pools) == 4, "incomplete accelerator trace")
    checks = {}
    equal("input", image, ins[0], checks)
    pool_it = iter(pools)
    for j, name in enumerate(golden.NAMES):
        expected = pre.get(name, post[name])
        equal(name+".canonical", expected, outs[j], checks)
        hw_value = np.asarray(hw[j])
        expected_chw = expected if expected.ndim == 3 else expected[:, None, None]
        equal(name+".netprog", expected_chw, hw_value.transpose(2, 0, 1), checks)
        if name in pre:
            hw_value = np.asarray(next(pool_it))
            equal(name+".pool.canonical", post[name], ins[j+1].reshape(post[name].shape), checks)
            equal(name+".pool.netprog", post[name], hw_value.transpose(2, 0, 1), checks)
        if name != "fc2":
            words = v3_ref.tile_major_words(hw_value.tolist(), len(post[name]))
            stream = b"".join(int(w).to_bytes(8, "little") for w in words)
            require(stream == golden.activation_bytes(post[name]), f"{name}: tile layout")
    for key, actual in (("oracle", ref), ("deployed", scores), ("stored", stored)):
        equal("logits."+key, post["fc2"], actual, checks)
    return checks


def build(root):
    root = Path(root).absolute()
    snapshot = inspector.inputs(root)
    checked = inspector.validate(*snapshot)
    manifest, q, _, tensors, _ = snapshot
    hashes = manifest["sha256"]
    rows = json.loads(inspector.verified(root, VAL, hashes[VAL]))
    saved = torch.load(io.BytesIO(inspector.verified(root, LOGITS, hashes[LOGITS])),
                       weights_only=True, map_location="cpu")
    require(len(rows) == 1774 and saved["labels"].tolist() == [r["label"] for r in rows]
            and saved["int8"].shape == (1774, 10) and saved["int8"].dtype == torch.int8,
            "validation identity")
    packed = netprog.pack_model(adapter.convert(root))
    prepared = dict(q, layers=[dict(r, weights=tensors[r["name"]+".weight"]) for r in q["layers"]])
    transform = build_insect_eval_transform(q["mean"], q["std"], 48)
    weights = {k: v.numpy() for k, v in tensors.items()}
    records, files = [], {}
    for i, row in select(rows):
        raw = inspector.verified(root/"data/insects", row["path"], row["sha256"])
        image = golden.preprocess(raw, q["mean"], q["std"], q["activation_scales"]["input"])
        pre, post = golden.forward(image, q["layers"], weights)
        checks = compare(raw, image, pre, post, prepared, transform, packed, saved["int8"][i].numpy())
        prefix = f'{row["label"]:02d}_{i:04d}'
        stream = image.transpose(1, 2, 0).tobytes()
        require(len(stream) == 6912 and stream == bytes(
            int(image[c,y,x]) & 255 for y in range(48) for x in range(48) for c in range(3)
        ), "input byte stream")
        files[prefix+"/input.hwc.bin"] = stream
        for spec, name in zip(checked["layers"][:-1], golden.NAMES[:-1], strict=True):
            data = golden.activation_bytes(post[name])
            require(len(data) == spec["words"]*8, f"{name}: activation size")
            files[prefix+"/"+name+".bin"] = data
        files[prefix+"/fc2.bin"] = post["fc2"].tobytes()
        records.append(dict(source=row, validation_index=i, directory=prefix,
                            logits=post["fc2"].tolist(), argmax=golden.classify(post["fc2"]),
                            checks=checks))
    meta = dict(version=VERSION, kind="genuine validation samples", candidate=checked["candidate"],
                candidate_sha256=inspector.PIN, classes=checked["classes"],
                selection="label order, prefer unused day then lowest SHA256 then validation index",
                dependencies={k: hashes[k] for k in (VAL, LOGITS, manifest["int8"], manifest["qparams"])},
                sources={k: digest((Path(__file__).parent/k).read_bytes()) for k in SOURCES},
                dtype="signed int8, two's complement", input="48x48x3 HWC RGB raster",
                layout="post-pool [tile,y,x,lane], 8 bytes per little-endian word, lane 0 LSB",
                shapes_chw={name: [l["shape"][0], *l["stored_hw"]] for name, l in
                            zip(golden.NAMES[:-1], checked["layers"][:-1], strict=True)},
                fc2="10 valid signed bytes in class order, first maximum, no padding",
                records=records, files={k: dict(bytes=len(v), sha256=digest(v)) for k,v in files.items()})
    files["manifest.json"] = (json.dumps(meta, indent=2, sort_keys=True)+"\n").encode()
    return files


def verify(directory, files):
    require({p.relative_to(directory).as_posix() for p in directory.rglob("*")
             if p.is_file() or p.is_symlink()} == files.keys(), "unexpected fixture inventory")
    for key, data in files.items():
        inspector.verified(directory, key, digest(data))


def run(root, directory, verify_only=False):
    directory = Path(directory).absolute()
    require(directory.resolve() == directory and not directory.is_symlink()
            and not directory.is_relative_to(Path(root).resolve()), "protected path")
    if not verify_only:
        adapter._destination(root, directory/"manifest.json")
        if directory.exists():
            raise FileExistsError(directory)
    else:
        require(directory.is_dir(), "missing fixture directory")
    files = build(root)
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=False)
        # The manifest is the final completion marker. Never replace any file.
        for key, data in files.items():
            path = directory/key
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    verify(directory, files)
    return digest(files["manifest.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=adapter.OUTPUT_ROOT/"golden_v1")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print("PASS", VERSION, run(args.ml_root, args.output_dir, args.verify_only))
