"""Read-only V2 S3 inspection. --ml-root is the external cnn_pipeline directory."""
import argparse
import hashlib
import io
import json
import math
import stat
from pathlib import Path

import torch
from torch.nn.utils.fusion import fuse_conv_bn_weights

from accumulator_safety import require_accumulator_safety
from candidate_requant_params import candidate_requant_params
from inspect_frozen_artifacts import positive, require
from quantization import POLICY
from stage2_geometry import ACT_DEPTH, BANK_DEPTH, ROWS

MANIFEST = "v4b_seed123_v2_candidate_v1.json"
PIN = "60a3dda62858065ec413a709cb1913d1793cec733d86b51b809220d0e92c6d2c"
STAGE = Path(__file__).resolve().parents[1]
BASE = "outputs/v2_final/"
PTQ = BASE + "ptq/"
CLASSES = "bee beetle beetle_cocci bug fly fly_sarco fly_small hfly_episyr hfly_eupeo hfly_sphaero".split()
ARITHMETIC = ("int32 wrap MAC+bias, signed64 product M0 then add 2^(n-1) if n>0, "
              "arithmetic shift n, ReLU [0,127] else [-128,127], signed first argmax")
# Deployment name, trainable module, folded module, output width, pool.
V2 = (("C1", 0, 0, 8, False), ("C2", 3, 2, 16, True),
      ("C3", 7, 5, 16, False), ("C4", 10, 7, 24, True),
      ("C5", 14, 10, 32, True), ("C6", 18, 13, 40, True),
      ("FC1", 23, 17, 64, False), ("FC2", 26, 19, 10, False))


def verified(root, key, digest):
    """Only canonical, single-link files. Parse the exact bytes that were hashed."""
    require(key and not any(c in key for c in ("\\", ":", "\0"))
            and all(p not in ("", ".", "..") for p in key.split("/")), f"unsafe path: {key}")
    path = root / key
    require(path.resolve(strict=True) == path, f"path alias: {key}")
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f"file alias: {key}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"hash mismatch: {key}")
    return data


def inputs(root):
    root = Path(root).absolute()
    require(root.resolve(strict=True) == root, "ML root alias")
    m = json.loads(verified(root, MANIFEST, PIN))
    hashes = m["sha256"]
    needed = {m["candidate_checkpoint"], m["int8"], m["qparams"], BASE+"train.json",
              PTQ+"statistics.json", PTQ+"identity.json", PTQ+"calibration.json"}
    blobs = {}
    for key, digest in hashes.items():
        data = verified(root, key, digest)
        if key in needed:
            blobs[key] = data
    for key, digest in m["stage2_sha256"].items():
        verified(STAGE, key, digest)
    require(blobs.keys() == needed, "incomplete inputs")
    for item in m["checkpoint_chain"]:
        require(hashes[BASE+item["path"]] == item["sha256"], "checkpoint chain")
    identity = json.loads(blobs[PTQ+"identity.json"])
    require(identity["checkpoint"] == hashes[m["candidate_checkpoint"]]
            and all(hashes[PTQ+k] == v for k, v in identity["hashes"].items()), "PTQ identity")
    train = json.loads(blobs[BASE+"train.json"])
    cal = json.loads(blobs[PTQ+"calibration.json"])
    originals = {x["sha256"]: x for x in train["train"][:7297]}
    require(train["classes"] == CLASSES and len({r["sha256"] for r in cal}) == 1000
            and all(originals.get(r["sha256"]) == r for r in cal)
            and [sum(r["label"] == j for r in cal) for j in range(10)] == [100]*10,
            "training calibration membership")

    def tensor_file(key):
        return torch.load(io.BytesIO(blobs[m[key]]), map_location="cpu", weights_only=True)

    return (m, json.loads(blobs[m["qparams"]]), tensor_file("candidate_checkpoint"),
            tensor_file("int8"), json.loads(blobs[PTQ+"statistics.json"]))


def geometry(profile=V2):
    h, cin = 48, 3
    base = mac = logical = biases = starts = 0
    layers = []
    for j, (name, _, key, cout, pool) in enumerate(profile):
        conv = j < 6
        if not conv:
            cin *= h*h
            h = 1
        shape = [cout, cin] + ([3, 3] if conv else [])
        tiles = (cout+ROWS-1)//ROWS
        k = math.prod(shape[1:])
        row = h*cin
        mac += h*h*cout*k
        require(0 < cin <= 511 and 0 < h <= 48 and row <= 512 and k <= 1024
                and 1 <= tiles <= 16 and (j == 7 or cout % ROWS == 0)
                and (not pool or (conv and h % 2 == 0)), f"{name}: unsupported geometry")
        if pool:
            h //= 2
        words = tiles*h*h
        require(words <= ACT_DEPTH and base+tiles*k <= BANK_DEPTH, f"{name}: storage overflow")
        layers.append(dict(name=name, key=str(key), shape=shape, physical=cin, K=k, row=row,
                           pool=pool, relu=j != 7, stored_hw=[h,h], words=words,
                           tiles=tiles, last=cout % ROWS, base=base))
        base += tiles*k
        logical += k*cout
        biases += cout
        starts += tiles
        cin = cout
    geom = dict(shapes=[x["shape"] for x in layers], mac=mac, bank=base,
                folded=logical+biases, trainable=logical+biases+sum(x[3] for x in profile[:6]))
    return dict(layers=layers, geometry=geom, lanes=ROWS, bank_depth=BANK_DEPTH,
                activation_depth=ACT_DEPTH, packed_bytes=base*ROWS, starts=starts,
                swaps=len(layers)-1), logical


def check_header(m, q, ck):
    cfg, pre = ck["config"], m["preprocess"]
    require(m["candidate"] == "V2.V4-B.seed123.S3.e26.INT8.PTQ1" and
            (ck["stage"], ck["epoch"], cfg["seed"], cfg["size"]) == (3,26,123,48)
            and list(ck["widths"]) == [x[3] for x in V2[:6]]
            and ck["parent_sha256"] == m["checkpoint_chain"][-2]["sha256"], "S3 identity")
    require(cfg["classes"] == m["classes"] == q["classes"] == CLASSES, "class order")
    require(pre["resize"] == "torchvision Resize((48,48)), PIL bilinear antialias"
            and pre["tensor"] == "float32 RGB CHW /255 then (x-mean)/std"
            and pre["input_layout_hw"] == "HWC RGB signed INT8"
            and pre["input_bytes"] == 48*48*3 and pre["input_scale"] == q["activation_scales"]["input"],
            "preprocessing")
    for key in ("mean", "std"):
        require(pre[key] == cfg[key] == q[key] and len(pre[key]) == 3, key)
        for x in pre[key]:
            positive(x, key)
    require(q["policy"] == m["policy"] == POLICY and m["arithmetic"] == ARITHMETIC,
            "arithmetic contract")


def folded(state, j):
    _, module, _, _, _ = V2[j]
    w = state[f"{module}.weight"]
    if j >= 6:
        return w, state[f"{module}.bias"]
    bn = [state[f"{module+1}.{key}"] for key in ("running_mean","running_var","weight","bias")]
    return fuse_conv_bn_weights(w, None, bn[0], bn[1], 1e-5, bn[2], bn[3])


def check_values(r, fp, bias, weight, stats):
    name = r["name"]
    require(weight.dtype == torch.int8 and list(weight.shape) == list(fp.shape) == r["shape"]
            and weight.min().item() >= -127 and list(bias.shape) == [len(weight)], f"{name}: tensor")
    lo, hi = torch.aminmax(fp.flatten(1), dim=1)
    maxima = torch.maximum(-lo, hi).double()
    require(stats["tensor_shape"] == r["shape"] and stats["min"] == lo.tolist()
            and stats["max"] == hi.tolist() and stats["bias_fp32"] == bias.tolist()
            and stats["absmax"] == maxima.tolist() and r["s_w"] == (maxima/127).tolist(),
            f"{name}: weight statistics")
    # Check stored integers against the half-up intervals without producing a PTQ payload.
    sw = maxima/127
    diag = candidate_requant_params(r["s_x"], r["s_y"], r["s_w"])
    require(diag == r["requant_diagnostic"] and r["M0"] == diag["M0"] and r["n"] == diag["n"]
            and all(type(v) is int for v in r["M0"]+r["n"]), f"{name}: requant")
    require(len(r["bias_q"]) == len(weight), f"{name}: bias count")
    for scaled, stored in ((fp.flatten(1).double()/sw[:,None], weight.flatten(1)),
                           (bias.double()/(sw*r["s_x"]), torch.tensor(r["bias_q"]))):
        delta = scaled-stored
        require(bool(((delta >= -.5) & (delta < .5)).all()), f"{name}: weight/bias linkage")
    proof = require_accumulator_safety(r["bias_q"], math.prod(r["shape"][1:]), layer=name)
    require(proof == r["accumulator_safety"], f"{name}: accumulator proof")
    return proof["min_margin"]


@torch.no_grad()
def validate(m, q, ck, weights, stats):
    check_header(m, q, ck)
    hw, logical = geometry()
    require(all(m["hardware"][key] == v for key,v in hw.items())
            and q["geometry"] == hw["geometry"], "hardware profile")
    require(set(weights) == {l["key"]+".weight" for l in hw["layers"]}, "weight keys")
    shapes = {"input": ["N",3,48,48]}
    previous, size, margins = "input", 48, []
    for j, (r, layer) in enumerate(zip(q["layers"], hw["layers"], strict=True)):
        key = layer["key"]
        output = str(int(key)+int(layer["relu"]))
        require(r["name"] == key and r["shape"] == layer["shape"]
                and r["kind"] == ("conv" if j < 6 else "linear")
                and r["pool_after"] is layer["pool"] and r["relu"] is layer["relu"]
                and r["input_key"] == previous and r["output_key"] == output, f"{key}: topology")
        shapes[output] = ["N", r["shape"][0]] + ([size,size] if j < 6 else [])
        size = layer["stored_hw"][0]
        scales = q["activation_scales"]
        require(r["s_x"] == scales[previous] and r["s_y"] == scales[output], f"{key}: scales")
        margins.append(check_values(r, *folded(ck["model_state"], j),
                                    weights[key+".weight"], stats["weights"][key]))
        previous = output
    require(min(margins) == m["hardware"]["accumulator_min_margin"], "accumulator margin")
    require(shapes.keys() == scales.keys() == stats["activations"].keys(), "activation keys")
    for key, shape in shapes.items():
        st = stats["activations"][key]
        positive(scales[key], key)
        require(st["tensor_shape"] == shape and st["samples"] == 1000
                and st["elements"] == 1000*math.prod(shape[1:]) and st["min"] <= st["max"]
                and st["absmax"] == max(abs(st["min"]),abs(st["max"]))
                and scales[key] == st["absmax"]/127, f"{key}: activation statistics")
    return dict(candidate=m["candidate"], manifest_sha256=PIN, logical_weights=logical,
                padding=hw["packed_bytes"]-logical, classes=CLASSES, **hw)


def inspect(ml_root):
    return validate(*inputs(ml_root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", required=True, type=Path)
    try:
        result = inspect(parser.parse_args().ml_root)
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, TypeError) as exc:
        parser.exit(1, f"INVALID V2: {exc}\n")
    print(json.dumps(result, indent=2))
