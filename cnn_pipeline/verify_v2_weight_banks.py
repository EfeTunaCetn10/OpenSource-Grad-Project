"""Read-only V2 bank audit. No packer or adapter imports or generated model inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import torch

import inspect_v2_artifacts as inspector
from inspect_frozen_artifacts import require

LANES, DEPTH, USED = 8, 8192, 6203
FILES = tuple(f"v2_wbank{i}.mem" for i in range(LANES))
# Each start is an independent address assertion, not the basis for indexing.
PROFILE = (
    ("conv1", "0", 0, (8, 3, 3, 3)),
    ("conv2", "2", 27, (16, 8, 3, 3)),
    ("conv3", "5", 171, (16, 16, 3, 3)),
    ("conv4", "7", 459, (24, 16, 3, 3)),
    ("conv5", "10", 891, (32, 24, 3, 3)),
    ("conv6", "13", 1755, (40, 32, 3, 3)),
    ("fc1", "17", 3195, (64, 360)),
    ("fc2", "19", 6075, (10, 64)),
)


def canonical(ml_root):
    snapshot = inspector.inputs(ml_root)
    inspector.validate(*snapshot)
    return snapshot[0], snapshot[3]


def ranges():
    cursor = 0
    layout = []
    for name, _, base, shape in PROFILE:
        k = math.prod(shape[1:])
        tiles = math.ceil(shape[0]/LANES)
        require(base == cursor, f"{name}: gap or overlap")
        cursor += k * tiles
        require(cursor <= DEPTH, f"{name}: capacity exceeded")
        layout.append(dict(name=name, w_base=base, end=cursor, k_len=k,
                           tiles=tiles, c_out=shape[0], c_in=shape[1]))
    require(cursor == USED, "incorrect exclusive end")
    return layout


def check_metadata(packed):
    require(packed["weight_end"] == USED, "packed end")
    for layer, spec in zip(packed["layers"], ranges(), strict=True):
        require(layer["w_base"] + layer["tiles"]*layer["k_len"] <= DEPTH, "capacity exceeded")
        require(all(layer[k] == v for k,v in spec.items() if k != "end"),
                f"{spec['name']}: offset or geometry")
    fc = packed["layers"][-1]
    require(fc["last_rows"] == 2 and all(fc[k][10:] == [v]*6 for k,v in
            (("bias_q", 0), ("m0", 65536), ("n", 1), ("relu", 0))), "FC2 padded parameters")


def ordered_values(name, row):
    if name == "fc1":
        # Enumerate spatial positions first; canonical columns are channel planes.
        for pixel in range(9):
            for channel in range(40):
                yield row[9*channel + pixel]
    elif name == "fc2":
        yield from row
    else:
        # RTL window_gen consumes input channel, kernel row, kernel column.
        for plane in row:
            for line in plane:
                yield from line


def verify(banks, tensors):
    """Walk each bank sequentially. No scatter, address table or permuted FC tensor."""
    require(len(banks) == LANES and all(len(b) == DEPTH for b in banks), "bank capacity")
    layout = ranges()
    positions = [0]*LANES
    logical = padding = 0
    for name, key, base, shape in PROFILE:
        tensor = tensors[key+".weight"]
        require(tensor.dtype == torch.int8 and tuple(tensor.shape) == shape, f"{name}: tensor")
        rows = tensor.tolist()
        for lane, bank in enumerate(banks):
            pos = positions[lane]
            require(pos == base, f"{name}: overlap or gap")
            for oc in range(lane, len(rows), LANES):
                for signed in ordered_values(name, rows[oc]):
                    require(bank[pos] == signed % 256, f"{name}: mismatch bank {lane} address {pos}")
                    pos += 1
                    logical += 1
            if name == "fc2" and lane >= 2:
                require(not any(bank[pos:pos+64]), f"FC2 padding bank {lane}")
                pos += 64
                padding += 64
            positions[lane] = pos
    require(positions == [USED]*LANES and (logical, padding) == (49240, 384), "coverage")
    require(all(not any(bank[USED:]) for bank in banks), "unused bank tail")
    return dict(layers=layout, banks=LANES, capacity_per_bank=DEPTH, used_per_bank=USED,
                logical=logical, padding=padding, packed=logical+padding,
                unused=(DEPTH-USED)*LANES, mismatches=0)


def decode(raw):
    require(len(raw) == DEPTH*3, "truncated or oversized bank")
    require(re.fullmatch(rb"(?:[0-9A-F]{2}\n){8192}", raw), "noncanonical serialization")
    return bytes.fromhex(raw.decode("ascii"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_single(path):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1,
            f"bank path alias: {path}")
    return path.read_bytes()


def audit(directory, manifest, tensors):
    """Compute the report from serialized files, without using claimed offsets or hashes."""
    data = {name: read_single(directory/name) for name in FILES}
    banks = [decode(raw) for raw in data.values()]
    result = verify(banks, tensors)
    here = Path(__file__).resolve().parent
    sources = ("generate_v2_weight_banks.py", "verify_v2_weight_banks.py",
               "inspect_v2_artifacts.py", "v2_ptq_to_netprog.py", "../fpga/model/netprog.py",
               "../fpga/rtl/weight_feeder.sv", "../fpga/rtl/window_gen.sv",
               "../fpga/rtl/conv1_top.sv", "../fpga/rtl/axi_lite_regs.sv")
    return dict(schema="v2.weight_banks.v1", candidate=manifest["candidate"],
                candidate_sha256=inspector.PIN,
                inputs={k: manifest["sha256"][k] for k in (manifest["int8"], manifest["qparams"])},
                format="readmemh, ascending byte address, uppercase hex pair + LF, zero-filled tail",
                sources={k:sha((here/k).read_bytes()) for k in sources},
                files={name:sha(raw) for name,raw in data.items()}, **result)


def encode(report):
    return (json.dumps(report, indent=2, sort_keys=True)+"\n").encode("ascii")


def verify_files(ml_root, directory):
    directory = Path(directory).absolute()
    require(directory.resolve(strict=True) == directory, "directory alias")
    require({p.name for p in directory.iterdir()} == {*FILES, "manifest.json"}, "bank inventory")
    report = audit(directory, *canonical(ml_root))
    raw = read_single(directory/"manifest.json")
    require(raw == encode(report), "identity manifest mismatch")
    return sha(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, required=True)
    args = parser.parse_args()
    print("PASS", verify_files(args.ml_root, args.bank_dir))
