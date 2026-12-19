"""Ordered static verification against AXI-Lite v5, canonical PTQ and pinned Task 3/4 files."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import inspect_v2_artifacts as inspector
import verify_v2_weight_banks as banks
from inspect_frozen_artifacts import require
from stage2_program_verifier import _fields

BASE = Path(__file__).resolve().parent / "outputs/v2"
GOLD = "b6a1c33300ea18dbcff7821ef159b77faecb152c6fcbfe784cb2b3b12aff5e6b"
BANK = "5d00fb65ef23f4692dfe5debca60ac187b4a33e917ac9e50dcba3563c4b11f76"
# name, logical/physical input, outputs, pre-pool side, pool, weight base
PROFILE = (
    ("conv1", 3, 8, 48, False, 0), ("conv2", 8, 16, 48, True, 27),
    ("conv3", 16, 16, 24, False, 171), ("conv4", 16, 24, 24, True, 459),
    ("conv5", 24, 32, 12, True, 891), ("conv6", 32, 40, 6, True, 1755),
    ("fc1", 360, 64, 1, False, 3195), ("fc2", 64, 10, 1, False, 6075))
SUFFIXES = (".prog", "_in.mem", "_exp.mem", "_meta.mem", "_meta.json", "_layers.mem")
MANIFEST = "v2_program_manifest.json"


def inputs(ml_root):
    snapshot = inspector.inputs(ml_root)
    inspector.validate(*snapshot)
    m, q = snapshot[:2]
    gd, bd = BASE/"golden_v1", BASE/"weight_banks_v1"
    g = json.loads(inspector.verified(gd, "manifest.json", GOLD))
    require(g["candidate_sha256"] == inspector.PIN and len(g["records"]) == 10, "golden identity")
    files = {k: inspector.verified(gd, k, v["sha256"]) for k,v in g["files"].items()}
    b = json.loads(inspector.verified(bd, "manifest.json", BANK))
    require(b["candidate_sha256"] == inspector.PIN, "bank identity")
    data = [banks.decode(inspector.verified(bd, k, b["files"][k])) for k in banks.FILES]
    banks.verify(data, snapshot[3])
    return m, q, g["records"], files, data


def commands(raw):
    # Strict subset accepted by the SV %h interpreter, including reserved-bit checks below.
    for i, line in enumerate(raw.decode("ascii").split("\n"), 1):
        if not line or line.startswith("#"):
            continue
        op, *args = line.split(" ")
        require(op in ("W","R","P","J","S","M") and all(
            re.fullmatch("[0-9A-F]{1,8}", a) for a in args), f"line {i}: invalid encoding")
        yield i, op, tuple(int(a,16) for a in args)


def verify_program(raw, q, data):
    stream = commands(raw)
    count = starts = swaps = 0

    def take(op, *args):
        nonlocal count
        i, got, vals = next(stream, (0, None, ()))
        require((got, vals) == (op, args), f"line {i}: expected {op} {args}, got {got} {vals}")
        count += 1

    def reg(addr, name, **fields):
        nonlocal count
        i, op, args = next(stream, (0, None, ()))
        require(op == "W" and len(args) == 2 and args[0] == addr, f"line {i}: expected {name}")
        _fields(name, args[1], fields, f"line {i}")
        count += 1

    take("R", 0, 0xffff, 5)
    require(len(data) == 8 and all(len(b) == 8192 for b in data), "weight inventory")
    for lane, bank in enumerate(data):
        take("W", 0x028, lane << 16)
        for byte in bank[:6203]:
            take("W", 0x02c, byte)

    # Reset selects write bank 0. Only a complete layer may swap it into the read port.
    write_bank, resident = 0, [None, None]
    trace = []
    for j, (profile, params) in enumerate(zip(PROFILE, q["layers"], strict=True)):
        name, cin, cout, side, pool, base = profile
        kernel = 3 if j < 6 else 1
        tiles = (cout+7)//8
        require(params["shape"] == [cout,cin]+([3,3] if j < 6 else [])
                and params["pool_after"] is pool and params["relu"] is (j < 7), name)
        if j:
            require(resident[1-write_bank] == (j-1, cin*side*side), f"{name}: read bank")
        trace.append(dict(name=name, tiles=tiles, base=base, pool=pool,
                          read=1-write_bank if j else "axis", write=write_bank if j<7 else "axis"))
        for tile in range(tiles):
            reg(0x010, "LAYER_CFG", C_IN=cin, KH=kernel, KW=kernel, STRIDE=1,
                PAD=int(j<6), OUT_H=side, OUT_W=side)
            reg(0x018, "LAYER_CFG2", C_PHYS=cin)
            reg(0x01c, "W_BASE", ADDR=base)
            reg(0x014, "TILE_CFG", TILE_IDX=tile, TILE_COUNT=tiles, BYPASS=0,
                PARAM_SRC=0, LAST_ROWS=cout % 8)
            reg(0x020, "DP_CFG", SRC_SEL=int(j>0), POOL_EN=int(pool), DST_SEL=int(j==7))
            for lane in range(8):
                c = tile*8 + lane
                if c < cout:
                    bias, m0, shift = (params[k][c] for k in ("bias_q", "M0", "n"))
                else:
                    bias, m0, shift = 0, 65536, 1
                addr = 0x040 + lane*16
                take("W", addr, bias & 0xffffffff)
                take("W", addr+4, m0)
                take("W", addr+8, shift | (int(j<7)<<8))
            take("W", 0x0c0, 1)
            if j == 0:
                take("S", 0, 864)
            if j == 7:
                take("M", tile, 1)
            take("W", 4, 1)
            take("P", 8, 4, 4)
            take("R", 8, 0x28, 0)
            take("W", 8, 4)
            take("J")
            starts += 1
        if j < 7:
            resident[write_bank] = (j, cout*(side//2 if pool else side)**2)
            take("W", 4, 8)
            write_bank ^= 1
            swaps += 1
    take("R", 0x00c, 255, 0)
    take("R", 0x024, 65535, 0)
    require(next(stream, None) is None and (starts, swaps) == (27,7), "trailing or incomplete program")
    return dict(instructions=count, starts=starts, swaps=swaps, trace=trace)


def decode(raw, n, width=8):
    lines = raw.split(b"\n")
    require(len(lines) == n+1 and lines.pop() == b"", "word count or missing LF")
    require(all(len(line) == 2*width and re.fullmatch(rb"[0-9A-F]+", line)
                for line in lines), "word encoding")
    return b"".join(bytes.fromhex(line.decode())[::-1] for line in lines)


def fixture(name, payload, record, files):
    prefix = record["directory"] + "/"
    x = decode(payload["_in.mem"], 864)
    require(x == files[prefix+"input.hwc.bin"], "HWC input")
    y = decode(payload["_exp.mem"], 2)
    require(y == files[prefix+"fc2.bin"] + bytes(6), "FC2 output or padding")
    logits = [int.from_bytes(y[i:i+1], "little", signed=True) for i in range(10)]
    pred = max(range(10), key=logits.__getitem__)
    require(logits == record["logits"] and pred == record["argmax"], "signed logits")
    words = decode(payload["_meta.mem"], 7, 4)
    require(words == b"".join(i.to_bytes(4,"little") for i in
            (0x4e504d31,1,10,0,2,10,pred)), "TB metadata")
    meta = json.loads(payload["_meta.json"])
    require(meta["name"] == name and meta["class_count"] == 10 and meta["expected_argmax"] == [pred]
            and meta["weight_bytes_per_bank"] == 6203
            and meta["input"] == dict(layout="HWC INT8", frame_beats=864, offsets=[0])
            and meta["logits"] == [dict(image=0, offset=0, nbeats=2, count=10)], "JSON metadata")
    expected = b"".join(files[prefix+p[0]+".bin"] for p in PROFILE[:-1])
    require(decode(payload["_layers.mem"], 5237) == expected, "activation words")


def audit(folder, source):
    m, q, records, files, data = source
    reports = []
    for i, record in enumerate(records):
        name = f"v2_real_{i}"
        payload = {s:banks.read_single(folder/(name+s)) for s in SUFFIXES}
        summary = verify_program(payload[".prog"], q, data)
        fixture(name, payload, record, files)
        reports.append(dict(name=name, fixture=record["directory"], image_sha256=record["source"]["sha256"],
                            files={name+s:banks.sha(v) for s,v in payload.items()}, **summary))
    return dict(schema="v2.program.v1", candidate=m["candidate"], candidate_sha256=inspector.PIN,
                golden_sha256=GOLD, banks_sha256=BANK, regmap=5, input_beats=864,
                output_pass_beats=[1,1], output_valid_lanes=[8,2], records=reports,
                sources={k:banks.sha((Path(__file__).parent/k).read_bytes()) for k in
                         ("verify_v2_programs.py","generate_v2_programs.py","stage2_program_verifier.py",
                          "verify_v2_weight_banks.py","v2_ptq_to_netprog.py","../fpga/model/netprog.py")})


def verify(folder, source, expected=None):
    folder = Path(folder).absolute()
    require(folder.resolve(strict=True) == folder, "program directory alias")
    raw = banks.read_single(folder/MANIFEST)
    digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or digest == expected, "program manifest digest")
    require({p.name for p in folder.iterdir()} == {MANIFEST} |
            {f"v2_real_{i}{s}" for i in range(10) for s in SUFFIXES}, "program inventory")
    require(raw == banks.encode(audit(folder, source)), "manifest or file identity mismatch")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", type=Path, required=True)
    parser.add_argument("--program-dir", type=Path, default=BASE/"program_v1")
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    print("PASS", verify(args.program_dir, inputs(args.ml_root), args.expected_sha256))
